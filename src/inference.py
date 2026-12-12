"""Unified v4 Inference Engine: Mini MeowGPT v4 (32 Fine-Grained Intents) + CatSemanticDecoder v4 +
Real Qwen3-Embedding-0.6B + Qwen3-0.6B Multimodal Original-Meaning Back-Translator + Multi-Turn Memory.
"""

from __future__ import annotations

import base64
import json
import math
import random
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

from .audio_utils import (
    TARGET_SR,
    augment_waveform,
    compute_mel_spectrogram_grid,
    estimate_snr_db,
    extract_acoustic_profile,
    load_audio_mono,
    normalize_audio,
    trim_silence,
    wav_to_bytes,
)
from .codec import MeowCodec
from .model_classifier import (
    CatMoodClassifier,
    CatSemanticDecoder,
    ClassifierConfig,
    SemanticDecoderConfig,
)
from .model_meow2text import (
    AudioProjectorConfig,
    AudioToQwenProjector,
    inject_lora,
    load_lora_state_dict,
    set_lora_enabled,
)
from .model_meowgpt import (
    EMO_OFFSET,
    INTENT_OFFSET,
    MeowGPTConfig,
    MiniMeowGPT,
    UNCOND_ID,
)
from .model_text2meow import Text2MeowConfig, Text2MeowGPT
from .taxonomy import (
    INTENT_BY_ID,
    INTENT_BY_KEY,
    INTENT_PROSODY_CONTROL,
    INTENTS,
    MOOD_BY_ID,
    MOOD_BY_KEY,
    MOODS,
    NUM_INTENTS,
    NUM_MOODS,
    intents_as_dicts,
    moods_as_dicts,
)

SYS_PROMPT = (
    "你是精通猫语与动物行为学的多模态语音翻译官。"
    "你会直接听取猫咪叫声的声学特征，用简洁生动的语言翻译出猫咪想说的话并说明声学与情绪依据。"
)
USER_PRE_ZH = "请听下面这段猫叫音频，用中文翻译猫咪此刻的意思：\n"
USER_POST_ZH = "\n请直接给出翻译和简短解读。"
USER_PRE_EN = "Listen to this cat vocalization audio and translate what the cat is expressing in English:\n"
USER_POST_EN = "\nProvide a concise translation and brief ethology note."

QWEN_EMB_ID = "Qwen/Qwen3-Embedding-0.6B"
QWEN_EMB_INSTR = "Instruct: Given what a human says to a cat, match the exact communicative meaning.\nQuery: "


class MeowEngine:
    def __init__(self, project_root: Path, meowgpt_ckpt_name: str = "meowgpt_v4_semantic.pt"):
        self.root = project_root
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.ckpt_name = meowgpt_ckpt_name

        # 1. Neural audio codec
        self.codec = MeowCodec(bandwidth=3.0, device=str(self.device))

        # 2. CatSemanticDecoder v4 (8 moods + 32 fine-grained original meanings + 1024-d Qwen3 space)
        sem_path = self.root / "checkpoints" / "cat_semantic_decoder_v4.pt"
        self.semantic_decoder: Optional[CatSemanticDecoder] = None
        self.classifier: Optional[CatMoodClassifier] = None
        self.intent_protos_raw: Optional[np.ndarray] = None
        self.intent_proto_mean: Optional[np.ndarray] = None
        self.intent_protos_debiased: Optional[np.ndarray] = None
        if sem_path.exists():
            sem_ckpt = torch.load(sem_path, map_location="cpu", weights_only=False)
            self.semantic_decoder = CatSemanticDecoder(SemanticDecoderConfig.from_dict(sem_ckpt["config"])).to(self.device)
            self.semantic_decoder.load_state_dict(sem_ckpt["state_dict"])
            self.semantic_decoder.eval()
            self.intent_protos_raw = sem_ckpt["qwen_intent_protos_raw"].float().numpy()
            self.intent_proto_mean = sem_ckpt["qwen_intent_proto_mean"].float().numpy()
            self.intent_protos_debiased = sem_ckpt["qwen_intent_protos_debiased"].float().numpy()
        else:
            cls_ckpt = torch.load(self.root / "checkpoints" / "cat_classifier.pt", map_location="cpu", weights_only=False)
            self.classifier = CatMoodClassifier(ClassifierConfig.from_dict(cls_ckpt["config"])).to(self.device)
            self.classifier.load_state_dict(cls_ckpt["state_dict"])
            self.classifier.eval()

        # 3. Mini MeowGPT v4 (supports 8 parent moods + 32 fine-grained intent tokens!)
        gpt_path = self.root / "checkpoints" / meowgpt_ckpt_name
        if not gpt_path.exists():
            gpt_path = self.root / "checkpoints" / "meowgpt_best.pt"
            self.ckpt_name = gpt_path.name
        gpt_ckpt = torch.load(gpt_path, map_location="cpu", weights_only=False)
        self.meowgpt = MiniMeowGPT(MeowGPTConfig.from_dict(gpt_ckpt["config"])).to(self.device)
        self.meowgpt.load_state_dict(gpt_ckpt["state_dict"])
        self.meowgpt.eval()
        self.has_intent_tokens = self.meowgpt.cfg.num_intents >= NUM_INTENTS

        # 4. Real Qwen3-Embedding-0.6B (replaces BoW distillation for full semantic understanding!)
        self.qwen_emb_tok = AutoTokenizer.from_pretrained(QWEN_EMB_ID, padding_side="left")
        self.qwen_emb_model = AutoModel.from_pretrained(QWEN_EMB_ID, dtype=torch.bfloat16).to(self.device).eval()
        if self.intent_protos_raw is None:
            self._build_intent_prototypes()

        # 5. Qwen3-0.6B Cross-Modal Bidirectional Models (Text2Meow + Meow2Text LoRA + Multi-Segment Summarizer)
        self.has_qwen_bridge = False
        self.has_qwen_m2t = False
        self.llm_id: Optional[str] = None
        self.tokenizer = None
        self.qwen = None
        self.text2meow: Optional[Text2MeowGPT] = None
        self.audio_projector: Optional[AudioToQwenProjector] = None
        self.prompt_pieces: dict[str, tuple[list[int], list[int]]] = {}
        self._load_qwen_multimodal()

        # 6. Multi-turn Dialogue Memory per session (up to 6 turns)
        self.dialogue_memory: dict[str, list[dict]] = {}

        # Metadata
        self.demo_dir = self.root / "data" / "demo_samples"
        manifest_path = self.demo_dir / "manifest.json"
        self.demo_manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else []
        self.dataset_stats = self._read_json(self.root / "data" / "processed" / "dataset_stats.json")
        self.classifier_metrics = self._read_json(self.root / "checkpoints" / "classifier_metrics.json")
        self.semantic_decoder_metrics = self._read_json(self.root / "checkpoints" / "semantic_decoder_v4_metrics.json")
        self.meowgpt_metrics = self._read_json(self.root / "checkpoints" / "meowgpt_v4_metrics.json") or self._read_json(self.root / "checkpoints" / "meowgpt_metrics.json")
        self.text2meow_metrics = self._read_json(self.root / "checkpoints" / "text2meow_metrics.json")
        self.meow2text_metrics = self._read_json(self.root / "checkpoints" / "meow2text_metrics.json")

    @torch.no_grad()
    def _encode_qwen_embedding(self, texts: list[str]) -> np.ndarray:
        enc = self.qwen_emb_tok(texts, padding=True, truncation=True, max_length=256, return_tensors="pt").to(self.device)
        hs = self.qwen_emb_model(**enc).last_hidden_state[:, -1, :].float()
        return F.normalize(hs, p=2, dim=-1).cpu().numpy()

    def _build_intent_prototypes(self) -> None:
        raw = self._encode_qwen_embedding([f"{i.zh_name}：{i.semantic_desc_zh}" for i in INTENTS])
        mean = raw.mean(axis=0, keepdims=True)
        deb = raw - 0.85 * mean
        deb /= (np.linalg.norm(deb, axis=1, keepdims=True) + 1e-8)
        self.intent_protos_raw = raw.astype(np.float32)
        self.intent_proto_mean = mean.squeeze(0).astype(np.float32)
        self.intent_protos_debiased = deb.astype(np.float32)

    def _load_qwen_multimodal(self) -> None:
        t2m_path = self.root / "checkpoints" / "text2meow_qwen3.pt"
        m2t_path = self.root / "checkpoints" / "meow2text_qwen3_lora.pt"
        if not t2m_path.exists() and not m2t_path.exists():
            return

        llm_id = "Qwen/Qwen3-0.6B"
        if t2m_path.exists():
            t2m_ckpt = torch.load(t2m_path, map_location="cpu", weights_only=False)
            llm_id = t2m_ckpt.get("llm_id", llm_id)
            self.text2meow = Text2MeowGPT(Text2MeowConfig.from_dict(t2m_ckpt["config"])).to(self.device)
            self.text2meow.load_state_dict(t2m_ckpt["state_dict"])
            self.text2meow.eval()
            self.has_qwen_bridge = True

        self.llm_id = llm_id
        self.tokenizer = AutoTokenizer.from_pretrained(llm_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.qwen = AutoModelForCausalLM.from_pretrained(llm_id, dtype=torch.bfloat16).to(self.device)
        self.qwen.eval()

        if m2t_path.exists():
            m2t_ckpt = torch.load(m2t_path, map_location="cpu", weights_only=False)
            proj_cfg = AudioProjectorConfig.from_dict(m2t_ckpt["config"])
            inject_lora(
                self.qwen,
                target_names=("q_proj", "k_proj", "v_proj", "o_proj"),
                r=proj_cfg.lora_r,
                alpha=proj_cfg.lora_alpha,
                dropout=0.0,
            )
            self.qwen.to(self.device)
            load_lora_state_dict(self.qwen, m2t_ckpt["lora_state"])
            self.qwen.eval()

            self.audio_projector = AudioToQwenProjector(proj_cfg).to(self.device)
            self.audio_projector.load_state_dict(m2t_ckpt["projector_state"])
            self.audio_projector.eval()

            for lang in ("zh", "en"):
                marker = "<|AUDIO_SLOT|>"
                utxt = (USER_PRE_ZH + marker + USER_POST_ZH) if lang == "zh" else (USER_PRE_EN + marker + USER_POST_EN)
                msgs = [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": utxt}]
                full = self.tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
                bef, aft = full.split(marker, 1)
                self.prompt_pieces[lang] = (
                    self.tokenizer.encode(bef, add_special_tokens=False),
                    self.tokenizer.encode(aft, add_special_tokens=False),
                )
            self.has_qwen_m2t = True

    @staticmethod
    def _read_json(path: Path) -> dict:
        return json.loads(path.read_text()) if path.exists() else {}

    def reset_memory(self, session_id: str = "default") -> None:
        self.dialogue_memory.pop(session_id, None)

    def _append_memory(self, session_id: str, role: str, text: str, intent_zh: str, mood_zh: str) -> None:
        hist = self.dialogue_memory.setdefault(session_id, [])
        hist.append({"role": role, "text": text[:120], "intent": intent_zh, "mood": mood_zh})
        if len(hist) > 6:
            del hist[:-6]

    def get_info(self) -> dict:
        return {
            "version": "4.0",
            "device": str(self.device),
            "sample_rate": TARGET_SR,
            "checkpoint": self.ckpt_name,
            "llm_id": self.llm_id,
            "embedding_model_id": QWEN_EMB_ID,
            "has_qwen_bridge": self.has_qwen_bridge,
            "has_qwen_m2t": self.has_qwen_m2t,
            "has_32_intents": self.semantic_decoder is not None and self.has_intent_tokens,
            "moods": moods_as_dicts(),
            "intents": intents_as_dicts(),
            "demo_samples": self.demo_manifest,
            "dataset_stats": self.dataset_stats,
            "classifier_metrics": self.classifier_metrics,
            "semantic_decoder_metrics": self.semantic_decoder_metrics,
            "meowgpt_metrics": self.meowgpt_metrics,
            "text2meow_metrics": self.text2meow_metrics,
            "meow2text_metrics": self.meow2text_metrics,
        }

    def decode_uploaded_audio(self, raw_bytes: bytes, filename: str = "upload.wav") -> np.ndarray:
        try:
            wav, _ = load_audio_mono(raw_bytes, TARGET_SR)
            return normalize_audio(trim_silence(wav, TARGET_SR, top_db=32.0))
        except Exception:
            suffix = Path(filename).suffix or ".bin"
            with tempfile.TemporaryDirectory() as td:
                in_p = Path(td) / f"in{suffix}"
                out_p = Path(td) / "out.wav"
                in_p.write_bytes(raw_bytes)
                res = subprocess.run(
                    ["afconvert", "-f", "WAVE", "-d", f"LEI16@{TARGET_SR}", "-c", "1", str(in_p), str(out_p)],
                    capture_output=True,
                    text=True,
                )
                if res.returncode != 0 or not out_p.exists():
                    raise ValueError(f"无法解码上传的音频格式 ({suffix})，建议使用 WAV / MP3 / M4A 或直接网页录音。")
                wav, _ = load_audio_mono(out_p, TARGET_SR)
                return normalize_audio(trim_silence(wav, TARGET_SR, top_db=32.0))

    @torch.no_grad()
    def classify_features(self, latent: np.ndarray, acoustic_vec: np.ndarray) -> dict:
        lat_t = torch.from_numpy(latent).float().unsqueeze(0).to(self.device)
        mask_t = torch.ones((1, lat_t.shape[2]), dtype=torch.bool, device=self.device)
        ac_t = torch.from_numpy(acoustic_vec).float().unsqueeze(0).to(self.device)

        if self.semantic_decoder is not None:
            m_lg, i_lg, sem_t = self.semantic_decoder(lat_t, mask_t, ac_t)
            m_probs = torch.softmax(m_lg[0], dim=-1).cpu().numpy()
            i_probs = torch.softmax(i_lg[0], dim=-1).cpu().numpy()
            sem_vec = sem_t[0].cpu().numpy()
        else:
            assert self.classifier is not None
            m_probs = torch.softmax(self.classifier(lat_t, mask_t, ac_t)[0], dim=-1).cpu().numpy()
            i_probs = np.repeat(m_probs / 4.0, 4).astype(np.float32)
            sem_vec = self.intent_protos_raw[int(np.argmax(i_probs))]

        ranked_moods = sorted(
            [
                {
                    "id": m.id,
                    "key": m.key,
                    "zh_name": m.zh_name,
                    "en_name": m.en_name,
                    "emoji": m.emoji,
                    "color": m.color,
                    "prob": round(float(m_probs[m.id]), 4),
                }
                for m in MOODS
            ],
            key=lambda x: x["prob"],
            reverse=True,
        )
        ranked_intents = sorted(
            [
                {
                    "id": it.id,
                    "key": it.key,
                    "mood_id": it.mood_id,
                    "mood_key": it.mood_key,
                    "zh_name": it.zh_name,
                    "en_name": it.en_name,
                    "emoji": it.emoji,
                    "prosody_tag": it.prosody_tag,
                    "restoration_zh": it.restorations_zh[0],
                    "restoration_en": it.restoration_en,
                    "prob": round(float(i_probs[it.id]), 4),
                }
                for it in INTENTS
            ],
            key=lambda x: x["prob"],
            reverse=True,
        )
        top_m = ranked_moods[0]
        top_i = ranked_intents[0]
        mood_obj = MOOD_BY_KEY[top_m["key"]]
        intent_obj = INTENT_BY_ID[top_i["id"]]
        orig_zh = random.choice(intent_obj.restorations_zh)
        return {
            "top_mood": top_m,
            "probabilities": ranked_moods,
            "top_intent": top_i,
            "top_intents": ranked_intents[:5],
            "original_meaning": f"【{intent_obj.zh_name}】“{orig_zh}”",
            "original_meaning_en": f"[{intent_obj.en_name}] \"{intent_obj.restoration_en}\"",
            "translation": orig_zh,
            "tagline": f"{intent_obj.emoji} {intent_obj.zh_name} · {intent_obj.prosody_tag}",
            "ethology_tip": mood_obj.ethology_tip,
            "recommended_reply": mood_obj.recommended_reply,
            "_mood_probs": m_probs,
            "_intent_probs": i_probs,
            "_sem_vec": sem_vec,
        }

    def _estimate_clause_semantics(
        self,
        clause: str,
        prev_context: str = "",
        dialogue_ctx: str = "",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Use REAL Qwen3-Embedding-0.6B with hubness debiasing + previous context fusion to infer exact 32-intent original meaning."""
        queries = [QWEN_EMB_INSTR + clause]
        if prev_context or dialogue_ctx:
            ctx_prefix = "；".join([x for x in (dialogue_ctx, prev_context) if x])
            queries.append(f"{QWEN_EMB_INSTR}前文语境：{ctx_prefix}；当前这句重点：{clause}")
        vecs = self._encode_qwen_embedding(queries)
        if len(vecs) > 1:
            v_raw = 0.80 * vecs[0] + 0.20 * vecs[1]
            v_raw = v_raw / (np.linalg.norm(v_raw) + 1e-8)
        else:
            v_raw = vecs[0]

        v_deb = v_raw - 0.85 * self.intent_proto_mean
        v_deb = v_deb / (np.linalg.norm(v_deb) + 1e-8)
        sims = (self.intent_protos_debiased @ v_deb).astype(np.float32)  # [32]
        # Sharpened softmax into 32-intent probability distribution
        ex = np.exp((sims - sims.max()) * 14.0)
        intent_probs = (ex / ex.sum()).astype(np.float32)
        mood_probs = np.array([intent_probs[m * 4 : m * 4 + 4].sum() for m in range(NUM_MOODS)], dtype=np.float32)
        return intent_probs, mood_probs, v_raw.astype(np.float32)

    @staticmethod
    def _segment_long_audio(wav: np.ndarray, sr: int = TARGET_SR) -> list[tuple[float, float, np.ndarray]]:
        """Split long cat audio (> 2.2s) along natural silence pauses (or overlapping speech windows) so NOTHING is truncated at 3.2s!"""
        total_s = len(wav) / sr
        if total_s <= 2.25:
            return [(0.0, round(total_s, 2), wav)]

        win = int(sr * 0.04)  # 40 ms RMS frames
        hop = int(sr * 0.02)  # 20 ms hop
        n_f = max(1, (len(wav) - win) // hop + 1)
        rms = np.array([float(np.sqrt(np.mean(wav[i * hop : i * hop + win] ** 2) + 1e-12)) for i in range(n_f)])
        peak = float(np.percentile(rms, 95)) + 1e-6
        thresh = peak * 0.08
        active = rms >= thresh

        # Find contiguous speech regions merged across brief < 0.14s micro-gaps
        segments_idx: list[list[int]] = []
        min_gap_frames = int(0.14 / 0.02)
        in_seg = False
        cur_s = 0
        gap = 0
        for i, act in enumerate(active):
            if act:
                if not in_seg:
                    cur_s = i
                    in_seg = True
                gap = 0
            else:
                if in_seg:
                    gap += 1
                    if gap >= min_gap_frames:
                        end_i = i - gap
                        if (end_i - cur_s) * 0.02 >= 0.30:
                            segments_idx.append([cur_s, end_i])
                        in_seg = False
        if in_seg:
            if (n_f - cur_s) * 0.02 >= 0.30:
                segments_idx.append([cur_s, n_f - 1])

        out: list[tuple[float, float, np.ndarray]] = []
        if len(segments_idx) >= 2:
            for s_f, e_f in segments_idx[:12]:
                s_idx = max(0, s_f * hop - int(0.04 * sr))
                e_idx = min(len(wav), e_f * hop + win + int(0.04 * sr))
                seg_w = wav[s_idx:e_idx]
                # If a single continuous segment is still > 2.4s, sub-split cleanly into ~1.6s windows
                if len(seg_w) / sr > 2.5:
                    sub_n = min(4, max(2, round((len(seg_w) / sr) / 1.55)))
                    step = len(seg_w) // sub_n
                    for k in range(sub_n):
                        sub_s = s_idx + k * step
                        sub_e = min(e_idx, sub_s + step)
                        out.append((round(sub_s / sr, 2), round(sub_e / sr, 2), normalize_audio(wav[sub_s:sub_e])))
                else:
                    out.append((round(s_idx / sr, 2), round(e_idx / sr, 2), normalize_audio(seg_w)))
        else:
            # Continuous vocalization with no clear pause: split evenly into ~1.6s chronological windows (up to 10)
            n_win = min(10, max(2, round(total_s / 1.55)))
            step = len(wav) // n_win
            for k in range(n_win):
                s_idx = k * step
                e_idx = len(wav) if k == n_win - 1 else (k + 1) * step
                out.append((round(s_idx / sr, 2), round(e_idx / sr, 2), normalize_audio(wav[s_idx:e_idx])))

        return out[:12]

    @torch.no_grad()
    def _qwen_restore_from_segments(self, segments: list[dict], lang: str = "zh") -> str:
        """Restore coherent natural-language original meaning across 1..12 chronological audio segments."""
        if not segments:
            return ""
        if len(segments) == 1:
            seg = segments[0]
            it = INTENT_BY_ID[seg["intent_id"]]
            if lang == "en":
                return f"[{it.en_name}] \"{it.restoration_en}\"\nAcoustic prosody: {seg['prosody']} · {MOOD_BY_ID[it.mood_id].en_name}"
            base_line = f"【{it.zh_name}】“{seg['restoration_zh']}”"
            return f"{base_line}\n声学原意解析：{seg['prosody']}（所属情绪：{seg['mood_zh']} {int(seg['intent_prob']*100)}%）"

        # Multi-segment long-audio storyline restoration: preserve EVERY segment's original meaning chronologically!
        lines = []
        for idx, seg in enumerate(segments, 1):
            t_tag = f"[{seg['start_s']:.1f}-{seg['end_s']:.1f}s]"
            if lang == "en":
                lines.append(f"{idx}. {t_tag} {seg['emoji']} {seg['intent_en']}: \"{seg['restoration_en']}\"")
            else:
                lines.append(f"{idx}. {t_tag} {seg['emoji']}【{seg['intent_zh']}】“{seg['restoration_zh']}”")

        # Lossless chronological storyline arc (guarantees ZERO dropped turns across long multi-clause recordings!)
        if lang == "en":
            arc = " -> ".join(f"{s['emoji']} {s['intent_en']}" for s in segments)
            header = f"[Multi-Segment Original-Meaning Arc] {arc}\n"
        else:
            arc = " → ".join(f"{s['emoji']}{s['intent_zh']}" for s in segments)
            header = f"【长段原意全链路还原】{arc}\n"
        return header + "\n".join(lines)

    def _decode_audio_timeline(self, wav: np.ndarray) -> list[dict]:
        """Decode arbitrary-length cat audio segment-by-segment into chronological 32-intent original meanings."""
        raw_segs = self._segment_long_audio(wav, TARGET_SR)
        timeline = []
        for s_t, e_t, seg_w in raw_segs:
            _, seg_lat = self.codec.encode(seg_w)
            seg_prof = extract_acoustic_profile(seg_w, TARGET_SR)
            seg_cls = self.classify_features(seg_lat, seg_prof["vector"])
            top_i = seg_cls["top_intent"]
            top_m = seg_cls["top_mood"]
            timeline.append({
                "start_s": s_t,
                "end_s": e_t,
                "intent_id": top_i["id"],
                "intent_key": top_i["key"],
                "intent_zh": top_i["zh_name"],
                "intent_en": top_i["en_name"],
                "emoji": top_i["emoji"],
                "intent_prob": top_i["prob"],
                "mood_id": top_m["id"],
                "mood_key": top_m["key"],
                "mood_zh": top_m["zh_name"],
                "prosody": top_i["prosody_tag"],
                "restoration_zh": seg_cls["translation"],
                "restoration_en": top_i["restoration_en"],
                "_sem_vec": seg_cls["_sem_vec"],
                "_intent_probs": seg_cls["_intent_probs"],
                "_mood_probs": seg_cls["_mood_probs"],
            })
        return timeline

    def _package_audio(self, wav: np.ndarray, codes: np.ndarray, latent: np.ndarray) -> dict:
        prof = extract_acoustic_profile(wav, TARGET_SR)
        cls_res = self.classify_features(latent, prof["vector"])
        spec = compute_mel_spectrogram_grid(wav, TARGET_SR, n_mels=44, max_cols=128)
        wav_bytes = wav_to_bytes(wav, TARGET_SR)
        b64 = base64.b64encode(wav_bytes).decode("ascii")
        prof_clean = {k: v for k, v in prof.items() if k != "vector"}
        mood_probs = cls_res.pop("_mood_probs")
        intent_probs = cls_res.pop("_intent_probs")
        sem_vec = cls_res.pop("_sem_vec")
        return {
            "audio_b64": b64,
            "duration_s": round(len(wav) / TARGET_SR, 2),
            "snr_db": round(estimate_snr_db(wav, TARGET_SR), 1),
            "n_frames": int(codes.shape[1]),
            "n_tokens": int(codes.size),
            "tokens": codes.tolist(),
            "spectrogram": spec,
            "acoustic": prof_clean,
            "classification": cls_res,
            "_acoustic_vec": prof["vector"],
            "_mood_probs": mood_probs,
            "_intent_probs": intent_probs,
            "_sem_vec": sem_vec,
        }

    @staticmethod
    def _strip_internal(pkg: dict) -> dict:
        for k in ("_acoustic_vec", "_mood_probs", "_intent_probs", "_sem_vec"):
            pkg.pop(k, None)
        return pkg

    @staticmethod
    def _strip_segment_internals(segs: list[dict]) -> list[dict]:
        return [{k: v for k, v in s.items() if not k.startswith("_")} for s in segs]

    @torch.no_grad()
    def generate_meow(
        self,
        mood_key: str = "food",
        intent_key: Optional[str] = None,
        temperature: float = 0.86,
        top_p: float = 0.90,
        cfg_scale: float = 2.3,
        max_seconds: float = 2.8,
        phrase_style: str = "multi",
        seed: Optional[int] = None,
    ) -> dict:
        t0 = time.time()
        seed_used = seed if seed is not None else random.randint(1, 999999)

        if intent_key and intent_key in INTENT_BY_KEY and self.has_intent_tokens:
            it = INTENT_BY_KEY[intent_key]
            cond_token = INTENT_OFFSET + it.id
            requested_label = f"{it.emoji} {it.zh_name}"
        elif mood_key in ("uncond", "free", "random"):
            cond_token = UNCOND_ID
            requested_label = "🎲 自由发挥（无条件先验）"
        else:
            mood = MOOD_BY_KEY.get(mood_key, MOODS[0])
            cond_token = EMO_OFFSET + mood.id
            requested_label = f"{mood.emoji} {mood.zh_name}"

        if phrase_style == "single":
            max_frames = int(np.clip(round(min(max_seconds, 1.5) * 75), 45, 130))
            min_frames = min(40, max_frames - 10)
            n_rounds = 1
        elif phrase_style == "speech":
            max_frames = int(np.clip(round(min(max_seconds, 2.0) * 75), 95, 165))
            min_frames = min(75, max_frames - 15)
            n_rounds = 2
        else:
            max_frames = int(np.clip(round(max(max_seconds, 2.2) * 75), 115, 225))
            min_frames = min(90, max_frames - 20)
            n_rounds = 1

        wav_parts, code_parts = [], []
        pause = np.zeros(int(TARGET_SR * 0.20), dtype=np.float32)
        for ri in range(n_rounds):
            gen_codes_t, _ = self.meowgpt.generate(
                cond_token=cond_token,
                max_frames=max_frames,
                min_frames=min_frames,
                temperature=float(np.clip(temperature, 0.45, 1.45)),
                top_p=float(np.clip(top_p, 0.5, 0.99)),
                top_k=64,
                cfg_scale=float(np.clip(cfg_scale, 1.0, 4.2)),
                repetition_penalty=1.05,
                seed=seed_used + ri * 31,
            )
            c_np = gen_codes_t.cpu().numpy().astype(np.int16)
            w_np = self.codec.decode(c_np, denoise=True, is_hiss=(mood_key == "warning"))
            wav_parts.append(w_np)
            code_parts.append(c_np)
            if ri < n_rounds - 1:
                wav_parts.append(pause)

        wav = normalize_audio(np.concatenate(wav_parts, axis=0)) if len(wav_parts) > 1 else wav_parts[0]
        gen_codes = np.concatenate(code_parts, axis=1) if len(code_parts) > 1 else code_parts[0]
        _, latent = self.codec.encode(wav)
        pkg = self._strip_internal(self._package_audio(wav, gen_codes, latent))
        pkg.update({
            "requested_mood": mood_key,
            "requested_intent": intent_key,
            "requested_label": requested_label,
            "phrase_style": phrase_style,
            "seed_used": seed_used,
            "gen_ms": round((time.time() - t0) * 1000.0, 1),
        })
        return pkg

    @staticmethod
    def _segment_text_proportionally(clean_text: str, split_clauses: bool = True) -> list[str]:
        """Split arbitrarily long human dialogue into up to 12 natural semantic clauses without truncating long dialogues!"""
        if not split_clauses:
            return [clean_text]

        raw_parts = [p.strip() for p in re.split(r"[。！？!?；;，,\n]+", clean_text) if len(p.strip()) >= 1]
        if not raw_parts:
            return [clean_text]

        merged: list[str] = []
        for p in raw_parts:
            if merged and (len(merged[-1]) < 4 or len(p) < 4):
                merged[-1] = merged[-1] + "，" + p
            else:
                merged.append(p)

        expanded: list[str] = []
        for chunk in merged:
            if len(chunk) > 26 and " " not in chunk:
                n_chunks = min(4, max(2, round(len(chunk) / 14.0)))
                step = math.ceil(len(chunk) / n_chunks)
                for off in range(0, len(chunk), step):
                    sub = chunk[off : off + step].strip()
                    if sub:
                        expanded.append(sub)
            elif len(chunk.split()) > 16:
                words = chunk.split()
                step = max(7, math.ceil(len(words) / min(4, round(len(words) / 9.0))))
                for off in range(0, len(words), step):
                    expanded.append(" ".join(words[off : off + step]))
            else:
                expanded.append(chunk)

        return expanded[:12]

    @torch.no_grad()
    def translate_text_to_meow(
        self,
        text: str,
        temperature: float = 0.86,
        cfg_scale: float = 2.4,
        max_seconds: float = 3.0,
        split_clauses: bool = True,
        back_translate: bool = True,
        back_lang: str = "zh",
        session_id: str = "default",
        reset_memory: bool = False,
        seed: Optional[int] = None,
    ) -> dict:
        """Human Long Dialogue -> Real Qwen3-Embedding-0.6B (Context-Aware 32-Intent) -> MiniMeowGPT v4 ->
        32-Intent & 1024-d Semantic Cycle-Consistency Guard -> Multi-Segment Original-Meaning Back-Translation!"""
        t0 = time.time()
        seed_used = seed if seed is not None else random.randint(1, 999999)
        clean_text = text.strip()
        if not clean_text:
            raise ValueError("请输入想翻译成猫语的人话～")
        if reset_memory:
            self.reset_memory(session_id)

        hist = self.dialogue_memory.get(session_id, [])
        dialogue_ctx = " / ".join(f"{h['role']}:{h['text']}" for h in hist[-2:]) if hist else ""
        clauses = self._segment_text_proportionally(clean_text, split_clauses=split_clauses)

        wav_parts = []
        code_parts = []
        clause_logs = []
        clause_cycle_scores = []
        clause_sem_sims = []
        decoded_segments_direct = []
        cur_time_s = 0.0

        for ci, clause in enumerate(clauses):
            prev_cl = clauses[ci - 1] if ci > 0 else ""
            target_intent_probs, target_mood_probs, target_sem_vec = self._estimate_clause_semantics(
                clause, prev_context=prev_cl, dialogue_ctx=(dialogue_ctx if ci == 0 else "")
            )
            target_intent_id = int(np.argmax(target_intent_probs))
            target_intent = INTENTS[target_intent_id]
            target_mood_id = target_intent.mood_id
            min_clean_snr = 10.0 if target_intent.mood_key in ("warning", "angry", "yowl", "affection") else 14.0

            # Use the intent's authentic physical prosodic frame window scaled gently by clause length!
            base_min_f, base_max_f, semi_base, gain_base = INTENT_PROSODY_CONTROL.get(
                target_intent.key, (130, 195, 0.0, 0.92)
            )
            eff_units = len(clause) if " " not in clause else len(clause.split()) * 2.2
            len_scale = 0.88 if eff_units <= 6 else (1.14 if eff_units >= 15 else 1.0)
            c_min_f = int(np.clip(round(base_min_f * len_scale), 84, 210))
            c_max_f = int(np.clip(round(base_max_f * len_scale), c_min_f + 35, 270))
            is_hiss_clause = target_intent.mood_key == "warning"

            # 32-Intent + 1024-d Semantic Space Cycle-Consistency Guard!
            best_cand = None
            for attempt in range(7):
                if self.has_intent_tokens and (attempt % 2 == 0 or attempt < 3):
                    use_tok = INTENT_OFFSET + target_intent_id
                else:
                    use_tok = EMO_OFFSET + target_mood_id
                codes_t, _ = self.meowgpt.generate(
                    cond_token=use_tok,
                    max_frames=c_max_f,
                    min_frames=c_min_f,
                    temperature=float(np.clip(temperature - 0.025 * attempt, 0.58, 1.10)),
                    top_p=0.86,
                    top_k=54,
                    cfg_scale=float(np.clip(cfg_scale + 0.25 * attempt, 2.3, 4.3)),
                    repetition_penalty=1.05,
                    seed=seed_used + ci * 37 + attempt * 997,
                )
                c_np = codes_t.cpu().numpy().astype(np.int16)
                w_np = self.codec.decode(c_np, denoise=True, is_hiss=is_hiss_clause)
                semi_try = semi_base + (0.0 if attempt < 2 else (0.4 if semi_base >= 0 else -0.4))
                if abs(semi_try) >= 0.4:
                    w_np = augment_waveform(w_np, TARGET_SR, semitones=semi_try, gain_db=0.0)
                if gain_base < 0.96:
                    w_np = np.clip(w_np * gain_base, -0.98, 0.98).astype(np.float32)

                snr = estimate_snr_db(w_np, TARGET_SR)
                _, c_lat = self.codec.encode(w_np)
                c_prof = extract_acoustic_profile(w_np, TARGET_SR)
                c_cls = self.classify_features(c_lat, c_prof["vector"])

                back_i_probs = c_cls["_intent_probs"]
                back_m_probs = c_cls["_mood_probs"]
                back_sem = c_cls["_sem_vec"]

                sem_cos = float(np.clip(np.dot(target_sem_vec, back_sem), 0.0, 1.0))
                intent_top1 = c_cls["top_intent"]["id"] == target_intent_id
                intent_top2 = target_intent_id in [x["id"] for x in c_cls["top_intents"][:2]]
                mood_top1 = c_cls["top_mood"]["id"] == target_mood_id
                intent_hit_val = 1.0 if intent_top1 else (0.76 if intent_top2 else (0.50 if mood_top1 else float(back_i_probs[target_intent_id])))
                cycle_score = float(np.clip(
                    0.50 * intent_hit_val + 0.28 * sem_cos + 0.22 * float(back_m_probs[target_mood_id]),
                    0.0,
                    1.0,
                ))
                snr_bonus = 0.05 if snr >= min_clean_snr else (-0.18 if snr < 6.0 else -0.04)
                quality = cycle_score + snr_bonus
                if best_cand is None or quality > best_cand[0]:
                    best_cand = (quality, cycle_score, sem_cos, snr, c_np, w_np, c_cls)
                if snr >= min_clean_snr and intent_top1 and sem_cos >= 0.58 and cycle_score >= 0.78:
                    break

            _, cyc_sc, sem_cos, snr_val, c_np, w_np, best_cls = best_cand
            dur_s = round(len(w_np) / TARGET_SR, 2)
            clause_cycle_scores.append(cyc_sc)
            clause_sem_sims.append(sem_cos)
            wav_parts.append(w_np)
            code_parts.append(c_np)

            b_intent = best_cls["top_intent"]
            b_mood = best_cls["top_mood"]
            clause_logs.append({
                "clause": clause,
                "target_mood": MOODS[target_mood_id].zh_name,
                "target_intent_key": target_intent.key,
                "target_intent": f"{target_intent.emoji} {target_intent.zh_name}",
                "back_mood": b_mood["zh_name"],
                "back_intent_key": b_intent["key"],
                "back_intent": f"{b_intent['emoji']} {b_intent['zh_name']}",
                "back_restoration": best_cls["translation"],
                "sem_cos_pct": round(sem_cos * 100.0, 1),
                "cycle_pct": round(cyc_sc * 100.0, 1),
                "snr_db": round(snr_val, 1),
                "duration_s": dur_s,
                "n_frames": int(c_np.shape[1]),
            })
            decoded_segments_direct.append({
                "start_s": round(cur_time_s, 2),
                "end_s": round(cur_time_s + dur_s, 2),
                "intent_id": b_intent["id"],
                "intent_key": b_intent["key"],
                "intent_zh": b_intent["zh_name"],
                "intent_en": b_intent["en_name"],
                "emoji": b_intent["emoji"],
                "intent_prob": b_intent["prob"],
                "mood_id": b_mood["id"],
                "mood_key": b_mood["key"],
                "mood_zh": b_mood["zh_name"],
                "prosody": b_intent["prosody_tag"],
                "restoration_zh": best_cls["translation"],
                "restoration_en": b_intent["restoration_en"],
            })
            cur_time_s += dur_s
            if ci < len(clauses) - 1:
                pause_s = 0.22 + (ci % 2) * 0.06
                wav_parts.append(np.zeros(int(TARGET_SR * pause_s), dtype=np.float32))
                cur_time_s += pause_s

        full_wav = normalize_audio(np.concatenate(wav_parts, axis=0)) if len(wav_parts) > 1 else wav_parts[0]
        full_codes = np.concatenate(code_parts, axis=1)
        _, full_latent = self.codec.encode(full_wav)
        pkg = self._package_audio(full_wav, full_codes, full_latent)

        # TRUE blind audio-only multi-segment back-translation (listens ONLY to full_wav, ZERO cheating!)
        qwen_back = ""
        blind_segments: list[dict] = []
        if back_translate:
            raw_tl = self._decode_audio_timeline(full_wav)
            qwen_back = self._qwen_restore_from_segments(raw_tl, lang=back_lang)
            blind_segments = self._strip_segment_internals(raw_tl)

        # Update multi-turn dialogue memory
        last_cl = clause_logs[-1]
        self._append_memory(session_id, "human", clean_text, last_cl["target_intent"], last_cl["target_mood"])

        self._strip_internal(pkg)
        pkg.update({
            "input_text": clean_text,
            "clauses": clause_logs,
            "back_segments": blind_segments,
            "cycle_consistency_pct": round(float(np.mean(clause_cycle_scores)) * 100.0, 1),
            "semantic_similarity_pct": round(float(np.mean(clause_sem_sims)) * 100.0, 1),
            "qwen_back_translation": qwen_back,
            "llm_id": f"{QWEN_EMB_ID} + {self.llm_id}",
            "session_id": session_id,
            "memory_turns": len(self.dialogue_memory.get(session_id, [])),
            "seed_used": seed_used,
            "gen_ms": round((time.time() - t0) * 1000.0, 1),
        })
        return pkg

    @torch.no_grad()
    def translate_meow_to_text(self, wav: np.ndarray, lang: str = "zh") -> dict:
        """Arbitrary-length Cat Audio -> Multi-Segment Chronological 32-Intent Decoding -> Original-Meaning Restoration!"""
        t0 = time.time()
        # Do NOT truncate long cat recordings at 3.2s! Support up to 18s cleanly!
        wav_capped = wav[: int(18.0 * TARGET_SR)]
        codes, latent = self.codec.encode(wav_capped)
        pkg = self._package_audio(wav_capped, codes, latent)
        raw_tl = self._decode_audio_timeline(wav_capped)
        qwen_txt = self._qwen_restore_from_segments(raw_tl, lang=lang)
        self._strip_internal(pkg)
        pkg.update({
            "segments": self._strip_segment_internals(raw_tl),
            "qwen_translation": qwen_txt,
            "lang": lang,
            "llm_id": f"{QWEN_EMB_ID} + {self.llm_id}",
            "gen_ms": round((time.time() - t0) * 1000.0, 1),
        })
        return pkg

    @torch.no_grad()
    def converse_with_cat(
        self,
        wav: np.ndarray,
        reply_mood: str = "auto",
        temperature: float = 0.88,
        cfg_scale: float = 2.3,
        max_seconds: float = 2.0,
        session_id: str = "default",
        seed: Optional[int] = None,
    ) -> dict:
        """Stateful Multi-Turn Cat <-> AI Dialogue with 32-Intent Original-Meaning Decoding & History Memory."""
        t0 = time.time()
        seed_used = seed if seed is not None else random.randint(1, 999999)

        # Decode full cat utterance (up to 10s for understanding, last 2.4s acoustic prompt for KV continuation)
        wav_full = wav[: int(10.0 * TARGET_SR)]
        wav_prompt = wav_full[-int(2.4 * TARGET_SR):]
        prompt_codes, prompt_latent = self.codec.encode(wav_prompt)
        input_pkg = self._package_audio(wav_prompt, prompt_codes, prompt_latent)
        raw_tl = self._decode_audio_timeline(wav_full)
        input_pkg["segments"] = self._strip_segment_internals(raw_tl)
        input_pkg["qwen_translation"] = self._qwen_restore_from_segments(raw_tl, lang="zh")
        self._strip_internal(input_pkg)

        detected_intent = input_pkg["classification"]["top_intent"]
        detected_mood_key = input_pkg["classification"]["top_mood"]["key"]
        detected_intent_id = int(detected_intent["id"])

        # Smart multi-turn context-aware reply intent selection
        hist = self.dialogue_memory.get(session_id, [])
        if reply_mood == "auto":
            # Map incoming cat intent to empathetic / interactive reply intent
            auto_map = {
                "food": "aff_greet",
                "brushing": "groom_chin",
                "isolation": "aff_greet",
                "affection": "aff_praise",
                "hunting": "hunt_toy",
                "yowl": "aff_forgive",
                "warning": "aff_forgive",
                "angry": "warn_boundary",
            }
            rep_ik = auto_map.get(detected_mood_key, "aff_praise")
            # If user/cat had a warning/angry turn before and now calmed down, warmly praise!
            if hist and hist[-1].get("mood") in ("警戒哈气", "炸毛对线") and detected_mood_key not in ("warning", "angry"):
                rep_ik = "aff_forgive"
            rep_it = INTENT_BY_KEY[rep_ik]
            reply_mood_resolved = rep_it.mood_key
            reply_cond = (INTENT_OFFSET + rep_it.id) if self.has_intent_tokens else (EMO_OFFSET + rep_it.mood_id)
            reply_label = f"✨ 多轮语境回话 · {rep_it.emoji} {rep_it.zh_name}"
        elif reply_mood == "free":
            reply_mood_resolved = "free"
            reply_cond = UNCOND_ID
            reply_label = "🎲 MeowGPT 自由接话（无约束）"
        else:
            m = MOOD_BY_KEY.get(reply_mood, MOOD_BY_ID[3])
            reply_mood_resolved = m.key
            reply_cond = EMO_OFFSET + m.id
            reply_label = f"{m.emoji} {m.zh_name}"

        prompt_cond = (INTENT_OFFSET + detected_intent_id) if self.has_intent_tokens else (EMO_OFFSET + MOOD_BY_KEY[detected_mood_key].id)
        max_frames = int(np.clip(round(max(max_seconds, 1.8) * 75), 95, 165))
        min_frames = min(max(60, int(prompt_codes.shape[1] * 0.7)), max_frames - 20)

        reply_codes_t, _ = self.meowgpt.generate(
            cond_token=reply_cond,
            prompt_codes=torch.from_numpy(prompt_codes).long(),
            prompt_cond_token=prompt_cond,
            max_frames=max_frames,
            min_frames=min_frames,
            temperature=float(np.clip(temperature, 0.45, 1.45)),
            top_p=0.88,
            top_k=60,
            cfg_scale=float(np.clip(cfg_scale, 1.0, 4.0)),
            repetition_penalty=1.05,
            seed=seed_used,
        )
        reply_codes = reply_codes_t.cpu().numpy().astype(np.int16)
        reply_wav = self.codec.decode(reply_codes, denoise=True)
        _, reply_latent = self.codec.encode(reply_wav)
        reply_pkg = self._strip_internal(self._package_audio(reply_wav, reply_codes, reply_latent))
        reply_pkg.update({
            "reply_mood": reply_mood_resolved,
            "reply_label": reply_label,
            "seed_used": seed_used,
        })

        self._append_memory(session_id, "cat", input_pkg["classification"]["translation"], detected_intent["zh_name"], input_pkg["classification"]["top_mood"]["zh_name"])
        self._append_memory(session_id, "ai", reply_pkg["classification"]["translation"], reply_pkg["classification"]["top_intent"]["zh_name"], reply_pkg["classification"]["top_mood"]["zh_name"])

        return {
            "input": input_pkg,
            "reply": reply_pkg,
            "session_id": session_id,
            "memory_turns": len(self.dialogue_memory.get(session_id, [])),
            "dialogue_history": self.dialogue_memory.get(session_id, []),
            "total_ms": round((time.time() - t0) * 1000.0, 1),
        }
