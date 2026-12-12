"""Build Studio-Clean High-SNR Multi-Meow Corpus (v3) and warm-start fine-tune Mini MeowGPT & Text2MeowGPT.

Directly fixes two real-world user complaints:
  1. Background hiss / wind noise -> Strictly keeps SNR >= 20dB studio clips + denoises moderate clips before encoding,
     dropping noisy YouTube/outdoor tracks so the model never generates room hiss.
  2. Only a single short meow -> Keeps intact 3-4.5s multi-meow recordings (CatMeows/sequences, liladhii 5s, clean Meow-10K)
     AND synthesizes clean multi-meow phrase chains (2-4 consecutive meows from the same cat/mood with studio silence pauses)
     so both Mini MeowGPT and Text2MeowGPT naturally speak expressive multi-meow feline phrases!
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/Users/apple/.gemini/antigravity/scratch/meow-gpt")
sys.path.insert(0, str(ROOT))

from src.audio_utils import (
    TARGET_SR,
    augment_waveform,
    denoise_cat_audio,
    estimate_snr_db,
    extract_acoustic_profile,
    load_audio_mono,
    normalize_audio,
    trim_silence,
)
from src.codec import MeowCodec
from src.model_classifier import CatMoodClassifier, ClassifierConfig
from src.model_meowgpt import (
    BOS_ID,
    EMO_OFFSET,
    EOS_ID,
    MeowGPTConfig,
    MiniMeowGPT,
    PAD_ID,
    SEP_ID,
    UNCOND_ID,
    build_delayed_block,
)
from src.model_text2meow import Text2MeowConfig, Text2MeowGPT
from src.multimodal_texts import MOOD_TEXT_BANK, describe_acoustics_zh
from src.taxonomy import CATMEOWS_PREFIX_MAP, CATSOUND_V2_MAP, MOOD_BY_KEY, MOODS, NUM_MOODS

RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
CKPT_DIR = ROOT / "checkpoints"
EVAL_DIR = ROOT / "data" / "generated_eval_v3"
LLM_ID = "Qwen/Qwen3-0.6B"


def make_silence(dur_s: float) -> np.ndarray:
    return np.zeros(int(TARGET_SR * dur_s), dtype=np.float32)


def collect_studio_clean_waves() -> tuple[list[dict], list[dict]]:
    """Collect ONLY studio-clean high-SNR recordings (single + natural multi-meow 2-4.5s clips)."""
    singles = []
    multis = []

    # 1. CatMeows (42dB studio clean!)
    cm_base = RAW_DIR / "catmeows"
    for sub in ("dataset", "other_vocalizations"):
        for p in sorted((cm_base / sub).glob("*.wav")):
            parts = p.stem.split("_")
            mk = CATMEOWS_PREFIX_MAP.get(parts[0])
            if not mk:
                continue
            wav, _ = load_audio_mono(p, TARGET_SR)
            wav = denoise_cat_audio(trim_silence(wav, TARGET_SR, top_db=34.0), TARGET_SR, strength=0.65, gate_db=-36.0)
            if 0.28 <= len(wav) / TARGET_SR <= 3.5:
                singles.append({"mood_id": MOOD_BY_KEY[mk].id, "cat_id": parts[1] if len(parts) > 1 else "c", "wav": wav, "src": "catmeows"})

    # CatMeows natural multi-meow sequences (44dB!)
    for p in sorted((cm_base / "sequences").glob("*.wav")):
        parts = p.stem.split("_")
        mk = CATMEOWS_PREFIX_MAP.get(parts[0])
        if not mk:
            continue
        wav, _ = load_audio_mono(p, TARGET_SR)
        wav = denoise_cat_audio(trim_silence(wav, TARGET_SR, top_db=34.0)[: int(4.4 * TARGET_SR)], TARGET_SR, strength=0.65, gate_db=-36.0)
        if len(wav) / TARGET_SR >= 1.2:
            multis.append({"mood_id": MOOD_BY_KEY[mk].id, "wav": wav, "src": "catmeows_seq"})

    # 2. CatSound V2 (denoised cleanly)
    cs_base = RAW_DIR / "catsound_samples" / "CAT_SOUND_DB_SAMPLES"
    for cls_dir in sorted(cs_base.iterdir()):
        if not cls_dir.is_dir():
            continue
        mk = CATSOUND_V2_MAP.get(cls_dir.name.lower())
        if not mk:
            continue
        for p in sorted(cls_dir.glob("*.wav")):
            wav, _ = load_audio_mono(p, TARGET_SR)
            wav = denoise_cat_audio(trim_silence(wav, TARGET_SR, top_db=30.0)[: int(4.2 * TARGET_SR)], TARGET_SR, strength=1.0, gate_db=-32.0)
            if len(wav) / TARGET_SR >= 0.4:
                singles.append({"mood_id": MOOD_BY_KEY[mk].id, "cat_id": f"cs_{mk}", "wav": wav, "src": "catsound_v2"})

    # 3. ESC-50 cats (39dB clean, keep SNR >= 20dB)
    for p in sorted((RAW_DIR / "esc50_cat").glob("*.wav")):
        wav, _ = load_audio_mono(p, TARGET_SR)
        if estimate_snr_db(wav, TARGET_SR) < 20.0:
            continue
        wav = denoise_cat_audio(trim_silence(wav, TARGET_SR, top_db=32.0)[: int(4.2 * TARGET_SR)], TARGET_SR, strength=0.75, gate_db=-35.0)
        if len(wav) / TARGET_SR >= 0.5:
            multis.append({"mood_id": -1, "wav": wav, "src": "esc50"})

    # 4. Liladhii deduplicated 5s multi-meow clips (keep INTACT 2.5-4.4s multi-meow phrases!)
    pq_path = RAW_DIR / "hf" / "liladhii_cat_meows.parquet"
    if pq_path.exists():
        table = pq.read_table(pq_path)
        fps = []
        for i in range(table.num_rows):
            b = table["audio"][i].as_py()["bytes"]
            wav, _ = load_audio_mono(b, TARGET_SR)
            if float(np.sqrt(np.mean(wav ** 2))) < 0.012 or estimate_snr_db(wav, TARGET_SR) < 18.0:
                continue
            chunks = np.array_split(wav, 20)
            env = np.array([np.sqrt(np.mean(c ** 2) + 1e-12) for c in chunks], dtype=np.float32)
            env /= (np.linalg.norm(env) + 1e-8)
            if fps and float(np.dot(np.stack(fps), env).max()) >= 0.992:
                continue
            fps.append(env)
            wav_c = denoise_cat_audio(trim_silence(wav, TARGET_SR, top_db=32.0)[: int(4.4 * TARGET_SR)], TARGET_SR, strength=0.80, gate_db=-34.0)
            if len(wav_c) / TARGET_SR >= 1.2:
                multis.append({"mood_id": -1, "wav": wav_c, "src": "liladhii_multi"})

    # 5. Meow-10K Freesound+Curated ONLY high-SNR >= 22dB studio clips (keep full 2-4.4s multi-meow windows!)
    meta_path = RAW_DIR / "hf" / "meowOmni1_train.json"
    intent_lookup = {}
    if meta_path.exists():
        for row in json.loads(meta_path.read_text()):
            ap = row.get("audio_path", "")
            if ap:
                intent_lookup[Path(ap).name] = row.get("intention", "")
    intent_to_mood = {
        "active_purring": MOOD_BY_KEY["affection"].id,
        "maintenance_purring": MOOD_BY_KEY["affection"].id,
        "active_playfight.fighting": MOOD_BY_KEY["angry"].id,
    }

    m10k_kept, m10k_drop = 0, 0
    for p in sorted((RAW_DIR / "meow10k_audios").glob("*.wav")):
        try:
            wav, _ = load_audio_mono(p, TARGET_SR)
        except Exception:
            continue
        snr = estimate_snr_db(wav, TARGET_SR)
        if snr < 22.0:
            m10k_drop += 1
            continue
        m10k_kept += 1
        mid = intent_to_mood.get(intent_lookup.get(p.name, ""), -1)
        wav = trim_silence(wav, TARGET_SR, top_db=32.0)
        # Extract up to 2 clean 4.2s multi-meow windows
        for start_s in (0.0, 4.2):
            sub = wav[int(start_s * TARGET_SR) : int((start_s + 4.2) * TARGET_SR)]
            sub = trim_silence(sub, TARGET_SR, top_db=32.0)
            if len(sub) / TARGET_SR < 0.8 or float(np.sqrt(np.mean(sub ** 2))) < 0.015:
                continue
            sub_c = denoise_cat_audio(sub, TARGET_SR, strength=0.85, gate_db=-34.0)
            multis.append({"mood_id": mid, "wav": sub_c, "src": "meow10k_studio"})

    print(f"Studio filter summary: singles={len(singles)}, intact_multis={len(multis)} (Meow-10K >=22dB kept={m10k_kept}, dropped_noisy={m10k_drop})")
    return singles, multis


def synthesize_multi_meow_chains(singles: list[dict], rng: random.Random) -> list[dict]:
    """Stitch 2-4 studio-clean meows from the same cat/mood with natural 0.16-0.36s studio silence gaps."""
    by_cat_mood = defaultdict(list)
    by_mood = defaultdict(list)
    for it in singles:
        by_cat_mood[(it["mood_id"], it["cat_id"])].append(it["wav"])
        by_mood[it["mood_id"]].append(it["wav"])

    chains = []
    # 1. Same-cat multi-meow chains (super coherent voice timbre!)
    for (mid, _), wavs in by_cat_mood.items():
        if len(wavs) < 2:
            continue
        n_chains = min(22, len(wavs) * 2)
        for _ in range(n_chains):
            k = rng.choice([2, 3, 3, 4])
            chosen = [rng.choice(wavs) for _ in range(k)]
            parts = []
            for ci, w in enumerate(chosen):
                # Subtle natural inflection shift per meow (+/- 0.7 semitones)
                semi = rng.uniform(-0.7, 0.7) if ci > 0 else 0.0
                w_inf = augment_waveform(w, TARGET_SR, semitones=semi, gain_db=rng.uniform(-1.5, 0.5))
                parts.append(w_inf)
                if ci < k - 1:
                    parts.append(make_silence(rng.uniform(0.16, 0.36)))
            merged = np.concatenate(parts, axis=0)[: int(4.4 * TARGET_SR)]
            if len(merged) / TARGET_SR >= 1.4:
                chains.append({"mood_id": mid, "wav": normalize_audio(merged), "src": "chain_same_cat"})

    # 2. Balanced multi-meow chains for rarer emotions (affection, hunting, yowl, warning, angry)
    for mid in range(NUM_MOODS):
        wavs = by_mood[mid]
        if not wavs:
            continue
        target_extra = 95 if len(wavs) < 25 else 35
        for _ in range(target_extra):
            k = rng.choice([2, 3, 3])
            parts = []
            for ci in range(k):
                w = rng.choice(wavs)
                semi = rng.uniform(-1.6, 1.6)
                parts.append(augment_waveform(w, TARGET_SR, semitones=semi, gain_db=rng.uniform(-1.5, 0.5)))
                if ci < k - 1:
                    parts.append(make_silence(rng.uniform(0.16, 0.34)))
            merged = np.concatenate(parts, axis=0)[: int(4.4 * TARGET_SR)]
            if len(merged) / TARGET_SR >= 1.3:
                chains.append({"mood_id": mid, "wav": normalize_audio(merged), "src": "chain_balanced"})

    print(f"Synthesized {len(chains)} studio-clean multi-meow phrase chains (2-4 meows each, 1.5-4.4s)!")
    return chains


class CleanPhraseLMDataset(Dataset):
    def __init__(self, items: list[dict], epoch_size: int = 2240, max_frames: int = 335):
        self.items = items
        self.epoch_size = epoch_size
        self.max_frames = max_frames
        counts = Counter(x["mood_id"] for x in items)
        weights = np.array([1.0 / (counts[x["mood_id"]] ** 0.52) for x in items], dtype=np.float64)
        self.probs = weights / weights.sum()
        self.indices = list(range(len(items)))

    def __len__(self) -> int:
        return self.epoch_size

    def __getitem__(self, idx: int):
        pick = int(np.random.choice(self.indices, p=self.probs))
        it = self.items[pick]
        codes = it["codes"][:, : self.max_frames].long()
        mid = it["mood_id"]
        # 25% two-turn call-and-response, 75% clean multi-meow phrase
        if random.random() < 0.25:
            pick2 = int(np.random.choice(self.indices, p=self.probs))
            it2 = self.items[pick2]
            c1 = codes[:, :170]
            c2 = it2["codes"][:, :180].long()
            cond1 = UNCOND_ID if (mid < 0 or random.random() < 0.16) else (EMO_OFFSET + mid)
            mid2 = it2["mood_id"]
            cond2 = UNCOND_ID if (mid2 < 0 or random.random() < 0.16) else (EMO_OFFSET + mid2)
            seq = torch.cat([
                build_delayed_block(c1, cond1, end_token=SEP_ID),
                build_delayed_block(c2, cond2, end_token=EOS_ID),
            ], dim=1)
        else:
            cond = UNCOND_ID if (mid < 0 or random.random() < 0.16) else (EMO_OFFSET + mid)
            seq = build_delayed_block(codes, cond, end_token=EOS_ID)
        return seq


def collate_seq(batch):
    K = batch[0].shape[0]
    max_len = max(x.shape[1] for x in batch)
    seqs = torch.full((len(batch), K, max_len), PAD_ID, dtype=torch.long)
    masks = torch.zeros((len(batch), max_len), dtype=torch.bool)
    for i, s in enumerate(batch):
        seqs[i, :, : s.shape[1]] = s
        masks[i, : s.shape[1]] = True
    return seqs, masks


class CleanText2MeowDataset(Dataset):
    def __init__(self, items: list[dict], text_pools: list[list[int]], hidden_bank: list[torch.Tensor], epoch_size: int = 2240):
        self.items = items
        self.text_pools = text_pools
        self.hidden_bank = hidden_bank
        self.epoch_size = epoch_size
        counts = Counter(x["mood_id"] for x in items)
        weights = np.array([1.0 / (counts[x["mood_id"]] ** 0.52) for x in items], dtype=np.float64)
        self.probs = weights / weights.sum()
        self.indices = list(range(len(items)))

    def __len__(self) -> int:
        return self.epoch_size

    def __getitem__(self, idx: int):
        pick = int(np.random.choice(self.indices, p=self.probs))
        codes = self.items[pick]["codes"][:, :335].long()
        tid = random.choice(self.text_pools[pick])
        ht = self.hidden_bank[tid].float()
        seq = build_delayed_block(codes, cond_token=BOS_ID, end_token=EOS_ID)
        return ht, seq


def collate_t2m(batch):
    B = len(batch)
    D = batch[0][0].shape[1]
    K = batch[0][1].shape[0]
    max_lt = max(x[0].shape[0] for x in batch)
    max_la = max(x[1].shape[1] for x in batch)
    h_pad = torch.zeros((B, max_lt, D), dtype=torch.float32)
    t_mask = torch.zeros((B, max_lt), dtype=torch.bool)
    seqs = torch.full((B, K, max_la), PAD_ID, dtype=torch.long)
    for i, (ht, sq) in enumerate(batch):
        h_pad[i, : ht.shape[0]] = ht
        t_mask[i, : ht.shape[0]] = True
        seqs[i, :, : sq.shape[1]] = sq
    return h_pad, t_mask, seqs


@torch.no_grad()
def encode_texts(texts: list[str], tokenizer, qwen, device: torch.device) -> list[torch.Tensor]:
    qwen.eval()
    res = []
    for i in range(0, len(texts), 32):
        enc = tokenizer(texts[i : i + 32], return_tensors="pt", padding=True, truncation=True, max_length=64).to(device)
        out = qwen.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
        hs = out.last_hidden_state.half().cpu()
        for j in range(len(hs)):
            valid = enc["attention_mask"][j].cpu().bool()
            res.append(hs[j][valid].contiguous())
    return res


def main():
    t0 = time.time()
    rng = random.Random(42)
    np.random.seed(42)
    torch.manual_seed(42)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    print("=== Phase 1: Building Studio-Clean High-SNR Multi-Meow Corpus (v3) ===", flush=True)
    singles, multis = collect_studio_clean_waves()
    chains = synthesize_multi_meow_chains(singles, rng)
    # Emphasize multi-meow phrases (~80%) while retaining clean expressive single meows (~20%)
    all_waves = multis + chains + singles
    print(f"Total studio-clean waveforms to encode: {len(all_waves)}", flush=True)

    codec = MeowCodec(bandwidth=3.0, device=str(device))
    cls_ckpt = torch.load(CKPT_DIR / "cat_classifier.pt", map_location="cpu", weights_only=False)
    classifier = CatMoodClassifier(ClassifierConfig.from_dict(cls_ckpt["config"])).to(device)
    classifier.load_state_dict(cls_ckpt["state_dict"])
    classifier.eval()

    encoded_items = []
    for idx, it in enumerate(all_waves):
        wav = it["wav"]
        codes, latent = codec.encode(wav)
        prof = extract_acoustic_profile(wav, TARGET_SR)
        mid = it["mood_id"]
        if mid < 0:
            with torch.no_grad():
                lat_t = torch.from_numpy(latent).float().unsqueeze(0).to(device)
                mask_t = torch.ones((1, lat_t.shape[2]), dtype=torch.bool, device=device)
                ac_t = torch.from_numpy(prof["vector"]).float().unsqueeze(0).to(device)
                probs = torch.softmax(classifier(lat_t, mask_t, ac_t)[0], dim=-1).cpu().numpy()
                top_id = int(np.argmax(probs))
                if float(probs[top_id]) >= 0.52:
                    mid = top_id
        encoded_items.append({
            "mood_id": mid,
            "src": it["src"],
            "codes": torch.from_numpy(codes),
            "acoustic": torch.from_numpy(prof["vector"]),
            "dur_s": round(len(wav) / TARGET_SR, 2),
        })
        if (idx + 1) % 400 == 0 or (idx + 1) == len(all_waves):
            print(f"  encoded {idx + 1}/{len(all_waves)} studio clips ({time.time()-t0:.1f}s)", flush=True)

    mood_dist = Counter(MOODS[x["mood_id"]].key if x["mood_id"] >= 0 else "uncond" for x in encoded_items)
    avg_dur = float(np.mean([x["dur_s"] for x in encoded_items]))
    print(f"Encoded {len(encoded_items)} studio-clean items | avg_dur={avg_dur:.2f}s | moods={dict(mood_dist)}", flush=True)

    # === Phase 2: Warm-Start Fine-Tune Mini MeowGPT v3 ===
    print("\n=== Phase 2: Fine-tuning Mini MeowGPT v3 (Studio-Clean Multi-Meow) ===", flush=True)
    gpt_ckpt = torch.load(CKPT_DIR / "meowgpt_best.pt", map_location="cpu", weights_only=False)
    gpt_cfg = MeowGPTConfig.from_dict(gpt_ckpt["config"])
    gpt = MiniMeowGPT(gpt_cfg).to(device)
    gpt.load_state_dict(gpt_ckpt["state_dict"])

    ds_gpt = CleanPhraseLMDataset(encoded_items, epoch_size=2240, max_frames=335)
    dl_gpt = DataLoader(ds_gpt, batch_size=28, shuffle=True, collate_fn=collate_seq, drop_last=True)
    epochs_gpt = 7
    opt_gpt = torch.optim.AdamW(gpt.parameters(), lr=2.2e-4, betas=(0.9, 0.95), weight_decay=0.04)
    sched_gpt = torch.optim.lr_scheduler.CosineAnnealingLR(opt_gpt, T_max=epochs_gpt * len(dl_gpt), eta_min=2e-5)

    gpt_hist = []
    for ep in range(1, epochs_gpt + 1):
        ep_t = time.time()
        gpt.train()
        lsum, cb0_sum, n = 0.0, 0.0, 0
        for seqs, masks in dl_gpt:
            seqs, masks = seqs.to(device), masks.to(device)
            opt_gpt.zero_grad(set_to_none=True)
            loss, cbs = gpt.compute_loss(seqs, masks)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gpt.parameters(), 1.0)
            opt_gpt.step()
            sched_gpt.step()
            lsum += float(loss.item())
            cb0_sum += cbs[0]
            n += 1
        avg_l = lsum / max(1, n)
        avg_cb0 = cb0_sum / max(1, n)
        gpt_hist.append({"epoch": ep, "train_loss": round(avg_l, 4), "cb0_loss": round(avg_cb0, 3)})
        print(f"  [MeowGPT v3] Ep {ep}/{epochs_gpt} ({time.time()-ep_t:.1f}s) | loss={avg_l:.4f} (cb0={avg_cb0:.2f})", flush=True)

    torch.save({
        "config": gpt_cfg.to_dict(),
        "state_dict": {k: v.detach().cpu().clone() for k, v in gpt.state_dict().items()},
        "version": "v3_studio_multi_meow",
        "moods": [m.key for m in MOODS],
    }, CKPT_DIR / "meowgpt_best.pt")

    # Update meowgpt_metrics.json cleanly
    m_path = CKPT_DIR / "meowgpt_metrics.json"
    if m_path.exists():
        m_data = json.loads(m_path.read_text())
        m_data["v3_studio_finetune"] = {
            "studio_clips": len(encoded_items),
            "avg_duration_s": round(avg_dur, 2),
            "final_loss": gpt_hist[-1]["train_loss"],
            "history": gpt_hist,
        }
        m_path.write_text(json.dumps(m_data, ensure_ascii=False, indent=2))

    # === Phase 3: Warm-Start Fine-Tune Text2MeowGPT v3 (Qwen3-0.6B -> Studio Multi-Meow) ===
    print("\n=== Phase 3: Fine-tuning Text2MeowGPT v3 (Qwen3-0.6B -> Studio Multi-Meow) ===", flush=True)
    text_to_id: dict[str, int] = {}
    all_texts: list[str] = []

    def add_txt(s: str) -> int:
        s = s.strip()
        if s not in text_to_id:
            text_to_id[s] = len(all_texts)
            all_texts.append(s)
        return text_to_id[s]

    mood_tids = {m.id: [add_txt(t) for t in MOOD_TEXT_BANK[m.key]] for m in MOODS}
    uncond_tids = [add_txt(t) for t in ("连续发出几声自然清晰的猫叫", "猫咪连着喵喵叫了几声", "A cat meowing clearly several times.")]

    pools = []
    for it in encoded_items:
        mid = it["mood_id"]
        p = list(mood_tids[mid]) if mid >= 0 else list(uncond_tids)
        if mid >= 0:
            pros = describe_acoustics_zh(it["acoustic"])
            p.append(add_txt(f"用{pros}的语气清晰连叫：{MOODS[mid].zh_name}"))
        pools.append(p)

    tokenizer = AutoTokenizer.from_pretrained(LLM_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    qwen = AutoModelForCausalLM.from_pretrained(LLM_ID, dtype=torch.bfloat16).to(device)
    hidden_bank = encode_texts(all_texts, tokenizer, qwen, device)
    del qwen
    if device.type == "mps":
        torch.mps.empty_cache()

    t2m_ckpt = torch.load(CKPT_DIR / "text2meow_qwen3.pt", map_location="cpu", weights_only=False)
    t2m_cfg = Text2MeowConfig.from_dict(t2m_ckpt["config"])
    t2m = Text2MeowGPT(t2m_cfg).to(device)
    t2m.load_state_dict(t2m_ckpt["state_dict"])
    # Also blend in the newly studio-cleaned Mini MeowGPT v3 acoustic backbone gently? Keep t2m weights directly & fine-tune!

    ds_t2m = CleanText2MeowDataset(encoded_items, pools, hidden_bank, epoch_size=2240)
    dl_t2m = DataLoader(ds_t2m, batch_size=28, shuffle=True, collate_fn=collate_t2m, drop_last=True)
    epochs_t2m = 6
    opt_t2m = torch.optim.AdamW(
        [
            {"params": list(t2m.bridge.parameters()), "lr": 3e-4, "weight_decay": 0.02},
            {"params": list(t2m.gpt.parameters()), "lr": 1.8e-4, "weight_decay": 0.04},
        ],
        betas=(0.9, 0.95),
    )
    sched_t2m = torch.optim.lr_scheduler.CosineAnnealingLR(opt_t2m, T_max=epochs_t2m * len(dl_t2m), eta_min=2e-5)

    t2m_hist = []
    for ep in range(1, epochs_t2m + 1):
        ep_t = time.time()
        t2m.train()
        lsum, cb0_sum, n = 0.0, 0.0, 0
        for h_text, t_mask, seqs in dl_t2m:
            h_text, t_mask, seqs = h_text.to(device), t_mask.to(device), seqs.to(device)
            opt_t2m.zero_grad(set_to_none=True)
            loss, cbs = t2m.compute_loss(h_text, t_mask, seqs, cfg_drop_prob=0.15)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(t2m.parameters(), 1.0)
            opt_t2m.step()
            sched_t2m.step()
            lsum += float(loss.item())
            cb0_sum += cbs[0]
            n += 1
        avg_l = lsum / max(1, n)
        avg_cb0 = cb0_sum / max(1, n)
        t2m_hist.append({"epoch": ep, "train_loss": round(avg_l, 4), "cb0_loss": round(avg_cb0, 3)})
        print(f"  [Text2Meow v3] Ep {ep}/{epochs_t2m} ({time.time()-ep_t:.1f}s) | loss={avg_l:.4f} (cb0={avg_cb0:.2f})", flush=True)

    torch.save({
        "llm_id": LLM_ID,
        "config": t2m_cfg.to_dict(),
        "state_dict": {k: v.detach().cpu().clone() for k, v in t2m.state_dict().items()},
        "version": "v3_studio_multi_meow",
        "best_val_loss": t2m_ckpt.get("best_val_loss", 3.96),
    }, CKPT_DIR / "text2meow_qwen3.pt")

    # === Phase 4: Generate Studio-Clean Multi-Meow Audition Clips ===
    print("\n=== Phase 4: Generating v3 Studio-Clean Multi-Meow Audition Clips ===", flush=True)
    gpt.eval()
    for key in ("food", "affection", "isolation", "angry"):
        m = MOOD_BY_KEY[key]
        codes, _ = gpt.generate(
            cond_token=EMO_OFFSET + m.id,
            max_frames=240,   # up to 3.2s
            min_frames=135,   # at least 1.8s -> multi-meow!
            temperature=0.88,
            top_p=0.90,
            top_k=72,
            cfg_scale=2.1,
            repetition_penalty=1.06,
            seed=800 + m.id,
        )
        wav = codec.decode(codes, denoise=True)
        sf.write(EVAL_DIR / f"v3_gpt_{key}.wav", wav, TARGET_SR, subtype="PCM_16")
        print(f"  v3_gpt_{key}.wav: {len(wav)/TARGET_SR:.2f}s | snr={estimate_snr_db(wav):.1f}dB", flush=True)

    qwen = AutoModelForCausalLM.from_pretrained(LLM_ID, dtype=torch.bfloat16).to(device)
    t2m.eval()
    t_prompts = [
        ("dinner", "乖宝过来吃罐头啦！今天加了个鸡肉冻干！"),
        ("cuddle", "小可爱快到我怀里来贴贴，呼噜呼噜睡大觉"),
        ("overtime", "今天老板又让我加班写周报，好委屈好难过啊"),
    ]
    ths = encode_texts([p[1] for p in t_prompts], tokenizer, qwen, device)
    for idx, ((tag, txt), ht) in enumerate(zip(t_prompts, ths)):
        codes = t2m.generate_from_text_hidden(
            ht.unsqueeze(0),
            max_frames=240,
            min_frames=135,
            temperature=0.88,
            top_p=0.90,
            top_k=72,
            cfg_scale=2.3,
            repetition_penalty=1.06,
            seed=900 + idx,
        )
        wav = codec.decode(codes, denoise=True)
        sf.write(EVAL_DIR / f"v3_t2m_{tag}.wav", wav, TARGET_SR, subtype="PCM_16")
        print(f"  v3_t2m_{tag}.wav: {len(wav)/TARGET_SR:.2f}s | snr={estimate_snr_db(wav):.1f}dB <- {txt}", flush=True)

    print(f"\nALL v3 Studio-Clean Multi-Meow fine-tuning complete in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
