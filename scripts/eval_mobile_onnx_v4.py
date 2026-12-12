"""Verify the exact exported Android v2.0.0 pure-ONNX offline suite (REAL Qwen3-Embedding-0.6B INT4 + 32-Intent MeowGPT v4 + CatSemanticDecoder v4)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

ROOT = Path("/Users/apple/.gemini/antigravity/scratch/meow-gpt")
sys.path.insert(0, str(ROOT))

from scripts.eval_mobile_onnx_cycle import run_kv_gen
from src.audio_utils import TARGET_SR, augment_waveform, denoise_cat_audio, estimate_snr_db, extract_acoustic_profile
from src.taxonomy import INTENT_BY_KEY, INTENT_PROSODY_CONTROL, INTENTS

MODELS = ROOT / "android" / "app" / "src" / "main" / "assets" / "models"

HARD_TESTS = [
    ("warn_knock", "今天别想吃罐头了！刚才谁把桌上的花盆推下去的？"),
    ("food_meal", "主子您老人家大驾光临，奴才这就给您开米其林三星晚宴"),
    ("hunt_bird", "窗台外面落了只小麻雀，一直在玻璃前蹦跶，快别睡了"),
    ("iso_miss", "这几天出差没法回家陪你，你一个人在屋里肯定无聊坏了吧"),
    ("warn_furniture", "Don't you dare touch my keyboard again or no tuna treats tonight!"),
    ("aff_sleep", "外面下暴雨好冷，快钻进被窝里，咱俩贴一块取暖睡大觉"),
    ("groom_brush", "掉毛季满屋子飘猫毛，老实坐好让我给你打理打理这身皮大衣"),
    ("iso_door", "门怎么关着呢？不管进不进去，你先给我把门打开！"),
]


def main():
    meta = json.loads((MODELS / "meow_meta.json").read_text())
    packed = np.frombuffer((MODELS / "intent_protos_32x1024.bin").read_bytes(), dtype="<f4")
    dim = meta["embed_dim"]
    n_int = meta["num_intents"]
    protos_deb = packed[: n_int * dim].reshape(n_int, dim)
    proto_mean = packed[n_int * dim : (n_int + 1) * dim]

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B")
    sess_qwen = ort.InferenceSession(str(MODELS / "qwen3_embedding_int4.onnx"), providers=["CPUExecutionProvider"])
    sess_gpt = ort.InferenceSession(str(MODELS / "meowgpt_kv.onnx"), providers=["CPUExecutionProvider"])
    sess_dec = ort.InferenceSession(str(MODELS / "encodec_decoder.onnx"), providers=["CPUExecutionProvider"])
    sess_enc = ort.InferenceSession(str(MODELS / "encodec_encoder.onnx"), providers=["CPUExecutionProvider"])
    sess_sem = ort.InferenceSession(str(MODELS / "cat_semantic_decoder.onnx"), providers=["CPUExecutionProvider"])

    instr = meta["qwen_instruction"]
    alpha = meta["debias_alpha"]
    intent_offset = meta["intent_offset"]

    nlu_ok, int_t1, int_t2, mood_t1, mood_t2 = 0, 0, 0, 0, 0
    cycs, sems, snrs, lats = [], [], [], []
    out_wav_dir = ROOT / "data" / "audit_phone_v21"
    out_wav_dir.mkdir(parents=True, exist_ok=True)
    import soundfile as sf

    for idx, (exp_ik, txt) in enumerate(HARD_TESTS):
        t0 = time.time()
        enc = tok([instr + txt], return_tensors="np")
        v_raw = sess_qwen.run(None, {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)})[0][0]
        v_deb = v_raw - alpha * proto_mean
        v_deb /= (np.linalg.norm(v_deb) + 1e-8)
        sims = protos_deb @ v_deb
        target_id = int(np.argmax(sims))
        target_it = INTENTS[target_id]
        exp_it = INTENT_BY_KEY[exp_ik]
        nlu_ok += int(target_id == exp_it.id)

        is_hiss = target_it.mood_key == "warning"
        min_clean = 10.0 if target_it.mood_key in ("warning", "angry", "yowl", "affection") else 16.0
        min_f, max_f, semi_base, gain_base = INTENT_PROSODY_CONTROL.get(target_it.key, (130, 195, 0.0, 0.92))
        best = None
        for attempt in range(5):
            use_tok = (intent_offset + target_id) if (attempt % 2 == 0 or attempt < 3) else (meta["emo_offset"] + target_it.mood_id)
            codes = run_kv_gen(
                sess_gpt, meta,
                cond_token=use_tok,
                min_f=min_f, max_f=max_f,
                temp=max(0.58, 0.86 - attempt * 0.025),
                cfg_scale=min(4.3, 2.4 + attempt * 0.25),
                seed=5200 + idx * 100 + attempt * 19,
            )
            wav_raw = sess_dec.run(None, {"codes": codes[:, None, :]})[0][0, 0]
            if is_hiss:
                wav = denoise_cat_audio(wav_raw, sr=TARGET_SR, strength=0.25, gate_db=-30.0)
            else:
                wav = denoise_cat_audio(wav_raw, sr=TARGET_SR, strength=0.90, gate_db=-32.0)
            semi_try = semi_base + (0.0 if attempt < 2 else (0.4 if semi_base >= 0 else -0.4))
            if abs(semi_try) >= 0.4:
                wav = augment_waveform(wav, TARGET_SR, semitones=semi_try, gain_db=0.0)
            if gain_base < 0.96:
                wav = np.clip(wav * gain_base, -0.98, 0.98).astype(np.float32)
            snr = estimate_snr_db(wav, TARGET_SR)
            _, lat = sess_enc.run(None, {"wav": wav[None, None, :].astype(np.float32)})
            prof = extract_acoustic_profile(wav, TARGET_SR)
            m_probs, i_probs, sem_emb = sess_sem.run(
                None, {"latent": lat.astype(np.float32), "acoustic": prof["vector"][None, :].astype(np.float32)}
            )
            m_p, i_p, s_v = m_probs[0], i_probs[0], sem_emb[0]
            sem_cos = float(np.clip(np.dot(v_raw, s_v), 0.0, 1.0))
            i_ord = np.argsort(-i_p)
            m_ord = np.argsort(-m_p)
            t1 = int(i_ord[0]) == target_id
            t2 = target_id in i_ord[:2]
            m1 = int(m_ord[0]) == target_it.mood_id
            ih = 1.0 if t1 else (0.76 if t2 else (0.50 if m1 else float(i_p[target_id])))
            cyc = float(np.clip(0.50 * ih + 0.28 * sem_cos + 0.22 * float(m_p[target_it.mood_id]), 0.0, 1.0))
            q = cyc + (0.05 if snr >= min_clean else (-0.18 if snr < 6.0 else -0.04))
            if best is None or q > best[0]:
                best = (q, cyc, sem_cos, snr, i_ord, m_ord, wav)
            if snr >= min_clean and t1 and sem_cos >= 0.58 and cyc >= 0.78:
                break

        dt_ms = (time.time() - t0) * 1000.0
        _, cyc, sem_cos, snr, i_ord, m_ord, best_wav = best
        sf.write(out_wav_dir / f"v21_{exp_ik}.wav", best_wav, TARGET_SR)
        hit_i1 = int(i_ord[0]) == exp_it.id
        hit_i2 = exp_it.id in i_ord[:2]
        hit_m1 = int(m_ord[0]) == exp_it.mood_id
        hit_m2 = exp_it.mood_id in m_ord[:2]
        int_t1 += int(hit_i1); int_t2 += int(hit_i2)
        mood_t1 += int(hit_m1); mood_t2 += int(hit_m2)
        cycs.append(cyc * 100.0); sems.append(sem_cos * 100.0); snrs.append(snr); lats.append(dt_ms)
        tag = "INT1" if hit_i1 else ("INT2" if hit_i2 else ("MOOD" if hit_m1 else "MISS"))
        print(
            f"[{tag}] exp={exp_ik:14s} | qwen_nlu={target_it.key:14s} -> audio_back={INTENTS[int(i_ord[0])].key:14s} "
            f"| dur={len(best_wav)/TARGET_SR:.2f}s | cyc={cyc*100:5.1f}% sem={sem_cos*100:5.1f}% snr={snr:5.1f}dB | {dt_ms:5.0f}ms",
            flush=True,
        )

    print(
        f"\nANDROID v2.0 PURE-ONNX (REAL Qwen3-0.6B INT4) SUMMARY:\n"
        f"  Hard-Case 32-Intent NLU Exact: {nlu_ok}/{len(HARD_TESTS)} ({nlu_ok/len(HARD_TESTS)*100:.0f}%)\n"
        f"  32-Intent Round-Trip Top-1:    {int_t1}/{len(HARD_TESTS)} ({int_t1/len(HARD_TESTS)*100:.0f}%) | Top-2: {int_t2}/{len(HARD_TESTS)} ({int_t2/len(HARD_TESTS)*100:.0f}%)\n"
        f"  8-Mood Round-Trip Top-1:       {mood_t1}/{len(HARD_TESTS)} ({mood_t1/len(HARD_TESTS)*100:.0f}%) | Top-2: {mood_t2}/{len(HARD_TESTS)} ({mood_t2/len(HARD_TESTS)*100:.0f}%)\n"
        f"  Avg Cycle={np.mean(cycs):.1f}% | Avg SemCos={np.mean(sems):.1f}% | Avg SNR={np.mean(snrs):.1f} dB | Avg CPU Latency={np.mean(lats):.0f} ms"
    )


if __name__ == "__main__":
    main()
