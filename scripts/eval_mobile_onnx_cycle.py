"""Evaluate the exact 5-model offline Android ONNX pipeline (Cycle-Consistency + Studio SNR + Latency)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf

ROOT = Path("/Users/apple/.gemini/antigravity/scratch/meow-gpt")
sys.path.insert(0, str(ROOT))

from src.audio_utils import TARGET_SR, denoise_cat_audio, estimate_snr_db, extract_acoustic_profile, normalize_audio
from src.inference import MeowEngine
from src.taxonomy import MOODS
from scripts.eval_cycle_consistency import TEST_CASES

MODELS = ROOT / "android" / "app" / "src" / "main" / "assets" / "models"


def run_kv_gen(sess_gpt, meta, cond_token: int, min_f: int, max_f: int, temp: float, cfg_scale: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_layers = meta["n_layers"]
    n_heads = meta["n_heads"]
    head_dim = meta["head_dim"]
    pad_id = meta["pad_id"]
    eos_id = meta["eos_id"]
    uncond_id = meta["uncond_id"]
    cb_size = meta["codebook_size"]

    use_cfg = cfg_scale > 1.01 and cond_token != uncond_id
    B = 2 if use_cfg else 1
    toks = np.full((B, 4, 1), cond_token, dtype=np.int64)
    if use_cfg:
        toks[1, :, 0] = uncond_id
    pk = np.zeros((n_layers, B, n_heads, 0, head_dim), dtype=np.float32)
    pv = np.zeros((n_layers, B, n_heads, 0, head_dim), dtype=np.float32)

    cb_temp = [1.0, 0.78, 0.56, 0.44]
    cb_topk = [72, 40, 18, 10]
    cb_cfg_decay = [1.0, 0.65, 0.4225, 0.2746]

    gen = []
    eos_step = -1
    for step in range(max_f + 4):
        lg, pk, pv = sess_gpt.run(None, {"tokens": toks, "past_k": pk, "past_v": pv})
        nxt = np.full((4,), pad_id, dtype=np.int64)
        for k in range(4):
            if step < k:
                continue
            if eos_step >= 0:
                nxt[k] = eos_id if step == eos_step + k else pad_id
                continue
            eff_cfg = 1.0 + (cfg_scale - 1.0) * cb_cfg_decay[k]
            sc = np.full((lg.shape[-1],), -1e9, dtype=np.float32)
            if use_cfg:
                sc[:cb_size] = lg[1, k, :cb_size] + eff_cfg * (lg[0, k, :cb_size] - lg[1, k, :cb_size])
            else:
                sc[:cb_size] = lg[0, k, :cb_size]
            if k == 0 and step >= min_f:
                sc[eos_id] = (lg[1, 0, eos_id] + eff_cfg * (lg[0, 0, eos_id] - lg[1, 0, eos_id])) if use_cfg else lg[0, 0, eos_id]
            # Anti-stall run guard
            if k <= 1 and len(gen) >= 4:
                last_v = gen[-1][k]
                if 0 <= last_v < cb_size:
                    run = 1
                    for prev in reversed(gen[:-1]):
                        if prev[k] == last_v:
                            run += 1
                        else:
                            break
                    lim = 4 if k == 0 else 5
                    if run >= lim:
                        sc[last_v] -= 1.8 * (run - lim + 1)
            sc = sc / max(temp * cb_temp[k], 0.08)
            tk = cb_topk[k]
            top_idx = np.argpartition(sc, -tk)[-tk:]
            vals = sc[top_idx]
            vals = vals - vals.max()
            p = np.exp(vals)
            p /= p.sum()
            # Top-p 0.88
            order = np.argsort(-p)
            p_ord = p[order]
            csum = np.cumsum(p_ord)
            keep = max(1, int(np.searchsorted(csum, 0.88)) + 1)
            sel_idx = top_idx[order[:keep]]
            sel_p = p_ord[:keep]
            sel_p /= sel_p.sum()
            chosen = int(rng.choice(sel_idx, p=sel_p))
            nxt[k] = chosen
            if k == 0 and chosen == eos_id:
                eos_step = step
        gen.append(nxt.copy())
        if eos_step >= 0 and step >= eos_step + 3:
            break
        if use_cfg:
            toks = np.stack([nxt, nxt], axis=0)[:, :, None]
        else:
            toks = nxt[None, :, None]

    n_valid = eos_step if eos_step >= 0 else max(1, len(gen) - 3)
    codes = np.zeros((4, n_valid), dtype=np.int64)
    for t in range(n_valid):
        for k in range(4):
            v = gen[t + k][k] if (t + k) < len(gen) else 0
            codes[k, t] = v if 0 <= v < cb_size else 0
    return codes


def main():
    meta = json.loads((MODELS / "meow_meta.json").read_text())
    sess_align = ort.InferenceSession(str(MODELS / "text_aligner.onnx"), providers=["CPUExecutionProvider"])
    sess_gpt = ort.InferenceSession(str(MODELS / "meowgpt_kv.onnx"), providers=["CPUExecutionProvider"])
    sess_dec = ort.InferenceSession(str(MODELS / "encodec_decoder.onnx"), providers=["CPUExecutionProvider"])
    sess_enc = ort.InferenceSession(str(MODELS / "encodec_encoder.onnx"), providers=["CPUExecutionProvider"])
    sess_cls = ort.InferenceSession(str(MODELS / "cat_classifier.onnx"), providers=["CPUExecutionProvider"])

    top1_hits = 0
    top2_hits = 0
    cycs, snrs, lat_ms = [], [], []
    out_dir = ROOT / "data" / "generated_eval_v3"
    out_dir.mkdir(parents=True, exist_ok=True)

    for idx, (exp_key, text) in enumerate(TEST_CASES):
        t0 = time.time()
        bow = MeowEngine._text_to_hashed_bow(text)[None, :]
        target_probs = sess_align.run(None, {"bow": bow})[0][0]
        target_id = int(np.argmax(target_probs))

        best = None
        for attempt in range(5):
            codes = run_kv_gen(
                sess_gpt, meta,
                cond_token=meta["emo_offset"] + target_id,
                min_f=52, max_f=104,
                temp=max(0.58, 0.88 - attempt * 0.04),
                cfg_scale=min(3.9, 2.3 + attempt * 0.35),
                seed=2400 + idx * 100 + attempt * 17,
            )
            wav_raw = sess_dec.run(None, {"codes": codes[:, None, :]})[0][0, 0]
            wav = denoise_cat_audio(wav_raw, sr=TARGET_SR, strength=0.72, gate_db=-38.0)
            snr = estimate_snr_db(wav, TARGET_SR)
            _, lat = sess_enc.run(None, {"wav": wav[None, None, :].astype(np.float32)})
            prof = extract_acoustic_profile(wav, TARGET_SR)
            back_probs = sess_cls.run(None, {"latent": lat.astype(np.float32), "acoustic": prof["vector"][None, :].astype(np.float32)})[0][0]

            cos_sim = float(np.dot(target_probs, back_probs) / (np.linalg.norm(target_probs) * np.linalg.norm(back_probs) + 1e-8))
            order = np.argsort(-back_probs)
            t1 = int(order[0]) == target_id
            t2 = target_id in order[:2]
            cyc = float(np.clip(0.45 * cos_sim + 0.35 * (1.0 if t1 else (0.70 if t2 else back_probs[target_id])) + 0.20 * back_probs[target_id], 0.0, 1.0))
            q = cyc + (0.25 if snr >= 20.0 else (-0.15 if snr >= 14.0 else -0.50))
            if best is None or q > best[0]:
                best = (q, cyc, snr, wav, back_probs, int(order[0]), t1, t2)
            if snr >= 20.0 and t1 and back_probs[target_id] >= 0.45 and cyc >= 0.72:
                break

        dt_ms = (time.time() - t0) * 1000.0
        _, cyc, snr, wav, back_probs, back_top, t1, t2 = best
        exp_id = [m.key for m in MOODS].index(exp_key)
        order = np.argsort(-back_probs)
        hit1 = int(order[0]) == exp_id
        hit2 = exp_id in order[:2]
        top1_hits += int(hit1)
        top2_hits += int(hit2)
        cycs.append(cyc * 100.0)
        snrs.append(snr)
        lat_ms.append(dt_ms)
        if idx in (0, 6):
            sf.write(out_dir / f"mobile_onnx_{exp_key}.wav", normalize_audio(wav), TARGET_SR)
        mark = "TOP1" if hit1 else ("TOP2" if hit2 else "MISS")
        print(
            f"[{mark}] exp={exp_key:10s} -> back={MOODS[back_top].key:10s} "
            f"| cyc={cyc*100:5.1f}% | snr={snr:5.1f}dB | {len(wav)/TARGET_SR:.2f}s | {dt_ms:5.0f}ms",
            flush=True,
        )

    print(
        f"\nMOBILE ONNX SUMMARY: Top-1={top1_hits}/{len(TEST_CASES)} ({top1_hits*10}%) | "
        f"Top-2={top2_hits}/{len(TEST_CASES)} ({top2_hits*10}%) | "
        f"Avg Cycle={np.mean(cycs):.1f}% | Avg SNR={np.mean(snrs):.1f} dB | Avg CPU Latency={np.mean(lat_ms):.0f} ms"
    )


if __name__ == "__main__":
    main()
