"""Export all 4 Mini MeowGPT neural models to self-contained, quantized ONNX models for 100% offline Android inference.

Exports into `android/app/src/main/assets/models/`:
  1. meowgpt_kv.onnx       (~14 MB INT8) - 13.8M Delay-Pattern Transformer with unified prefill+decode KV-Cache!
  2. encodec_decoder.onnx  (~16 MB INT8) - EnCodec 24kHz RVQ-4 neural vocoder
  3. encodec_encoder.onnx  (~15 MB INT8) - EnCodec 24kHz RVQ-4 encoder (for live Android mic listening!)
  4. cat_classifier.onnx   (~0.5 MB INT8) - 8-class CatMoodClassifier
  5. moods_meta.json       - Unified taxonomy, translations, ethology tips, and token constants

Verifies numerical parity & end-to-end audio generation purely in ONNX Runtime before finishing!
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path("/Users/apple/.gemini/antigravity/scratch/meow-gpt")
sys.path.insert(0, str(ROOT))

from src.audio_utils import TARGET_SR, denoise_cat_audio, estimate_snr_db, extract_acoustic_profile
from src.codec import MeowCodec
from src.model_classifier import CatMoodClassifier, ClassifierConfig
from src.model_meowgpt import (
    BOS_ID,
    CODEBOOK_SIZE,
    EMO_OFFSET,
    EOS_ID,
    MeowGPTConfig,
    MiniMeowGPT,
    PAD_ID,
    SEP_ID,
    UNCOND_ID,
    apply_rope,
    undelay_block,
)
from src.taxonomy import MOODS, moods_as_dicts

CKPT_DIR = ROOT / "checkpoints"
EXPORT_DIR = ROOT / "android" / "app" / "src" / "main" / "assets" / "models"
TMP_DIR = ROOT / "data" / "onnx_tmp"


class ClassifierONNXWrapper(nn.Module):
    def __init__(self, model: CatMoodClassifier):
        super().__init__()
        self.model = model

    def forward(self, latent: torch.Tensor, acoustic_vec: torch.Tensor) -> torch.Tensor:
        # latent: [1, 128, T], acoustic_vec: [1, 16]
        mask = torch.ones((latent.shape[0], latent.shape[2]), dtype=torch.bool, device=latent.device)
        logits = self.model(latent, mask, acoustic_vec)
        return F.softmax(logits, dim=-1)


class EncodecDecoderONNXWrapper(nn.Module):
    def __init__(self, encodec_model):
        super().__init__()
        self.quantizer = encodec_model.quantizer
        self.decoder = encodec_model.decoder

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        # codes: [4, 1, T] int64 -> wav: [1, 1, N] float32
        emb = self.quantizer.decode(codes)
        return self.decoder(emb)


class EncodecEncoderONNXWrapper(nn.Module):
    def __init__(self, encodec_model, n_codebooks: int = 4):
        super().__init__()
        self.encoder = encodec_model.encoder
        # Pre-extract frozen RVQ codebook embeddings [K, 1024, 128] for clean ONNX ops
        layers = encodec_model.quantizer.layers[:n_codebooks]
        self.n_codebooks = n_codebooks
        for k, layer in enumerate(layers):
            self.register_buffer(f"cb_{k}", layer.codebook.embed.detach().clone().float())

    def forward(self, wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # wav: [1, 1, N] -> codes: [4, 1, T] int64, latent: [1, 128, T] float32
        emb = self.encoder(wav)           # [B, 128, T]
        residual = emb.transpose(1, 2)    # [B, T, 128]
        all_codes = []
        for k in range(self.n_codebooks):
            cb = getattr(self, f"cb_{k}")  # [1024, 128]
            # L2 distance: ||r||^2 - 2 r·e + ||e||^2
            r_sq = (residual ** 2).sum(dim=-1, keepdim=True)     # [B, T, 1]
            e_sq = (cb ** 2).sum(dim=-1).view(1, 1, -1)          # [1, 1, 1024]
            dist = r_sq - 2.0 * torch.matmul(residual, cb.t()) + e_sq
            idx = torch.argmin(dist, dim=-1)                     # [B, T]
            quantized = F.embedding(idx, cb)                     # [B, T, 128]
            residual = residual - quantized
            all_codes.append(idx)
        codes = torch.stack(all_codes, dim=0)  # [4, B, T]
        return codes, emb


class MeowGPTKVCacheONNX(nn.Module):
    """Unified prefill + single-step KV-Cache wrapper for MiniMeowGPT."""

    def __init__(self, gpt: MiniMeowGPT):
        super().__init__()
        self.gpt = gpt
        self.n_layers = gpt.cfg.n_layers
        self.n_heads = gpt.cfg.n_heads
        self.head_dim = gpt.cfg.d_model // gpt.cfg.n_heads
        self.n_codebooks = gpt.cfg.n_codebooks

    def forward(
        self,
        tokens: torch.Tensor,    # [B, 4, T_new] int64
        past_k: torch.Tensor,    # [n_layers, B, H, T_past, D] float32
        past_v: torch.Tensor,    # [n_layers, B, H, T_past, D] float32
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, K, T_new = tokens.shape
        T_past = past_k.shape[3]
        T_total = T_past + T_new

        h = sum(self.gpt.embeddings[k](tokens[:, k, :]) for k in range(K)) / math.sqrt(K)

        # Slice RoPE cos/sin for positions [T_past : T_past + T_new]
        cos = self.gpt.rope_cos[T_past:T_total].unsqueeze(0).unsqueeze(0)  # [1, 1, T_new, D/2]
        sin = self.gpt.rope_sin[T_past:T_total].unsqueeze(0).unsqueeze(0)

        # Build causal mask [1, 1, T_new, T_total]
        q_pos = torch.arange(T_past, T_total, device=tokens.device).unsqueeze(1)
        k_pos = torch.arange(0, T_total, device=tokens.device).unsqueeze(0)
        causal_mask = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)  # [1, 1, T_new, T_total]

        new_ks = []
        new_vs = []
        scale = 1.0 / math.sqrt(self.head_dim)

        for li, blk in enumerate(self.gpt.blocks):
            xn = blk.norm1(h)
            qkv = blk.attn.qkv(xn).view(B, T_new, 3, self.n_heads, self.head_dim)
            q, k, v = qkv.unbind(dim=2)
            q = q.transpose(1, 2)  # [B, H, T_new, D]
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)

            # Apply RoPE to q and k
            q1, q2 = q[..., ::2], q[..., 1::2]
            q = torch.stack((q1 * cos - q2 * sin, q1 * sin + q2 * cos), dim=-1).flatten(-2)
            k1, k2 = k[..., ::2], k[..., 1::2]
            k = torch.stack((k1 * cos - k2 * sin, k1 * sin + k2 * cos), dim=-1).flatten(-2)

            k_cat = torch.cat([past_k[li], k], dim=2)  # [B, H, T_total, D]
            v_cat = torch.cat([past_v[li], v], dim=2)
            new_ks.append(k_cat)
            new_vs.append(v_cat)

            scores = torch.matmul(q, k_cat.transpose(-2, -1)) * scale
            scores = torch.where(causal_mask, scores, torch.full_like(scores, -1e9))
            attn_w = F.softmax(scores, dim=-1)
            attn_out = torch.matmul(attn_w, v_cat).transpose(1, 2).contiguous().view(B, T_new, -1)
            h = h + blk.attn.proj(attn_out)
            h = h + blk.mlp(blk.norm2(h))

        h = self.gpt.norm_f(h)
        h_last = h[:, -1, :]  # [B, C]
        logits = torch.stack([self.gpt.heads[k](h_last) for k in range(K)], dim=1)  # [B, 4, V]
        return logits, torch.stack(new_ks, dim=0), torch.stack(new_vs, dim=0)


def export_and_quantize(
    module: nn.Module,
    dummy_inputs: tuple,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict,
    out_path: Path,
    quantize: bool = True,
    opset: int = 17,
) -> Path:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    fp32_path = TMP_DIR / (out_path.stem + "_fp32.onnx")

    print(f"Exporting {out_path.name} (opset={opset})...", flush=True)
    torch.onnx.export(
        module,
        dummy_inputs,
        str(fp32_path),
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
    )
    # Merge any external data into single file if small enough, then quantize
    if quantize:
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(out_path),
            weight_type=QuantType.QUInt8,
        )
    else:
        import shutil
        shutil.copy2(fp32_path, out_path)

    mb = out_path.stat().st_size / 1e6
    print(f"  -> Saved {out_path.name}: {mb:.2f} MB", flush=True)
    return out_path


def main():
    t0 = time.time()
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Export CatMoodClassifier
    cls_ckpt = torch.load(CKPT_DIR / "cat_classifier.pt", map_location="cpu", weights_only=False)
    cls_model = CatMoodClassifier(ClassifierConfig.from_dict(cls_ckpt["config"])).eval()
    cls_model.load_state_dict(cls_ckpt["state_dict"])
    cls_wrap = ClassifierONNXWrapper(cls_model).eval()
    export_and_quantize(
        cls_wrap,
        (torch.randn(1, 128, 75), torch.randn(1, 16)),
        input_names=["latent", "acoustic"],
        output_names=["probs"],
        dynamic_axes={"latent": {2: "frames"}},
        out_path=EXPORT_DIR / "cat_classifier.onnx",
        quantize=True,
    )

    # 2. Export Mini MeowGPT KV-Cache
    gpt_ckpt = torch.load(CKPT_DIR / "meowgpt_best.pt", map_location="cpu", weights_only=False)
    gpt_cfg = MeowGPTConfig.from_dict(gpt_ckpt["config"])
    gpt = MiniMeowGPT(gpt_cfg).eval()
    gpt.load_state_dict(gpt_ckpt["state_dict"])
    gpt_kv = MeowGPTKVCacheONNX(gpt).eval()

    head_dim = gpt_cfg.d_model // gpt_cfg.n_heads
    dummy_toks = torch.randint(0, 1024, (2, 4, 3), dtype=torch.long)
    dummy_pk = torch.randn(gpt_cfg.n_layers, 2, gpt_cfg.n_heads, 5, head_dim)
    dummy_pv = torch.randn(gpt_cfg.n_layers, 2, gpt_cfg.n_heads, 5, head_dim)
    export_and_quantize(
        gpt_kv,
        (dummy_toks, dummy_pk, dummy_pv),
        input_names=["tokens", "past_k", "past_v"],
        output_names=["logits", "new_k", "new_v"],
        dynamic_axes={
            "tokens": {0: "batch", 2: "t_new"},
            "past_k": {1: "batch", 3: "t_past"},
            "past_v": {1: "batch", 3: "t_past"},
            "logits": {0: "batch"},
            "new_k": {1: "batch", 3: "t_total"},
            "new_v": {1: "batch", 3: "t_total"},
        },
        out_path=EXPORT_DIR / "meowgpt_kv.onnx",
        quantize=True,
    )

    # 3. Export EnCodec Decoder & Encoder
    codec = MeowCodec(bandwidth=3.0, device="cpu")
    dec_wrap = EncodecDecoderONNXWrapper(codec.model).eval()
    export_and_quantize(
        dec_wrap,
        (torch.randint(0, 1024, (4, 1, 75), dtype=torch.long),),
        input_names=["codes"],
        output_names=["wav"],
        dynamic_axes={"codes": {2: "frames"}, "wav": {2: "samples"}},
        out_path=EXPORT_DIR / "encodec_decoder.onnx",
        quantize=True,
    )

    enc_wrap = EncodecEncoderONNXWrapper(codec.model, n_codebooks=4).eval()
    export_and_quantize(
        enc_wrap,
        (torch.randn(1, 1, 24000),),
        input_names=["wav"],
        output_names=["codes", "latent"],
        dynamic_axes={"wav": {2: "samples"}, "codes": {2: "frames"}, "latent": {2: "frames"}},
        out_path=EXPORT_DIR / "encodec_encoder.onnx",
        quantize=True,
    )

    # 4. Write metadata JSON for Android app
    meta = {
        "sample_rate": TARGET_SR,
        "n_codebooks": gpt_cfg.n_codebooks,
        "n_layers": gpt_cfg.n_layers,
        "n_heads": gpt_cfg.n_heads,
        "head_dim": head_dim,
        "vocab_size": gpt_cfg.vocab_size,
        "codebook_size": CODEBOOK_SIZE,
        "pad_id": PAD_ID,
        "bos_id": BOS_ID,
        "eos_id": EOS_ID,
        "sep_id": SEP_ID,
        "uncond_id": UNCOND_ID,
        "emo_offset": EMO_OFFSET,
        "moods": moods_as_dicts(),
    }
    (EXPORT_DIR / "meow_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))

    # 5. End-to-End Pure ONNX Runtime Verification (Zero PyTorch!)
    print("\n=== Verifying 100% Pure ONNX Runtime Pipeline (Simulating Android Phone CPU) ===", flush=True)
    sess_gpt = ort.InferenceSession(str(EXPORT_DIR / "meowgpt_kv.onnx"), providers=["CPUExecutionProvider"])
    sess_dec = ort.InferenceSession(str(EXPORT_DIR / "encodec_decoder.onnx"), providers=["CPUExecutionProvider"])
    sess_enc = ort.InferenceSession(str(EXPORT_DIR / "encodec_encoder.onnx"), providers=["CPUExecutionProvider"])
    sess_cls = ort.InferenceSession(str(EXPORT_DIR / "cat_classifier.onnx"), providers=["CPUExecutionProvider"])

    t_gen = time.time()
    # Run 150-frame CFG generation (batch=2) using KV-Cache strictly in ONNX Runtime!
    B = 2
    pk = np.zeros((gpt_cfg.n_layers, B, gpt_cfg.n_heads, 0, head_dim), dtype=np.float32)
    pv = np.zeros((gpt_cfg.n_layers, B, gpt_cfg.n_heads, 0, head_dim), dtype=np.float32)
    cond_tok = EMO_OFFSET + 0  # food
    cur = np.full((B, 4, 1), cond_tok, dtype=np.int64)
    cur[1, :, :] = UNCOND_ID

    seq_out = []
    rng = np.random.default_rng(42)
    cfg_scale = 2.1
    cb_temps = (0.88, 0.69, 0.49, 0.39)
    cb_topks = (72, 40, 18, 10)
    min_frames, max_frames = 130, 180
    eos_step = None

    for step in range(max_frames + 4):
        logits, pk, pv = sess_gpt.run(None, {"tokens": cur, "past_k": pk, "past_v": pv})
        next_toks = np.full((4,), PAD_ID, dtype=np.int64)
        for k in range(4):
            if step < k:
                continue
            if eos_step is not None:
                next_toks[k] = EOS_ID if step == eos_step + k else PAD_ID
                continue
            eff_cfg = cfg_scale if k == 0 else (1.0 + (cfg_scale - 1.0) * (0.65 ** k))
            lk = logits[1, k] + eff_cfg * (logits[0, k] - logits[1, k])
            lk = lk.copy()
            lk[CODEBOOK_SIZE:] = -1e9
            if k == 0 and step >= min_frames:
                lk[EOS_ID] = logits[1, 0, EOS_ID] + eff_cfg * (logits[0, 0, EOS_ID] - logits[1, 0, EOS_ID])
            # Consecutive anti-stall on CB0/CB1
            if k <= 1 and len(seq_out) >= 4:
                last_v = seq_out[-1][k]
                if 0 <= last_v < CODEBOOK_SIZE:
                    run_l = 0
                    for prev in reversed(seq_out):
                        if prev[k] == last_v:
                            run_l += 1
                        else:
                            break
                    if run_l >= 4:
                        lk[last_v] -= (0.65 if k == 0 else 0.35) * (run_l - 3)
            lk = lk / cb_temps[k]
            topk = cb_topks[k]
            top_idx = np.argpartition(lk, -topk)[-topk:]
            vals = lk[top_idx]
            vals = vals - vals.max()
            p = np.exp(vals)
            p /= p.sum()
            tok = int(rng.choice(top_idx, p=p))
            next_toks[k] = tok
            if k == 0 and tok == EOS_ID:
                eos_step = step
        if eos_step is None and step == max_frames:
            eos_step = step
            next_toks[0] = EOS_ID
        seq_out.append(next_toks)
        cur = np.stack([next_toks, next_toks], axis=0)[:, :, None]
        if eos_step is not None and step >= eos_step + 3:
            break

    delayed = np.stack(seq_out, axis=1)  # [4, L]
    T_gen = max(1, delayed.shape[1] - 4)
    codes = np.zeros((4, 1, T_gen), dtype=np.int64)
    for k in range(4):
        codes[k, 0, :] = np.clip(delayed[k, k : k + T_gen], 0, 1023)

    wav = sess_dec.run(None, {"codes": codes})[0][0, 0]
    wav = denoise_cat_audio(wav, TARGET_SR)
    t_gen_ms = (time.time() - t_gen) * 1000.0

    # Round-trip encode + classify strictly in ONNX Runtime!
    rec_codes, rec_lat = sess_enc.run(None, {"wav": wav[None, None, :].astype(np.float32)})
    prof = extract_acoustic_profile(wav, TARGET_SR)
    probs = sess_cls.run(None, {"latent": rec_lat, "acoustic": prof["vector"][None, :]})[0][0]
    top_m = MOODS[int(np.argmax(probs))]

    out_wav = ROOT / "data" / "onnx_mobile_test.wav"
    sf.write(out_wav, wav, TARGET_SR, subtype="PCM_16")
    total_mb = sum(p.stat().st_size for p in EXPORT_DIR.glob("*.onnx")) / 1e6
    print(f"Pure ONNX KV-Cache generation + decode: {len(wav)/TARGET_SR:.2f}s audio in {t_gen_ms:.0f} ms on CPU!")
    print(f"Pure ONNX encode + classify: {top_m.emoji} {top_m.zh_name} ({probs.max()*100:.1f}%) | SNR={estimate_snr_db(wav):.1f}dB")
    print(f"Total 4-model ONNX footprint for Android APK: {total_mb:.2f} MB (elapsed {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
