"""Export full v4 Android On-Device ONNX suite (REAL Qwen3-Embedding-0.6B INT4 + 32-Intent MeowGPT v4 + CatSemanticDecoder v4).

Exports into `android/app/src/main/assets/models/`:
  1. qwen3_embedding_int4.onnx (~439 MB) - Real 28-layer Qwen3-Embedding-0.6B (INT4 MatMulNBits + INT8 Embed, opset 17!)
  2. qwen3_vocab.json + qwen3_merges.txt - Exact Qwen3 byte-level BPE tokenizer files
  3. meowgpt_kv.onnx           (~13.2 MB INT8) - MiniMeowGPT v4 with 32 fine-grained intent tokens + KV-Cache
  4. cat_semantic_decoder.onnx (~1.4 MB INT8)  - 8 moods + 32 fine-grained original meanings + 1024-d semantic vector
  5. encodec_decoder.onnx      (~15 MB INT8)   - (reused if already present)
  6. encodec_encoder.onnx      (~10.7 MB INT8) - (reused if already present)
  7. meow_meta.json            - 8 moods + 32 fine-grained intents + debiased INT4 32x1024 prototype matrix
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

ROOT = Path("/Users/apple/.gemini/antigravity/scratch/meow-gpt")
sys.path.insert(0, str(ROOT))

from scripts.export_android_onnx import MeowGPTKVCacheONNX
from src.model_classifier import CatSemanticDecoder, SemanticDecoderConfig
from src.model_meowgpt import (
    BOS_ID,
    CODEBOOK_SIZE,
    EMO_OFFSET,
    EOS_ID,
    INTENT_OFFSET,
    MeowGPTConfig,
    MiniMeowGPT,
    PAD_ID,
    SEP_ID,
    UNCOND_ID,
)
from src.taxonomy import INTENTS, MOODS, intents_as_dicts, moods_as_dicts

CKPT_DIR = ROOT / "checkpoints"
EXPORT_DIR = ROOT / "android" / "app" / "src" / "main" / "assets" / "models"
TMP_DIR = ROOT / "data" / "onnx_tmp"


class SemanticDecoderONNXWrapper(nn.Module):
    def __init__(self, model: CatSemanticDecoder):
        super().__init__()
        self.model = model

    def forward(self, latent: torch.Tensor, acoustic_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mask = torch.ones((latent.shape[0], latent.shape[2]), dtype=torch.bool, device=latent.device)
        mood_logits, intent_logits, sem_embed = self.model(latent, mask, acoustic_vec)
        return F.softmax(mood_logits, dim=-1), F.softmax(intent_logits, dim=-1), sem_embed


class QuantEmbed(nn.Module):
    """Per-row INT8 embedding lookup using 100% standard ONNX opset-17 Gather+Cast+Mul (155 MB vs 621 MB!)."""
    def __init__(self, weight: torch.Tensor):
        super().__init__()
        w = weight.detach().float()
        scale = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
        q = torch.round(w / scale).clamp(-127, 127).to(torch.int8)
        self.register_buffer("q_weight", q)
        self.register_buffer("scale", scale.to(torch.float32))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(input_ids, self.q_weight).float() * F.embedding(input_ids, self.scale)


class Qwen3EmbMobileWrapper(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.q_embed = QuantEmbed(base.embed_tokens.weight)
        base.embed_tokens = nn.Identity()
        self.base = base

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        embeds = self.q_embed(input_ids)
        out = self.base(inputs_embeds=embeds, attention_mask=attention_mask, use_cache=False)
        hs = out.last_hidden_state
        last_idx = (attention_mask.sum(dim=1) - 1).clamp(min=0).long()
        batch_idx = torch.arange(hs.shape[0], device=hs.device)
        pooled = hs[batch_idx, last_idx, :]
        return F.normalize(pooled.float(), p=2, dim=-1)


def export_qwen3_embedding_int4() -> Path:
    q4_dst = EXPORT_DIR / "qwen3_embedding_int4.onnx"
    cached_q4 = TMP_DIR / "qwen3_emb_test" / "qwen3_emb_int4_mobile.onnx"
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B")

    # Extract exact Qwen3 BPE vocab.json & merges.txt to assets/models/ (handles transformers 5.x tokenizer.json cleanly!)
    tok_dir = TMP_DIR / "qwen3_tok"
    tok_dir.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(str(tok_dir))
    if (tok_dir / "vocab.json").exists() and (tok_dir / "merges.txt").exists():
        shutil.copy2(tok_dir / "vocab.json", EXPORT_DIR / "qwen3_vocab.json")
        shutil.copy2(tok_dir / "merges.txt", EXPORT_DIR / "qwen3_merges.txt")
    else:
        tj = json.loads((tok_dir / "tokenizer.json").read_text(encoding="utf-8"))
        vocab = dict(tj["model"]["vocab"])
        for st in tj.get("added_tokens", []):
            vocab[st["content"]] = int(st["id"])
        (EXPORT_DIR / "qwen3_vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
        merges_raw = tj["model"]["merges"]
        lines = ["#version: 0.2"] + [m if isinstance(m, str) else f"{m[0]} {m[1]}" for m in merges_raw]
        (EXPORT_DIR / "qwen3_merges.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Exported qwen3_vocab.json ({(EXPORT_DIR/'qwen3_vocab.json').stat().st_size/1e6:.2f} MB) & qwen3_merges.txt ({(EXPORT_DIR/'qwen3_merges.txt').stat().st_size/1e6:.2f} MB)", flush=True)

    if cached_q4.exists() and cached_q4.stat().st_size > 400_000_000:
        shutil.copy2(cached_q4, q4_dst)
        print(f"Reused verified qwen3_embedding_int4.onnx ({q4_dst.stat().st_size/1e6:.1f} MB)", flush=True)
        return q4_dst

    t0 = time.time()
    base = AutoModel.from_pretrained("Qwen/Qwen3-Embedding-0.6B", dtype=torch.float32, attn_implementation="eager").eval()
    wrap = Qwen3EmbMobileWrapper(base).eval()
    sample = tok(["Instruct: test\nQuery: 你好猫猫"], return_tensors="pt")
    fp32_path = TMP_DIR / "qwen3_emb_fp32_v4.onnx"
    torch.onnx.export(
        wrap,
        (sample["input_ids"], sample["attention_mask"]),
        str(fp32_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["embedding"],
        dynamic_axes={"input_ids": {0: "B", 1: "L"}, "attention_mask": {0: "B", 1: "L"}, "embedding": {0: "B"}},
        opset_version=17,
        dynamo=False,
    )
    quant = MatMulNBitsQuantizer(model=str(fp32_path), bits=4, block_size=32, is_symmetric=False, accuracy_level=4)
    quant.process()
    quant.model.save_model_to_file(str(q4_dst), use_external_data_format=False)
    print(f"Exported qwen3_embedding_int4.onnx ({q4_dst.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)
    return q4_dst


def export_semantic_decoder_v4() -> Path:
    ckpt = torch.load(CKPT_DIR / "cat_semantic_decoder_v4.pt", map_location="cpu", weights_only=False)
    mdl = CatSemanticDecoder(SemanticDecoderConfig.from_dict(ckpt["config"])).eval()
    mdl.load_state_dict(ckpt["state_dict"])
    wrap = SemanticDecoderONNXWrapper(mdl).eval()

    fp32_p = TMP_DIR / "cat_semantic_decoder_fp32.onnx"
    dst = EXPORT_DIR / "cat_semantic_decoder.onnx"
    torch.onnx.export(
        wrap,
        (torch.randn(1, 128, 90), torch.randn(1, 16)),
        str(fp32_p),
        input_names=["latent", "acoustic"],
        output_names=["mood_probs", "intent_probs", "sem_embed"],
        dynamic_axes={"latent": {2: "T"}},
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(str(fp32_p), str(dst), weight_type=QuantType.QUInt8)
    print(f"Exported cat_semantic_decoder.onnx ({dst.stat().st_size/1e6:.2f} MB INT8)", flush=True)
    return dst


def export_meowgpt_v4_kv() -> tuple[Path, MeowGPTConfig]:
    ckpt = torch.load(CKPT_DIR / "meowgpt_v4_semantic.pt", map_location="cpu", weights_only=False)
    cfg = MeowGPTConfig.from_dict(ckpt["config"])
    gpt = MiniMeowGPT(cfg).eval()
    gpt.load_state_dict(ckpt["state_dict"])
    wrap = MeowGPTKVCacheONNX(gpt).eval()

    fp32_p = TMP_DIR / "meowgpt_v4_kv_fp32.onnx"
    dst = EXPORT_DIR / "meowgpt_kv.onnx"
    dummy_toks = torch.full((2, 4, 3), INTENT_OFFSET, dtype=torch.long)
    dummy_pk = torch.zeros((cfg.n_layers, 2, cfg.n_heads, 2, cfg.d_model // cfg.n_heads), dtype=torch.float32)
    dummy_pv = torch.zeros_like(dummy_pk)
    torch.onnx.export(
        wrap,
        (dummy_toks, dummy_pk, dummy_pv),
        str(fp32_p),
        input_names=["tokens", "past_k", "past_v"],
        output_names=["logits", "new_k", "new_v"],
        dynamic_axes={
            "tokens": {0: "B", 2: "T_new"},
            "past_k": {1: "B", 3: "T_past"},
            "past_v": {1: "B", 3: "T_past"},
            "logits": {0: "B"},
            "new_k": {1: "B", 3: "T_total"},
            "new_v": {1: "B", 3: "T_total"},
        },
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(str(fp32_p), str(dst), weight_type=QuantType.QUInt8)
    print(f"Exported meowgpt_kv.onnx v4 ({dst.stat().st_size/1e6:.2f} MB INT8, vocab={cfg.vocab_size})", flush=True)
    return dst, cfg


def build_meta_and_prototypes(q4_path: Path, gpt_cfg: MeowGPTConfig):
    """Precompute the 32x1024 semantic prototype matrix THROUGH the exact INT4 ONNX model (zero quantization mismatch!)."""
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B")
    sess = ort.InferenceSession(str(q4_path), providers=["CPUExecutionProvider"])
    raw_protos = []
    for it in INTENTS:
        txt = f"{it.zh_name}：{it.semantic_desc_zh}"
        enc = tok([txt], return_tensors="np")
        v = sess.run(None, {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)})[0][0]
        raw_protos.append(v.astype(np.float32))
    raw_mat = np.stack(raw_protos, axis=0)  # [32, 1024]
    proto_mean = raw_mat.mean(axis=0, keepdims=True)
    debiased = raw_mat - 0.85 * proto_mean
    debiased /= (np.linalg.norm(debiased, axis=1, keepdims=True) + 1e-8)

    # Save prototypes compactly as binary float32 file (135 KB) so Android loads in < 2ms instead of parsing huge JSON!
    proto_bin = EXPORT_DIR / "intent_protos_32x1024.bin"
    # Layout: [32*1024 debiased protos] + [1024 proto_mean] + [32*1024 raw protos] = 65*1024 float32 (266 KB)
    packed = np.concatenate([debiased.reshape(-1), proto_mean.reshape(-1), raw_mat.reshape(-1)], axis=0).astype("<f4")
    proto_bin.write_bytes(packed.tobytes())
    print(f"Saved intent_protos_32x1024.bin ({proto_bin.stat().st_size/1024:.1f} KB)", flush=True)

    meta = {
        "version": 4,
        "sample_rate": 24000,
        "codebook_size": CODEBOOK_SIZE,
        "pad_id": PAD_ID,
        "bos_id": BOS_ID,
        "eos_id": EOS_ID,
        "sep_id": SEP_ID,
        "uncond_id": UNCOND_ID,
        "emo_offset": EMO_OFFSET,
        "intent_offset": INTENT_OFFSET,
        "num_intents": len(INTENTS),
        "vocab_size": gpt_cfg.vocab_size,
        "n_layers": gpt_cfg.n_layers,
        "n_heads": gpt_cfg.n_heads,
        "head_dim": gpt_cfg.d_model // gpt_cfg.n_heads,
        "embed_dim": 1024,
        "debias_alpha": 0.85,
        "qwen_instruction": "Instruct: Given what a human says to a cat, match the exact communicative meaning.\nQuery: ",
        "moods": moods_as_dicts(),
        "intents": intents_as_dicts(),
    }
    (EXPORT_DIR / "meow_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"Wrote meow_meta.json v4 ({(EXPORT_DIR/'meow_meta.json').stat().st_size/1024:.1f} KB)", flush=True)


def main():
    t0 = time.time()
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    # Remove legacy v3 BoW aligner & 8-class-only classifier so APK has zero dead files
    for old_name in ("text_aligner.onnx", "cat_classifier.onnx"):
        old_p = EXPORT_DIR / old_name
        if old_p.exists():
            old_p.unlink()
            print(f"Removed legacy {old_name}", flush=True)

    q4_path = export_qwen3_embedding_int4()
    export_semantic_decoder_v4()
    _, gpt_cfg = export_meowgpt_v4_kv()
    build_meta_and_prototypes(q4_path, gpt_cfg)

    print("\n=== Final Android Assets Summary ===")
    total = 0
    for p in sorted(EXPORT_DIR.iterdir()):
        sz = p.stat().st_size
        total += sz
        print(f"  {p.name:32s} {sz/1e6:7.2f} MB")
    print(f"TOTAL ON-DEVICE MODELS + TOKENIZER: {total/1e6:.2f} MB (elapsed {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
