"""Train Cross-Modal Text2MeowGPT: Qwen3-0.6B Hidden States -> Perceiver Bridge -> Mini MeowGPT.

Stage 1: Encode our rich bilingual (Chinese + English) + Meow-10K text bank ONCE via Qwen3-0.6B (takes ~10s).
Stage 2: Warm-start from our converged 13.8M Mini MeowGPT v2 and jointly fine-tune QwenTextBridge + MiniMeowGPT
         with Classifier-Free Guidance dropout so arbitrary human text directly drives feline vocalization tokens.
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/Users/apple/.gemini/antigravity/scratch/meow-gpt")
sys.path.insert(0, str(ROOT))

from src.audio_utils import TARGET_SR
from src.codec import MeowCodec
from src.model_meowgpt import BOS_ID, EOS_ID, PAD_ID, build_delayed_block
from src.model_text2meow import Text2MeowConfig, Text2MeowGPT
from src.multimodal_texts import (
    MEOW10K_INTENT_ZH,
    MOOD_TEXT_BANK,
    describe_acoustics_zh,
    load_meow10k_captions,
)
from src.taxonomy import MOODS

PROC_DIR = ROOT / "data" / "processed"
CKPT_DIR = ROOT / "checkpoints"
EVAL_DIR = ROOT / "data" / "generated_eval_qwen"
LLM_ID = "Qwen/Qwen3-0.6B"


@torch.no_grad()
def encode_texts_with_qwen3(
    texts: list[str],
    tokenizer,
    qwen_model,
    device: torch.device,
    batch_size: int = 32,
    max_len: int = 64,
) -> list[torch.Tensor]:
    """Extract contextual last-layer hidden states [L_valid, 1024] (fp16) from Qwen3-0.6B."""
    qwen_model.eval()
    results: list[torch.Tensor] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_len,
        ).to(device)
        out = qwen_model.model(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            use_cache=False,
        )
        hs = out.last_hidden_state.half().cpu()  # [B, L, 1024]
        lens = enc["attention_mask"].sum(dim=1).cpu().tolist()
        for j, L in enumerate(lens):
            # Left-or-right padding safe slice using attention_mask
            valid = enc["attention_mask"][j].cpu().bool()
            results.append(hs[j][valid].contiguous())
    return results


class Text2MeowDataset(Dataset):
    def __init__(
        self,
        records: list[dict],
        mood_ids: list[int],
        text_id_pools: list[list[int]],
        hidden_bank: list[torch.Tensor],
        epoch_size: int = 2880,
        max_frames: int = 220,
        train: bool = True,
    ):
        self.records = records
        self.mood_ids = mood_ids
        self.text_id_pools = text_id_pools
        self.hidden_bank = hidden_bank
        self.epoch_size = epoch_size
        self.max_frames = max_frames
        self.train = train

        counts = Counter(mood_ids)
        self.indices = list(range(len(records)))
        weights = np.array([1.0 / (counts[m] ** 0.52) for m in mood_ids], dtype=np.float64)
        self.probs = weights / weights.sum()

    def __len__(self) -> int:
        return self.epoch_size if self.train else len(self.records)

    def __getitem__(self, idx: int):
        pick = int(np.random.choice(self.indices, p=self.probs)) if self.train else idx
        r = self.records[pick]
        codes = r["codes"].long()
        if codes.shape[1] > self.max_frames:
            start = random.randint(0, codes.shape[1] - self.max_frames) if self.train else 0
            codes = codes[:, start : start + self.max_frames]

        tid = random.choice(self.text_id_pools[pick]) if self.train else self.text_id_pools[pick][0]
        h_text = self.hidden_bank[tid].float()  # [L_t, 1024]
        seq = build_delayed_block(codes, cond_token=BOS_ID, end_token=EOS_ID)  # [4, 1 + T + 4]
        return h_text, seq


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
        lt = ht.shape[0]
        la = sq.shape[1]
        h_pad[i, :lt] = ht
        t_mask[i, :lt] = True
        seqs[i, :, :la] = sq
    return h_pad, t_mask, seqs


def main():
    t0 = time.time()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Training Cross-Modal Text2MeowGPT (Qwen3-0.6B -> Mini MeowGPT) on {device}...")

    corpus = torch.load(PROC_DIR / "meow_corpus.pt", weights_only=False)
    all_records = corpus["records"]
    pseudo_path = PROC_DIR / "pseudo_labels.json"
    pseudo_map = json.loads(pseudo_path.read_text()) if pseudo_path.exists() else {}
    m10k_caps = load_meow10k_captions(ROOT / "data" / "raw")

    # Build deduplicated text bank and map each audio clip to multiple rich bilingual texts
    text_to_id: dict[str, int] = {}
    all_texts: list[str] = []

    def add_text(s: str) -> int:
        s = s.strip()
        if s not in text_to_id:
            text_to_id[s] = len(all_texts)
            all_texts.append(s)
        return text_to_id[s]

    mood_text_ids: dict[int, list[int]] = {}
    for m in MOODS:
        mood_text_ids[m.id] = [add_text(t) for t in MOOD_TEXT_BANK[m.key]]

    uncond_texts = [
        "发出一声自然的猫叫",
        "猫咪随口喵了一声",
        "A domestic cat meowing naturally.",
    ]
    uncond_ids = [add_text(t) for t in uncond_texts]

    train_records, train_moods, train_pools = [], [], []
    val_records, val_moods, val_pools = [], [], []

    for r in all_records:
        # Resolve effective mood id
        mid = int(r["mood_id"])
        if mid < 0:
            pinfo = pseudo_map.get(r["base_uid"])
            if pinfo and pinfo["confidence"] >= 0.50:
                mid = int(pinfo["mood_id"])

        pool = list(mood_text_ids[mid]) if mid >= 0 else list(uncond_ids)

        # Attach genuine Meow-10K paired natural-language behavioral descriptions if available!
        uid = r["base_uid"]
        if uid.startswith("m10k_aud_") or uid.startswith("m10k_yt_"):
            stem = uid.split("_", 2)[2].rsplit("_", 1)[0]
            fn = stem + ".wav"
            if fn in m10k_caps:
                intent, desc_en = m10k_caps[fn]
                if desc_en and len(desc_en) > 15:
                    # Include real Meow-10K English description multiple times to upweight authentic captions
                    tid_en = add_text(desc_en[:160])
                    pool.extend([tid_en, tid_en, tid_en])
                if intent in MEOW10K_INTENT_ZH:
                    tid_zh = add_text(MEOW10K_INTENT_ZH[intent])
                    pool.extend([tid_zh, tid_zh])

        # Also add an acoustic-prosody grounded Chinese caption for rich pitch/duration control
        if mid >= 0:
            pros = describe_acoustics_zh(r["acoustic"])
            m_obj = MOODS[mid]
            tid_pros = add_text(f"用{pros}的语气发出{m_obj.zh_name}的猫叫：{m_obj.tagline}")
            pool.append(tid_pros)

        if r["split"] == "val":
            if not r["is_aug"]:
                val_records.append(r)
                val_moods.append(mid)
                val_pools.append(pool)
        else:
            train_records.append(r)
            train_moods.append(mid)
            train_pools.append(pool)

    print(f"Built bilingual text bank: {len(all_texts)} unique texts | train={len(train_records)}, val={len(val_records)}")

    # 1. Pre-encode all texts once using Qwen3-0.6B
    print(f"Loading {LLM_ID} to encode bilingual text bank...")
    tokenizer = AutoTokenizer.from_pretrained(LLM_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    qwen = AutoModelForCausalLM.from_pretrained(LLM_ID, dtype=torch.float16).to(device)
    t_enc = time.time()
    hidden_bank = encode_texts_with_qwen3(all_texts, tokenizer, qwen, device, batch_size=32, max_len=64)
    text_dim = int(qwen.config.hidden_size)
    print(f"Encoded {len(hidden_bank)} texts -> dim={text_dim} in {time.time()-t_enc:.1f}s")

    # Free Qwen from MPS VRAM during Text2MeowGPT training (reload briefly at end for audition!)
    del qwen
    if device.type == "mps":
        torch.mps.empty_cache()

    # 2. Initialize Text2MeowGPT warm-started from our converged Mini MeowGPT v2
    base_ckpt = torch.load(CKPT_DIR / "meowgpt_best.pt", map_location="cpu", weights_only=False)
    t2m_cfg = Text2MeowConfig(
        text_dim=text_dim,
        num_prefix_tokens=8,
        bridge_heads=6,
        bridge_layers=2,
        meowgpt_cfg=base_ckpt["config"],
    )
    model = Text2MeowGPT(t2m_cfg).to(device)
    model.load_pretrained_meowgpt(str(CKPT_DIR / "meowgpt_best.pt"))

    bridge_params = list(model.bridge.parameters())
    gpt_params = list(model.gpt.parameters())
    print(f"Text2MeowGPT total params: {sum(p.numel() for p in model.parameters()):,} (bridge={sum(p.numel() for p in bridge_params):,})")

    epochs = 12
    batch_size = 32
    epoch_size = 2880  # 90 steps/epoch -> 1,080 steps
    train_ds = Text2MeowDataset(train_records, train_moods, train_pools, hidden_bank, epoch_size=epoch_size, train=True)
    val_ds = Text2MeowDataset(val_records, val_moods, val_pools, hidden_bank, train=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_t2m, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, collate_fn=collate_t2m)

    optimizer = torch.optim.AdamW(
        [
            {"params": bridge_params, "lr": 8e-4, "weight_decay": 0.03},
            {"params": gpt_params, "lr": 1.5e-4, "weight_decay": 0.05},
        ],
        betas=(0.9, 0.95),
    )

    total_steps = epochs * len(train_loader)
    warmup_steps = max(60, int(total_steps * 0.08))

    def lr_scale(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

    base_lrs = [8e-4, 1.5e-4]
    best_val = float("inf")
    best_state = None
    history = []
    global_step = 0

    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        tr_sum, cb0_sum, n_st = 0.0, 0.0, 0
        for h_text, t_mask, seqs in train_loader:
            sc = lr_scale(global_step)
            for pg, blr in zip(optimizer.param_groups, base_lrs):
                pg["lr"] = blr * sc
            h_text, t_mask, seqs = h_text.to(device), t_mask.to(device), seqs.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss, cbs = model.compute_loss(h_text, t_mask, seqs, cfg_drop_prob=0.15)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_sum += float(loss.item())
            cb0_sum += cbs[0]
            n_st += 1
            global_step += 1

        model.eval()
        val_sum, vcb0_sum, v_st = 0.0, 0.0, 0
        with torch.no_grad():
            for h_text, t_mask, seqs in val_loader:
                h_text, t_mask, seqs = h_text.to(device), t_mask.to(device), seqs.to(device)
                vloss, vcbs = model.compute_loss(h_text, t_mask, seqs, cfg_drop_prob=0.0, label_smoothing=0.0)
                val_sum += float(vloss.item())
                vcb0_sum += vcbs[0]
                v_st += 1

        tr_avg = tr_sum / max(1, n_st)
        val_avg = val_sum / max(1, v_st)
        history.append({
            "epoch": ep,
            "train_loss": round(tr_avg, 4),
            "val_loss": round(val_avg, 4),
            "train_cb0": round(cb0_sum / max(1, n_st), 3),
            "val_cb0": round(vcb0_sum / max(1, v_st), 3),
        })
        if val_avg < best_val:
            best_val = val_avg
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save({
                "llm_id": LLM_ID,
                "config": t2m_cfg.to_dict(),
                "state_dict": best_state,
                "best_val_loss": best_val,
            }, CKPT_DIR / "text2meow_qwen3.pt")

        print(
            f"Epoch {ep:02d}/{epochs} ({time.time()-ep_t0:.1f}s) | tr={tr_avg:.4f} (cb0={history[-1]['train_cb0']:.2f}) "
            f"| val={val_avg:.4f} (cb0={history[-1]['val_cb0']:.2f})",
            flush=True,
        )

    metrics = {
        "llm_backbone": LLM_ID,
        "bridge_params": sum(p.numel() for p in bridge_params),
        "total_params": sum(p.numel() for p in model.parameters()),
        "unique_bilingual_texts": len(all_texts),
        "train_pairs": len(train_records),
        "best_val_loss": round(best_val, 4),
        "train_time_s": round(time.time() - t0, 1),
        "history": history,
    }
    (CKPT_DIR / "text2meow_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"\nText2MeowGPT training complete in {time.time()-t0:.1f}s! Best val_loss={best_val:.4f}")

    # Generate audition samples from brand-new unseen Chinese & English human sentences!
    print("Generating unseen Chinese/English Text-to-Meow audition clips...")
    qwen = AutoModelForCausalLM.from_pretrained(LLM_ID, dtype=torch.float16).to(device)
    codec = MeowCodec(bandwidth=3.0, device=str(device))
    model.load_state_dict(best_state)
    model.to(device).eval()

    test_prompts = [
        ("zh_dinner", "乖宝过来吃罐头啦！今天加了个鸡肉冻干！"),
        ("zh_cuddle", "小可爱快到我怀里来贴贴，呼噜呼噜睡大觉"),
        ("zh_bird", "快看窗外！飞来一只大胖鸽子，快去抓它！"),
        ("zh_angry", "别挠沙发！滚出去！今天高低跟你干一架！"),
        ("en_hungry", "Come here sweetie, time for dinner and tuna treats!"),
        ("zh_overtime", "今天老板又让我加班写周报，好委屈好难过啊"),
    ]
    test_hiddens = encode_texts_with_qwen3([p[1] for p in test_prompts], tokenizer, qwen, device)
    for idx, ((tag, text), ht) in enumerate(zip(test_prompts, test_hiddens)):
        codes = model.generate_from_text_hidden(
            ht.unsqueeze(0),
            max_frames=165,
            min_frames=32,
            temperature=0.92,
            top_p=0.93,
            top_k=140,
            cfg_scale=2.4,
            repetition_penalty=1.08,
            seed=500 + idx,
        )
        wav = codec.decode(codes)
        sf.write(EVAL_DIR / f"t2m_{tag}.wav", wav, TARGET_SR, subtype="PCM_16")
        print(f"  t2m_{tag}.wav ({len(wav)/TARGET_SR:.2f}s) <- {text}")


if __name__ == "__main__":
    main()
