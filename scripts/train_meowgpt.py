"""Train Mini MeowGPT (Delay-Pattern Autoregressive Cat Audio Transformer) from scratch on MPS."""

from __future__ import annotations

import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path("/Users/apple/.gemini/antigravity/scratch/meow-gpt")
sys.path.insert(0, str(ROOT))

from src.audio_utils import TARGET_SR
from src.codec import MeowCodec
from src.model_meowgpt import (
    EMO_OFFSET,
    EOS_ID,
    MeowGPTConfig,
    MiniMeowGPT,
    PAD_ID,
    SEP_ID,
    UNCOND_ID,
    build_delayed_block,
)
from src.taxonomy import MOODS, NUM_MOODS

PROC_DIR = ROOT / "data" / "processed"
CKPT_DIR = ROOT / "checkpoints"
EVAL_DIR = ROOT / "data" / "generated_eval"


class MeowLMDataset(Dataset):
    """Multi-task dataset yielding single-turn conditional meows & two-turn call-and-response pairs."""

    def __init__(
        self,
        records: list[dict],
        mood_ids: list[int],
        natural_pairs: list[tuple[int, int]],
        epoch_size: int = 3600,
        chat_prob: float = 0.36,
        cfg_drop_prob: float = 0.16,
        max_single_frames: int = 230,
        max_pair_each_frames: int = 185,
        train: bool = True,
    ):
        self.records = records
        self.mood_ids = mood_ids
        self.natural_pairs = natural_pairs
        self.epoch_size = epoch_size
        self.chat_prob = chat_prob
        self.cfg_drop_prob = cfg_drop_prob
        self.max_single_frames = max_single_frames
        self.max_pair_each_frames = max_pair_each_frames
        self.train = train

        # Build class-balanced sampling weights so every mood is richly represented
        counts = Counter(mood_ids)
        self.indices = list(range(len(records)))
        weights = np.array([1.0 / (counts[m] ** 0.55) for m in mood_ids], dtype=np.float64)
        self.probs = weights / weights.sum()

        self.by_mood: dict[int, list[int]] = defaultdict(list)
        for i, m in enumerate(mood_ids):
            self.by_mood[m].append(i)
        self.valid_moods = [m for m in self.by_mood if m >= 0 and len(self.by_mood[m]) > 0]

    def __len__(self) -> int:
        return self.epoch_size if self.train else len(self.records)

    def _cond_token(self, mood_id: int, allow_drop: bool = True) -> int:
        if mood_id < 0:
            return UNCOND_ID
        if allow_drop and self.train and random.random() < self.cfg_drop_prob:
            return UNCOND_ID
        return EMO_OFFSET + mood_id

    def _crop_codes(self, codes: torch.Tensor, max_frames: int) -> torch.Tensor:
        T = codes.shape[1]
        if T <= max_frames:
            return codes.long()
        start = random.randint(0, T - max_frames) if self.train else 0
        return codes[:, start : start + max_frames].long()

    def __getitem__(self, idx: int):
        if not self.train:
            r = self.records[idx]
            codes = self._crop_codes(r["codes"], self.max_single_frames)
            cond = self._cond_token(self.mood_ids[idx], allow_drop=False)
            seq = build_delayed_block(codes, cond, end_token=EOS_ID)
            mask = torch.ones(seq.shape[1], dtype=torch.bool)
            return seq, mask

        # Decide single-turn vs two-turn call-and-response
        if random.random() < self.chat_prob:
            if self.natural_pairs and random.random() < 0.50:
                idx_a, idx_b = random.choice(self.natural_pairs)
            else:
                idx_a = int(np.random.choice(self.indices, p=self.probs))
                # Pick a target mood uniformly so every reply personality is thoroughly trained
                m_b = random.choice(self.valid_moods)
                idx_b = random.choice(self.by_mood[m_b])

            codes_a = self._crop_codes(self.records[idx_a]["codes"], self.max_pair_each_frames)
            codes_b = self._crop_codes(self.records[idx_b]["codes"], self.max_pair_each_frames)
            cond_a = self._cond_token(self.mood_ids[idx_a], allow_drop=True)
            cond_b = self._cond_token(self.mood_ids[idx_b], allow_drop=True)

            blk_a = build_delayed_block(codes_a, cond_a, end_token=SEP_ID)
            blk_b = build_delayed_block(codes_b, cond_b, end_token=EOS_ID)
            seq = torch.cat([blk_a, blk_b], dim=1)
            # Compute loss on full sequence (teaches both listening/modeling prompt & generating reply)
            mask = torch.ones(seq.shape[1], dtype=torch.bool)
            return seq, mask

        # Single-turn conditional generation
        pick = int(np.random.choice(self.indices, p=self.probs))
        codes = self._crop_codes(self.records[pick]["codes"], self.max_single_frames)
        cond = self._cond_token(self.mood_ids[pick], allow_drop=True)
        seq = build_delayed_block(codes, cond, end_token=EOS_ID)
        mask = torch.ones(seq.shape[1], dtype=torch.bool)
        return seq, mask


def collate_lm(batch):
    K = batch[0][0].shape[0]
    max_len = max(x[0].shape[1] for x in batch)
    B = len(batch)
    seqs = torch.full((B, K, max_len), PAD_ID, dtype=torch.long)
    masks = torch.zeros((B, max_len), dtype=torch.bool)
    for i, (s, m) in enumerate(batch):
        L = s.shape[1]
        seqs[i, :, :L] = s
        masks[i, :L] = m
    return seqs, masks


def main():
    t0 = time.time()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Training Mini MeowGPT from scratch on {device}...")

    corpus = torch.load(PROC_DIR / "meow_corpus.pt", weights_only=False)
    all_records = corpus["records"]
    raw_pairs = corpus["natural_pairs"]

    pseudo_path = PROC_DIR / "pseudo_labels.json"
    pseudo_map = json.loads(pseudo_path.read_text()) if pseudo_path.exists() else {}

    # Build train pool (train + unlabeled) and val pool (raw unseen labeled val clips)
    train_records = []
    train_moods = []
    old_to_new = {}
    val_records = []
    val_moods = []

    for old_idx, r in enumerate(all_records):
        if r["split"] == "val":
            if not r["is_aug"]:
                val_records.append(r)
                val_moods.append(int(r["mood_id"]))
            continue

        # Training pool
        new_idx = len(train_records)
        old_to_new[old_idx] = new_idx
        train_records.append(r)
        if r["mood_id"] >= 0:
            train_moods.append(int(r["mood_id"]))
        else:
            pinfo = pseudo_map.get(r["base_uid"])
            if pinfo and pinfo["confidence"] >= 0.55:
                train_moods.append(int(pinfo["mood_id"]))
            else:
                train_moods.append(-1)  # unconditional

    mapped_pairs = [
        (old_to_new[a], old_to_new[b])
        for a, b in raw_pairs
        if a in old_to_new and b in old_to_new
    ]

    mood_summary = Counter(MOODS[m].key if m >= 0 else "uncond" for m in train_moods)
    total_train_tokens = sum(int(r["codes"].numel()) for r in train_records)
    print(f"Train utterances: {len(train_records)} ({total_train_tokens:,} RVQ tokens) | Val utterances: {len(val_records)}")
    print(f"Natural sequential pairs: {len(mapped_pairs)}")
    print("Train mood conditioning distribution:", dict(mood_summary))

    cfg = MeowGPTConfig(
        n_codebooks=4,
        num_emotions=NUM_MOODS,
        d_model=384,
        n_heads=6,
        n_layers=6,
        d_ff=1024,
        max_seq_len=512,
        dropout=0.15,
    )
    model = MiniMeowGPT(cfg).to(device)
    print(f"Mini MeowGPT v2 parameters: {model.num_parameters():,} (vocab={cfg.vocab_size} x {cfg.n_codebooks} codebooks)")

    epochs = 18
    batch_size = 32
    epoch_size = 2880  # 90 steps/epoch -> 1,620 total steps with full cosine annealing

    train_ds = MeowLMDataset(
        train_records,
        train_moods,
        mapped_pairs,
        epoch_size=epoch_size,
        chat_prob=0.35,
        cfg_drop_prob=0.16,
        train=True,
    )
    val_ds = MeowLMDataset(
        val_records,
        val_moods,
        [],
        train=False,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_lm, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, collate_fn=collate_lm)

    total_steps = epochs * len(train_loader)
    warmup_steps = max(90, int(total_steps * 0.08))
    base_lr = 7.5e-4
    min_lr = 3e-5

    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, betas=(0.9, 0.95), weight_decay=0.06)

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return base_lr * (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * prog))

    best_val_loss = float("inf")
    best_state = None
    history = []
    global_step = 0

    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        tr_loss_sum = 0.0
        cb_sums = [0.0] * cfg.n_codebooks
        n_steps = 0

        for seqs, masks in train_loader:
            lr = get_lr(global_step)
            for pg in optimizer.param_groups:
                pg["lr"] = lr
            seqs, masks = seqs.to(device), masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss, cb_l = model.compute_loss(seqs, masks)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            tr_loss_sum += float(loss.item())
            for k in range(cfg.n_codebooks):
                cb_sums[k] += cb_l[k]
            n_steps += 1
            global_step += 1

        # Validation on unseen real cat meows
        model.eval()
        val_loss_sum = 0.0
        val_cb_sums = [0.0] * cfg.n_codebooks
        v_steps = 0
        with torch.no_grad():
            for seqs, masks in val_loader:
                seqs, masks = seqs.to(device), masks.to(device)
                vloss, vcb = model.compute_loss(seqs, masks, label_smoothing=0.0)
                val_loss_sum += float(vloss.item())
                for k in range(cfg.n_codebooks):
                    val_cb_sums[k] += vcb[k]
                v_steps += 1

        tr_avg = tr_loss_sum / max(1, n_steps)
        val_avg = val_loss_sum / max(1, v_steps)
        tr_cbs = [round(x / max(1, n_steps), 3) for x in cb_sums]
        val_cbs = [round(x / max(1, v_steps), 3) for x in val_cb_sums]

        history.append({
            "epoch": ep,
            "step": global_step,
            "lr": round(lr, 6),
            "train_loss": round(tr_avg, 4),
            "val_loss": round(val_avg, 4),
            "train_cb_losses": tr_cbs,
            "val_cb_losses": val_cbs,
        })

        # Save best validation checkpoint immediately whenever improved
        if val_avg < best_val_loss:
            best_val_loss = val_avg
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save({
                "config": cfg.to_dict(),
                "state_dict": best_state,
                "best_val_loss": best_val_loss,
                "moods": [m.key for m in MOODS],
            }, CKPT_DIR / "meowgpt_best.pt")

        print(
            f"Epoch {ep:02d}/{epochs} ({time.time()-ep_t0:.1f}s) | lr={lr:.2e} "
            f"| tr={tr_avg:.4f} (cb0={tr_cbs[0]:.2f}) | val={val_avg:.4f} (cb0={val_cbs[0]:.2f})",
            flush=True,
        )

    final_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    # Save BOTH best-val and final checkpoints (we'll audition both if helpful!)
    torch.save({
        "config": cfg.to_dict(),
        "state_dict": best_state,
        "best_val_loss": best_val_loss,
        "moods": [m.key for m in MOODS],
    }, CKPT_DIR / "meowgpt_best.pt")

    torch.save({
        "config": cfg.to_dict(),
        "state_dict": final_state,
        "final_train_loss": history[-1]["train_loss"],
        "final_val_loss": history[-1]["val_loss"],
        "moods": [m.key for m in MOODS],
    }, CKPT_DIR / "meowgpt_final.pt")

    metrics = {
        "architecture": "Delay-Pattern RoPE SwiGLU Audio Transformer (EnCodec 24kHz RVQ-4)",
        "num_parameters": model.num_parameters(),
        "config": cfg.to_dict(),
        "train_utterances": len(train_records),
        "val_utterances": len(val_records),
        "total_train_rvq_tokens": total_train_tokens,
        "natural_dialogue_pairs": len(mapped_pairs),
        "epochs": epochs,
        "total_steps": global_step,
        "best_val_loss": round(best_val_loss, 4),
        "final_train_loss": history[-1]["train_loss"],
        "final_val_loss": history[-1]["val_loss"],
        "train_time_s": round(time.time() - t0, 1),
        "mood_conditioning_counts": dict(mood_summary),
        "history": history,
    }
    (CKPT_DIR / "meowgpt_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"\nTraining complete in {time.time()-t0:.1f}s! Best val_loss={best_val_loss:.4f}, final train_loss={history[-1]['train_loss']:.4f}")

    # Generate audition samples across moods for immediate human/agent listening check
    print("Generating audition samples from meowgpt_best.pt and meowgpt_final.pt...")
    codec = MeowCodec(bandwidth=3.0, device=str(device))

    for tag, state in [("best", best_state), ("final", final_state)]:
        model.load_state_dict(state)
        model.to(device).eval()
        for m in MOODS:
            codes, _ = model.generate(
                cond_token=EMO_OFFSET + m.id,
                max_frames=160,
                min_frames=32,
                temperature=0.92,
                top_p=0.93,
                top_k=140,
                cfg_scale=2.0,
                repetition_penalty=1.08,
                seed=400 + m.id,
            )
            wav = codec.decode(codes)
            sf.write(EVAL_DIR / f"{tag}_{m.key}.wav", wav, TARGET_SR, subtype="PCM_16")

        # Also test a prompt-continuation reply on a real val cat meow!
        if val_records:
            p_rec = val_records[0]
            reply_codes, _ = model.generate(
                cond_token=EMO_OFFSET + 3,  # affection reply
                prompt_codes=p_rec["codes"].long(),
                prompt_cond_token=EMO_OFFSET + int(p_rec["mood_id"]),
                max_frames=150,
                min_frames=32,
                temperature=0.92,
                top_p=0.93,
                top_k=140,
                cfg_scale=2.0,
                repetition_penalty=1.08,
                seed=777,
            )
            wav_reply = codec.decode(reply_codes)
            sf.write(EVAL_DIR / f"{tag}_reply_affection.wav", wav_reply, TARGET_SR, subtype="PCM_16")

    print(f"Saved audition samples to {EVAL_DIR}")


if __name__ == "__main__":
    main()
