"""Warm-start Fine-Tune MiniMeowGPT v4 on 32 Fine-Grained Communicative Intents (Studio-Clean + Multi-Meow).

Expands v3's 13.8M studio-clean MiniMeowGPT cleanly from 12 mood tokens to:
  - 12 parent mood tokens  (EMO_OFFSET + 0..7)
  - 32 fine-grained original-meaning intent tokens (INTENT_OFFSET + 0..31)

Initializes each fine-grained intent embedding from its parent mood embedding + small orthogonal
perturbation, then fine-tunes on studio-clean clips & same-intent multi-meow chains so each of
the 32 communicative meanings produces genuinely distinct acoustic prosody recoverable by
CatSemanticDecoder v4.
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
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path("/Users/apple/.gemini/antigravity/scratch/meow-gpt")
sys.path.insert(0, str(ROOT))

from src.model_meowgpt import (
    EMO_OFFSET,
    EOS_ID,
    INTENT_OFFSET,
    MeowGPTConfig,
    MiniMeowGPT,
    PAD_ID,
    SEP_ID,
    UNCOND_ID,
    build_delayed_block,
)
from src.taxonomy import INTENTS, NUM_INTENTS, assign_prosodic_sub_intent

PROC_DIR = ROOT / "data" / "processed"
CKPT_DIR = ROOT / "checkpoints"


class SemanticMeowLMDataset(Dataset):
    def __init__(self, items: list[dict], epoch_size: int = 2400, max_frames: int = 270):
        self.items = items
        self.epoch_size = epoch_size
        self.max_frames = max_frames
        counts = Counter(x["intent_id"] for x in items)
        weights = np.array([1.0 / (counts[x["intent_id"]] ** 0.58) for x in items], dtype=np.float64)
        self.probs = weights / weights.sum()
        self.indices = list(range(len(items)))

        self.by_intent: dict[int, list[int]] = defaultdict(list)
        for idx, it in enumerate(items):
            self.by_intent[it["intent_id"]].append(idx)

    def __len__(self) -> int:
        return self.epoch_size

    def _pick_codes(self, idx: int) -> torch.Tensor:
        return self.items[idx]["codes"][:, : self.max_frames].long()

    def __getitem__(self, _):
        pick = int(np.random.choice(self.indices, p=self.probs))
        it = self.items[pick]
        iid = it["intent_id"]
        mid = it["mood_id"]
        codes = self._pick_codes(pick)

        # 25% two-turn call-and-response dialogue block (supports multi-turn Cat <-> Human memory!)
        if random.random() < 0.25:
            pick2 = int(np.random.choice(self.indices, p=self.probs))
            it2 = self.items[pick2]
            c1 = codes[:, :145]
            c2 = it2["codes"][:, :150].long()
            cond1 = self._sample_cond(mid, iid)
            cond2 = self._sample_cond(it2["mood_id"], it2["intent_id"])
            return torch.cat([
                build_delayed_block(c1, cond1, end_token=SEP_ID),
                build_delayed_block(c2, cond2, end_token=EOS_ID),
            ], dim=1)

        # 75% single-turn utterance (focusing on golden emotion-locked 0.8-2.2s window!)
        cond = self._sample_cond(mid, iid)
        return build_delayed_block(codes, cond, end_token=EOS_ID)

    @staticmethod
    def _sample_cond(mid: int, iid: int) -> int:
        r = random.random()
        if r < 0.12:
            return UNCOND_ID
        elif r < 0.28:
            return EMO_OFFSET + mid
        else:
            return INTENT_OFFSET + iid


def collate_seq(batch):
    K = batch[0].shape[0]
    max_len = max(x.shape[1] for x in batch)
    seqs = torch.full((len(batch), K, max_len), PAD_ID, dtype=torch.long)
    masks = torch.zeros((len(batch), max_len), dtype=torch.bool)
    for i, s in enumerate(batch):
        seqs[i, :, : s.shape[1]] = s
        masks[i, : s.shape[1]] = True
    return seqs, masks


def expand_v3_to_v4(v3_ckpt: dict) -> MiniMeowGPT:
    old_cfg = MeowGPTConfig.from_dict(v3_ckpt["config"])
    new_cfg = MeowGPTConfig(
        n_codebooks=old_cfg.n_codebooks,
        num_emotions=max(old_cfg.num_emotions, 12),
        num_intents=NUM_INTENTS,
        d_model=old_cfg.d_model,
        n_heads=old_cfg.n_heads,
        n_layers=old_cfg.n_layers,
        d_ff=old_cfg.d_ff,
        max_seq_len=old_cfg.max_seq_len,
        dropout=old_cfg.dropout,
    )
    model = MiniMeowGPT(new_cfg)
    old_sd = v3_ckpt["state_dict"]
    new_sd = model.state_dict()
    old_v = old_cfg.vocab_size

    for k, v in old_sd.items():
        if k.startswith("embeddings.") and k.endswith(".weight"):
            w = new_sd[k].clone()
            w[:old_v] = v
            # Initialize each fine-grained intent token from its parent mood embedding + small orthogonal jitter
            for iid in range(NUM_INTENTS):
                parent_tok = EMO_OFFSET + (iid // 4)
                w[INTENT_OFFSET + iid] = v[parent_tok] + torch.randn_like(v[parent_tok]) * 0.015
            new_sd[k] = w
        elif k.startswith("heads.") and k.endswith(".weight"):
            w = new_sd[k].clone()
            w[:old_v] = v
            for iid in range(NUM_INTENTS):
                parent_tok = EMO_OFFSET + (iid // 4)
                w[INTENT_OFFSET + iid] = v[parent_tok] + torch.randn_like(v[parent_tok]) * 0.01
            new_sd[k] = w
        elif k in new_sd and new_sd[k].shape == v.shape:
            new_sd[k] = v

    model.load_state_dict(new_sd)
    return model


def main():
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Fine-tuning MiniMeowGPT v4 (32 Fine-Grained Intents) on {device}...", flush=True)

    sem_ckpt = torch.load(CKPT_DIR / "cat_semantic_decoder_v4.pt", map_location="cpu", weights_only=False)
    mood_stats = sem_ckpt["mood_acoustic_stats"]

    corpus = torch.load(PROC_DIR / "meow_corpus.pt", weights_only=False)
    pseudo_path = PROC_DIR / "pseudo_labels.json"
    pseudo_map = json.loads(pseudo_path.read_text()) if pseudo_path.exists() else {}

    # Prefer clean studio sources (exclude raw noisy YouTube tracks so we preserve v3's studio clarity!)
    items = []
    for r in corpus["records"]:
        src_l = str(r.get("source", "")).lower()
        if "youtube" in src_l or "video_harvest" in src_l:
            continue
        mid = int(r["mood_id"])
        if mid < 0:
            p = pseudo_map.get(r["base_uid"])
            if not p or p.get("confidence", 0.0) < 0.72:
                continue
            mid = int(p["mood_id"])
        if r["codes"].shape[1] < 24:
            continue
        iid = assign_prosodic_sub_intent(mid, r["acoustic"].numpy(), mood_stats)
        items.append({"codes": r["codes"], "mood_id": mid, "intent_id": iid})

    cnt = Counter(x["intent_id"] for x in items)
    print(f"Clean fine-tuning clips: {len(items)} covering {len(cnt)}/32 fine-grained intents", flush=True)

    v3_ckpt = torch.load(CKPT_DIR / "meowgpt_best.pt", map_location="cpu", weights_only=False)
    model = expand_v3_to_v4(v3_ckpt).to(device)
    print(f"MiniMeowGPT v4 parameters: {model.num_parameters():,} (vocab={model.cfg.vocab_size})", flush=True)

    ds = SemanticMeowLMDataset(items, epoch_size=2240, max_frames=260)
    loader = DataLoader(ds, batch_size=16, shuffle=True, collate_fn=collate_seq)

    epochs = 10
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.2e-4, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=2e-5)

    best_loss = 999.0
    best_state = None
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        tot, cb0_tot, nb = 0.0, 0.0, 0
        for seqs, masks in loader:
            seqs, masks = seqs.to(device), masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss, cbs = model.compute_loss(seqs, loss_mask=masks)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.2)
            optimizer.step()
            tot += float(loss.item())
            cb0_tot += float(cbs[0])
            nb += 1
        scheduler.step()
        avg_l = tot / max(1, nb)
        avg_cb0 = cb0_tot / max(1, nb)
        history.append({"epoch": ep, "loss": round(avg_l, 4), "cb0_loss": round(avg_cb0, 4)})
        print(f"Ep {ep:02d}/{epochs} | loss={avg_l:.4f} | cb0={avg_cb0:.4f} | lr={scheduler.get_last_lr()[0]:.6f}", flush=True)
        if avg_l < best_loss:
            best_loss = avg_l
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    out_ckpt = {
        "version": 4,
        "config": model.cfg.to_dict(),
        "state_dict": best_state,
        "best_loss": round(best_loss, 4),
        "num_intents": NUM_INTENTS,
    }
    torch.save(out_ckpt, CKPT_DIR / "meowgpt_v4_semantic.pt")
    (CKPT_DIR / "meowgpt_v4_metrics.json").write_text(
        json.dumps({"best_loss": round(best_loss, 4), "elapsed_s": round(time.time() - t0, 1), "history": history}, indent=2)
    )
    print(f"\nSaved checkpoints/meowgpt_v4_semantic.pt (best_loss={best_loss:.4f}) in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
