"""Train CatSemanticDecoder v4 (8 moods + 32 fine-grained original meanings + 1024-d Qwen3-Embedding space).

Uses:
  1. Ground-truth labeled cat vocalizations (CatMeows + CatSound V2 + ESC-50 + harvested videos)
  2. High-confidence pseudo-labeled real cat clips (conf >= 0.60 from our 79.2%-F1 classifier)
  3. Physically grounded 4-way acoustic-prosodic sub-intent labeling inside each mood (32 intents total)
  4. Real Qwen3-Embedding-0.6B target prototypes for 1024-d continuous semantic contrastive alignment!
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import AutoModel, AutoTokenizer

ROOT = Path("/Users/apple/.gemini/antigravity/scratch/meow-gpt")
sys.path.insert(0, str(ROOT))

from src.model_classifier import CatSemanticDecoder, SemanticDecoderConfig
from src.taxonomy import (
    INTENTS,
    MOODS,
    NUM_INTENTS,
    NUM_MOODS,
    assign_prosodic_sub_intent,
    compute_mood_acoustic_stats,
)

PROC_DIR = ROOT / "data" / "processed"
CKPT_DIR = ROOT / "checkpoints"


@torch.no_grad()
def compute_intent_qwen_prototypes(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute real Qwen3-Embedding-0.6B 1024-d prototypes for all 32 fine-grained intents + mean debiasing vector."""
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B", padding_side="left")
    mdl = AutoModel.from_pretrained("Qwen/Qwen3-Embedding-0.6B", dtype=torch.bfloat16).to(device).eval()

    texts = [f"{i.zh_name}：{i.semantic_desc_zh}" for i in INTENTS]
    enc = tok(texts, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
    hs = mdl(**enc).last_hidden_state[:, -1, :].float()
    raw_protos = F.normalize(hs, p=2, dim=-1).cpu()
    proto_mean = raw_protos.mean(dim=0, keepdim=True)
    debiased = F.normalize(raw_protos - 0.85 * proto_mean, p=2, dim=-1)
    del mdl
    if device.type == "mps":
        torch.mps.empty_cache()
    return raw_protos, proto_mean.squeeze(0), debiased


class SemanticCatDataset(Dataset):
    def __init__(self, items: list[tuple[dict, int, int, float]], train: bool = False, max_frames: int = 240):
        self.items = items
        self.train = train
        self.max_frames = max_frames

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        r, mid, iid, weight = self.items[idx]
        lat = r["latent"].float()
        T = lat.shape[1]
        if T > self.max_frames:
            s = np.random.randint(0, T - self.max_frames) if self.train else 0
            lat = lat[:, s : s + self.max_frames]
            T = self.max_frames
        if self.train:
            lat = lat + torch.randn_like(lat) * 0.07
            if T > 24 and np.random.rand() < 0.40:
                w = np.random.randint(4, max(5, T // 5))
                s = np.random.randint(0, T - w)
                lat = lat.clone()
                lat[:, s : s + w] = 0.0
        ac = r["acoustic"].float()
        if self.train:
            ac = ac + torch.randn_like(ac) * 0.015
        return lat, ac, mid, iid, weight


def collate_fn(batch):
    max_t = max(x[0].shape[1] for x in batch)
    B = len(batch)
    C = batch[0][0].shape[0]
    lats = torch.zeros((B, C, max_t), dtype=torch.float32)
    mask = torch.zeros((B, max_t), dtype=torch.bool)
    acs = torch.stack([x[1] for x in batch], dim=0)
    mids = torch.tensor([x[2] for x in batch], dtype=torch.long)
    iids = torch.tensor([x[3] for x in batch], dtype=torch.long)
    ws = torch.tensor([x[4] for x in batch], dtype=torch.float32)
    for i, (lat, _, _, _, _) in enumerate(batch):
        t = lat.shape[1]
        lats[i, :, :t] = lat
        mask[i, :t] = True
    return lats, mask, acs, mids, iids, ws


def main():
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Training CatSemanticDecoder v4 on {device}...", flush=True)

    print("Computing Qwen3-Embedding-0.6B 32-intent semantic prototypes...", flush=True)
    raw_protos, proto_mean, debiased_protos = compute_intent_qwen_prototypes(device)
    target_sem_bank = raw_protos.to(device)  # [32, 1024]

    corpus = torch.load(PROC_DIR / "meow_corpus.pt", weights_only=False)
    records = corpus["records"]
    pseudo_path = PROC_DIR / "pseudo_labels.json"
    pseudo_map = json.loads(pseudo_path.read_text()) if pseudo_path.exists() else {}

    # Compute per-mood acoustic stats from ALL labeled + high-confidence clips for balanced 32 sub-intents
    pool_for_stats = []
    for r in records:
        if r["mood_id"] >= 0:
            pool_for_stats.append(r)
        else:
            p = pseudo_map.get(r["base_uid"])
            if p and p.get("confidence", 0.0) >= 0.65:
                rc = dict(r)
                rc["mood_id"] = int(p["mood_id"])
                pool_for_stats.append(rc)
    mood_stats = compute_mood_acoustic_stats(pool_for_stats)

    train_items: list[tuple[dict, int, int, float]] = []
    val_items: list[tuple[dict, int, int, float]] = []

    for r in records:
        if r["split"] == "val" and not r["is_aug"] and r["mood_id"] >= 0:
            mid = int(r["mood_id"])
            iid = assign_prosodic_sub_intent(mid, r["acoustic"].numpy(), mood_stats)
            val_items.append((r, mid, iid, 1.0))
        elif r["split"] == "train" and r["mood_id"] >= 0:
            mid = int(r["mood_id"])
            iid = assign_prosodic_sub_intent(mid, r["acoustic"].numpy(), mood_stats)
            train_items.append((r, mid, iid, 1.0))
        elif r["split"] == "unlabeled" and not r["is_aug"]:
            p = pseudo_map.get(r["base_uid"])
            if p and p.get("confidence", 0.0) >= 0.68:
                mid = int(p["mood_id"])
                iid = assign_prosodic_sub_intent(mid, r["acoustic"].numpy(), mood_stats)
                # Slightly lower loss weight for pseudo-labeled samples to preserve clean GT boundaries
                train_items.append((r, mid, iid, 0.55))

    icnt = Counter(x[2] for x in train_items)
    print(f"Train items: {len(train_items)} (covering {len(icnt)}/32 intents, min={min(icnt.values())}, max={max(icnt.values())})", flush=True)
    print(f"Val raw unseen items: {len(val_items)}", flush=True)

    # Balanced sampling across all 32 fine-grained intents!
    sample_weights = [1.0 / (icnt[x[2]] ** 0.72) for x in train_items]
    sampler = WeightedRandomSampler(sample_weights, num_samples=max(len(train_items), 2800), replacement=True)

    train_loader = DataLoader(SemanticCatDataset(train_items, train=True), batch_size=32, sampler=sampler, collate_fn=collate_fn)
    val_loader = DataLoader(SemanticCatDataset(val_items, train=False), batch_size=32, shuffle=False, collate_fn=collate_fn)

    cfg = SemanticDecoderConfig(encodec_dim=128, acoustic_dim=16, hidden_dim=224, num_moods=NUM_MOODS, num_intents=NUM_INTENTS, sem_dim=1024, dropout=0.25)
    model = CatSemanticDecoder(cfg).to(device)
    print(f"CatSemanticDecoder v4 parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    epochs = 42
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.4e-3, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=5e-5)

    best_score = -1.0
    best_state = None
    best_metrics = {}

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        n_b = 0
        for lats, mask, acs, mids, iids, ws in train_loader:
            lats, mask, acs = lats.to(device), mask.to(device), acs.to(device)
            mids, iids, ws = mids.to(device), iids.to(device), ws.to(device)
            optimizer.zero_grad(set_to_none=True)
            m_lg, i_lg, sem = model(lats, mask, acs)

            loss_m = (F.cross_entropy(m_lg, mids, label_smoothing=0.05, reduction="none") * ws).mean()
            loss_i = (F.cross_entropy(i_lg, iids, label_smoothing=0.04, reduction="none") * ws).mean()
            # Direct cosine + contrastive InfoNCE into Qwen3-Embedding-0.6B 1024-d semantic space!
            tgt_sem = target_sem_bank[iids]
            loss_cos = (1.0 - (sem * tgt_sem).sum(dim=-1)).mul(ws).mean()
            sim_logits = (sem @ target_sem_bank.t()) * 14.0
            loss_nce = (F.cross_entropy(sim_logits, iids, reduction="none") * ws).mean()

            loss = 1.0 * loss_m + 1.1 * loss_i + 0.9 * loss_cos + 0.45 * loss_nce
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_loss += float(loss.item())
            n_b += 1
        scheduler.step()

        model.eval()
        y_m, p_m, y_i, p_i, p_i_top2 = [], [], [], [], []
        sem_cos_list = []
        with torch.no_grad():
            for lats, mask, acs, mids, iids, _ in val_loader:
                m_lg, i_lg, sem = model(lats.to(device), mask.to(device), acs.to(device))
                y_m.extend(mids.tolist())
                p_m.extend(m_lg.argmax(dim=-1).cpu().tolist())
                y_i.extend(iids.tolist())
                p_i.extend(i_lg.argmax(dim=-1).cpu().tolist())
                top2 = i_lg.topk(2, dim=-1).indices.cpu().tolist()
                p_i_top2.extend(int(yi in t2) for yi, t2 in zip(iids.tolist(), top2))
                tgt_s = target_sem_bank[iids.to(device)]
                sem_cos_list.extend((sem * tgt_s).sum(dim=-1).cpu().tolist())

        m_acc = accuracy_score(y_m, p_m)
        m_f1 = f1_score(y_m, p_m, average="macro", zero_division=0)
        i_acc = accuracy_score(y_i, p_i)
        i_top2 = float(np.mean(p_i_top2))
        avg_cos = float(np.mean(sem_cos_list))
        combo = 0.45 * m_f1 + 0.35 * i_acc + 0.20 * i_top2
        if combo > best_score:
            best_score = combo
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = {
                "epoch": ep,
                "val_mood_acc": round(m_acc, 4),
                "val_mood_macro_f1": round(m_f1, 4),
                "val_intent_top1_acc": round(i_acc, 4),
                "val_intent_top2_acc": round(i_top2, 4),
                "val_sem_cosine": round(avg_cos, 4),
            }
        if ep == 1 or ep % 6 == 0 or ep == epochs:
            print(
                f"Ep {ep:02d}/{epochs} | loss={tr_loss/max(1,n_b):.4f} | "
                f"mood_acc={m_acc*100:.1f}% f1={m_f1*100:.1f}% | "
                f"intent32_top1={i_acc*100:.1f}% top2={i_top2*100:.1f}% | sem_cos={avg_cos:.3f}",
                flush=True,
            )

    ckpt = {
        "version": 4,
        "config": cfg.to_dict(),
        "state_dict": best_state,
        "mood_acoustic_stats": mood_stats,
        "qwen_intent_protos_raw": raw_protos,
        "qwen_intent_proto_mean": proto_mean,
        "qwen_intent_protos_debiased": debiased_protos,
        "metrics": best_metrics,
    }
    torch.save(ckpt, CKPT_DIR / "cat_semantic_decoder_v4.pt")
    (CKPT_DIR / "semantic_decoder_v4_metrics.json").write_text(json.dumps(best_metrics, indent=2))
    print(f"\nDONE in {time.time()-t0:.1f}s! Best metrics: {best_metrics}", flush=True)


if __name__ == "__main__":
    main()
