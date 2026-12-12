"""Train CatMoodClassifier on EnCodec latents + acoustic profiles, then pseudo-label unlabeled clips."""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, classification_report
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

ROOT = Path("/Users/apple/.gemini/antigravity/scratch/meow-gpt")
sys.path.insert(0, str(ROOT))

from src.model_classifier import CatMoodClassifier, ClassifierConfig
from src.taxonomy import MOODS, NUM_MOODS

PROC_DIR = ROOT / "data" / "processed"
CKPT_DIR = ROOT / "checkpoints"


class CatLatentDataset(Dataset):
    def __init__(self, records: list[dict], train: bool = False, max_frames: int = 270):
        self.records = records
        self.train = train
        self.max_frames = max_frames

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        r = self.records[idx]
        lat = r["latent"].float()  # [128, T]
        T = lat.shape[1]
        if T > self.max_frames:
            start = np.random.randint(0, T - self.max_frames) if self.train else 0
            lat = lat[:, start : start + self.max_frames]
            T = self.max_frames

        if self.train:
            # Light feature noise + SpecAugment-style time masking
            lat = lat + torch.randn_like(lat) * 0.08
            if T > 24 and np.random.rand() < 0.45:
                w = np.random.randint(4, max(5, T // 5))
                s = np.random.randint(0, T - w)
                lat = lat.clone()
                lat[:, s : s + w] = 0.0

        ac = r["acoustic"].float()
        if self.train:
            ac = ac + torch.randn_like(ac) * 0.02
        return lat, ac, int(r["mood_id"])


def collate_fn(batch):
    max_t = max(x[0].shape[1] for x in batch)
    B = len(batch)
    C = batch[0][0].shape[0]
    lats = torch.zeros((B, C, max_t), dtype=torch.float32)
    mask = torch.zeros((B, max_t), dtype=torch.bool)
    acs = torch.stack([x[1] for x in batch], dim=0)
    ys = torch.tensor([x[2] for x in batch], dtype=torch.long)
    for i, (lat, _, _) in enumerate(batch):
        t = lat.shape[1]
        lats[i, :, :t] = lat
        mask[i, :t] = True
    return lats, mask, acs, ys


def main():
    t0 = time.time()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Training CatMoodClassifier on {device}...")

    corpus = torch.load(PROC_DIR / "meow_corpus.pt", weights_only=False)
    records = corpus["records"]

    train_recs = [r for r in records if r["split"] == "train" and r["mood_id"] >= 0]
    val_recs = [r for r in records if r["split"] == "val" and not r["is_aug"] and r["mood_id"] >= 0]
    unlab_orig = [r for r in records if r["split"] == "unlabeled" and not r["is_aug"]]

    print(f"Train records (incl. aug): {len(train_recs)} | Val records (raw unseen): {len(val_recs)} | Unlabeled raw: {len(unlab_orig)}")
    train_counts = Counter(r["mood_id"] for r in train_recs)
    val_counts = Counter(r["mood_id"] for r in val_recs)
    print("Train class counts:", {MOODS[k].key: v for k, v in sorted(train_counts.items())})
    print("Val class counts:  ", {MOODS[k].key: v for k, v in sorted(val_counts.items())})

    # Balanced sampling so rare emotions get equal exposure
    sample_weights = [1.0 / (train_counts[r["mood_id"]] ** 0.75) for r in train_recs]
    sampler = WeightedRandomSampler(sample_weights, num_samples=max(len(train_recs), 1400), replacement=True)

    train_loader = DataLoader(
        CatLatentDataset(train_recs, train=True),
        batch_size=32,
        sampler=sampler,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        CatLatentDataset(val_recs, train=False),
        batch_size=32,
        shuffle=False,
        collate_fn=collate_fn,
    )

    cfg = ClassifierConfig(encodec_dim=128, acoustic_dim=16, hidden_dim=192, num_classes=NUM_MOODS, dropout=0.28)
    model = CatMoodClassifier(cfg).to(device)
    print(f"CatMoodClassifier parameters: {sum(p.numel() for p in model.parameters()):,}")

    epochs = 40
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=5e-5)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.06)

    best_score = -1.0
    best_state = None
    best_preds = None
    best_targets = None
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        n_batches = 0
        for lats, mask, acs, ys in train_loader:
            lats, mask, acs, ys = lats.to(device), mask.to(device), acs.to(device), ys.to(device)
            optimizer.zero_grad()
            logits = model(lats, mask, acs)
            loss = criterion(logits, ys)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_loss += float(loss.item())
            n_batches += 1
        scheduler.step()

        model.eval()
        all_preds, all_ys = [], []
        val_loss = 0.0
        v_batches = 0
        with torch.no_grad():
            for lats, mask, acs, ys in val_loader:
                lats, mask, acs, ys = lats.to(device), mask.to(device), acs.to(device), ys.to(device)
                logits = model(lats, mask, acs)
                val_loss += float(criterion(logits, ys).item())
                v_batches += 1
                all_preds.extend(logits.argmax(dim=-1).cpu().tolist())
                all_ys.extend(ys.cpu().tolist())

        acc = accuracy_score(all_ys, all_preds)
        macro_f1 = f1_score(all_ys, all_preds, average="macro", zero_division=0)
        score = 0.55 * macro_f1 + 0.45 * acc
        history.append({
            "epoch": ep,
            "train_loss": round(tr_loss / max(1, n_batches), 4),
            "val_loss": round(val_loss / max(1, v_batches), 4),
            "val_acc": round(acc, 4),
            "val_macro_f1": round(macro_f1, 4),
        })
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_preds = all_preds
            best_targets = all_ys

        if ep % 5 == 0 or ep == 1 or ep == epochs:
            print(
                f"Epoch {ep:02d}/{epochs} | train_loss={history[-1]['train_loss']:.4f} "
                f"| val_loss={history[-1]['val_loss']:.4f} | val_acc={acc*100:.1f}% | macro_f1={macro_f1*100:.1f}%"
            )

    model.load_state_dict(best_state)
    model.to(device).eval()

    best_acc = accuracy_score(best_targets, best_preds)
    best_f1 = f1_score(best_targets, best_preds, average="macro", zero_division=0)
    print(f"\nBest Val Accuracy: {best_acc*100:.1f}% | Best Macro-F1: {best_f1*100:.1f}% (elapsed {time.time()-t0:.1f}s)")
    present_labels = sorted(set(best_targets) | set(best_preds))
    print(classification_report(
        best_targets,
        best_preds,
        labels=present_labels,
        target_names=[MOODS[i].key for i in present_labels],
        zero_division=0,
    ))

    # Pseudo-label unlabeled deduped liladhii clips to enrich MeowGPT emotion conditioning
    print(f"Pseudo-labeling {len(unlab_orig)} unlabeled real cat utterances...")
    pseudo_map = {}
    pseudo_counts = Counter()
    with torch.no_grad():
        for r in unlab_orig:
            lat = r["latent"].float().unsqueeze(0).to(device)
            mask = torch.ones((1, lat.shape[2]), dtype=torch.bool, device=device)
            ac = r["acoustic"].float().unsqueeze(0).to(device)
            probs = torch.softmax(model(lat, mask, ac)[0], dim=-1).cpu().numpy()
            top_id = int(np.argmax(probs))
            top_p = float(probs[top_id])
            pseudo_map[r["base_uid"]] = {
                "mood_id": top_id,
                "mood_key": MOODS[top_id].key,
                "confidence": round(top_p, 4),
            }
            if top_p >= 0.55:
                pseudo_counts[MOODS[top_id].key] += 1

    print("High-confidence pseudo-labels (conf >= 0.55):", dict(pseudo_counts))
    (PROC_DIR / "pseudo_labels.json").write_text(json.dumps(pseudo_map, ensure_ascii=False, indent=2))

    # Save checkpoint & metrics
    torch.save({
        "config": cfg.to_dict(),
        "state_dict": best_state,
        "val_acc": best_acc,
        "val_macro_f1": best_f1,
        "moods": [m.key for m in MOODS],
    }, CKPT_DIR / "cat_classifier.pt")

    metrics = {
        "num_parameters": sum(p.numel() for p in model.parameters()),
        "train_samples": len(train_recs),
        "val_samples": len(val_recs),
        "best_val_acc": round(best_acc, 4),
        "best_val_macro_f1": round(best_f1, 4),
        "train_time_s": round(time.time() - t0, 1),
        "pseudo_labeled_confident": dict(pseudo_counts),
        "history": history,
    }
    (CKPT_DIR / "classifier_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
    print("Saved checkpoints/cat_classifier.pt and checkpoints/classifier_metrics.json")


if __name__ == "__main__":
    main()
