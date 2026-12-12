"""Train Multimodal Meow-to-Text LLM (AudioToQwenProjector + Qwen3-0.6B LoRA).

Reads raw EnCodec 128-d latents + 16-d acoustic profile directly inside Qwen3-0.6B-Instruct's
embedding space and fine-tunes Qwen3 via lightweight LoRA to generate free-form Chinese & English
feline translations and ethological interpretations.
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
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/Users/apple/.gemini/antigravity/scratch/meow-gpt")
sys.path.insert(0, str(ROOT))

from src.model_classifier import CatMoodClassifier, ClassifierConfig
from src.model_meow2text import (
    AudioProjectorConfig,
    AudioToQwenProjector,
    extract_lora_state_dict,
    inject_lora,
)
from src.multimodal_texts import build_meow2text_target, load_meow10k_captions
from src.taxonomy import MOODS, NUM_MOODS

PROC_DIR = ROOT / "data" / "processed"
CKPT_DIR = ROOT / "checkpoints"
LLM_ID = "Qwen/Qwen3-0.6B"

SYS_PROMPT = (
    "你是精通猫语与动物行为学的多模态语音翻译官。"
    "你会直接听取猫咪叫声的声学特征，用简洁生动的语言翻译出猫咪想说的话并说明声学与情绪依据。"
)
USER_PRE_ZH = "请听下面这段猫叫音频，用中文翻译猫咪此刻的意思：\n"
USER_POST_ZH = "\n请直接给出翻译和简短解读。"
USER_PRE_EN = "Listen to this cat vocalization audio and translate what the cat is expressing in English:\n"
USER_POST_EN = "\nProvide a concise translation and brief ethology note."


def build_prompt_token_pieces(tokenizer, lang: str = "zh") -> tuple[list[int], list[int]]:
    """Split Qwen3 non-thinking ChatML prompt cleanly around the audio embedding insertion point."""
    marker = "<|AUDIO_SLOT|>"
    user_txt = (USER_PRE_ZH + marker + USER_POST_ZH) if lang == "zh" else (USER_PRE_EN + marker + USER_POST_EN)
    msgs = [
        {"role": "system", "content": SYS_PROMPT},
        {"role": "user", "content": user_txt},
    ]
    full_prompt = tokenizer.apply_chat_template(
        msgs,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    before, after = full_prompt.split(marker, 1)
    before_ids = tokenizer.encode(before, add_special_tokens=False)
    after_ids = tokenizer.encode(after, add_special_tokens=False)
    return before_ids, after_ids


class Meow2TextDataset(Dataset):
    def __init__(
        self,
        records: list[dict],
        mood_ids: list[int],
        mood_anchors: list[torch.Tensor],
        m10k_caps: dict[str, tuple[str, str]],
        tokenizer,
        pieces_zh: tuple[list[int], list[int]],
        pieces_en: tuple[list[int], list[int]],
        epoch_size: int = 1600,
        max_frames: int = 225,
        train: bool = True,
    ):
        self.records = records
        self.mood_ids = mood_ids
        self.mood_anchors = mood_anchors
        self.m10k_caps = m10k_caps
        self.tokenizer = tokenizer
        self.pieces_zh = pieces_zh
        self.pieces_en = pieces_en
        self.epoch_size = epoch_size
        self.max_frames = max_frames
        self.train = train
        self.eos_id = tokenizer.eos_token_id

        counts = Counter(mood_ids)
        self.indices = list(range(len(records)))
        weights = np.array([1.0 / (counts[m] ** 0.65) for m in mood_ids], dtype=np.float64)
        self.probs = weights / weights.sum()

    def __len__(self) -> int:
        return self.epoch_size if self.train else len(self.records)

    def __getitem__(self, idx: int):
        pick = int(np.random.choice(self.indices, p=self.probs)) if self.train else idx
        r = self.records[pick]
        mid = self.mood_ids[pick]
        lat = r["latent"].float()  # [128, T]
        if lat.shape[1] > self.max_frames:
            s = random.randint(0, lat.shape[1] - self.max_frames) if self.train else 0
            lat = lat[:, s : s + self.max_frames]
        if self.train:
            lat = lat + torch.randn_like(lat) * 0.05

        ac = r["acoustic"].float()
        anchor = self.mood_anchors[pick].float()
        if self.train:
            # Slight Dirichlet/noise smoothing on mood anchor so projector uses BOTH EnCodec latents and anchor
            anchor = torch.softmax(torch.log(anchor.clamp_min(1e-4)) + torch.randn_like(anchor) * 0.25, dim=-1)
        ac_24 = torch.cat([ac, anchor], dim=-1)
        uid = r["base_uid"]
        intent = ""
        if uid.startswith("m10k_aud_") or uid.startswith("m10k_yt_"):
            fn = uid.split("_", 2)[2].rsplit("_", 1)[0] + ".wav"
            if fn in self.m10k_caps:
                intent = self.m10k_caps[fn][0]

        # 75% Chinese, 25% English during training; always Chinese on val
        lang = ("zh" if random.random() < 0.75 else "en") if self.train else "zh"
        before_ids, after_ids = self.pieces_zh if lang == "zh" else self.pieces_en
        target_str = build_meow2text_target(mid, ac, lang=lang, meow10k_intent=intent)
        target_ids = self.tokenizer.encode(target_str, add_special_tokens=False) + [self.eos_id]

        return lat, ac_24, mid, before_ids, after_ids, target_ids


def collate_m2t(batch):
    # Variable audio lengths -> pad latents and keep per-item token lists for exact embedding assembly
    return batch


def build_batch_inputs(batch, projector, qwen, device):
    """Assemble exact [before_text | audio_tokens | after_text | target_text] embeddings and labels."""
    embed_layer = qwen.get_input_embeddings()
    llm_dtype = embed_layer.weight.dtype

    # Pad audio latents to run projector in one vectorized forward pass
    B = len(batch)
    max_ta = max(x[0].shape[1] for x in batch)
    # Pad to multiple of 6 for clean strided conv
    max_ta = max(12, ((max_ta + 5) // 6) * 6)
    lats = torch.zeros((B, 128, max_ta), dtype=torch.float32, device=device)
    acs = torch.stack([x[1] for x in batch], dim=0).to(device)
    raw_lens = []
    for i, item in enumerate(batch):
        t = item[0].shape[1]
        lats[i, :, :t] = item[0].to(device)
        raw_lens.append(t)

    aud_all, aux_logits = projector(lats, acs, return_aux=True)  # [B, T_out + 3, D], [B, 8]
    mood_targets = torch.tensor([x[2] for x in batch], dtype=torch.long, device=device)

    seq_embeds = []
    seq_labels = []
    for i, (_, _, _, before_ids, after_ids, target_ids) in enumerate(batch):
        # Compute valid downsampled length for item i
        t_valid = max(2, math.ceil(raw_lens[i] / 6.0))
        # Take [START, AC_SUMMARY, valid audio frames, END]
        aud_i = torch.cat([aud_all[i, : 2 + t_valid], aud_all[i, -1:]], dim=0).to(llm_dtype)

        bef_t = torch.tensor(before_ids, dtype=torch.long, device=device)
        aft_t = torch.tensor(after_ids, dtype=torch.long, device=device)
        tgt_t = torch.tensor(target_ids, dtype=torch.long, device=device)

        bef_e = embed_layer(bef_t)
        aft_e = embed_layer(aft_t)
        tgt_e = embed_layer(tgt_t)

        emb_i = torch.cat([bef_e, aud_i, aft_e, tgt_e], dim=0)
        prefix_len = bef_e.shape[0] + aud_i.shape[0] + aft_e.shape[0]
        lbl_i = torch.cat([
            torch.full((prefix_len,), -100, dtype=torch.long, device=device),
            tgt_t,
        ], dim=0)
        seq_embeds.append(emb_i)
        seq_labels.append(lbl_i)

    max_L = max(e.shape[0] for e in seq_embeds)
    D = seq_embeds[0].shape[1]
    out_embeds = torch.zeros((B, max_L, D), dtype=llm_dtype, device=device)
    out_mask = torch.zeros((B, max_L), dtype=torch.long, device=device)
    out_labels = torch.full((B, max_L), -100, dtype=torch.long, device=device)

    for i, (e, l) in enumerate(zip(seq_embeds, seq_labels)):
        L = e.shape[0]
        out_embeds[i, :L] = e
        out_mask[i, :L] = 1
        out_labels[i, :L] = l

    return out_embeds, out_mask, out_labels, aux_logits, mood_targets


def compute_selective_lm_loss(qwen, embeds: torch.Tensor, mask: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Run lm_head ONLY on valid target positions (labels != -100) for 3x faster 151k-vocab training."""
    out = qwen.model(inputs_embeds=embeds, attention_mask=mask, use_cache=False)
    hidden = out.last_hidden_state[:, :-1, :]  # [B, L-1, D]
    shift_labels = labels[:, 1:]               # [B, L-1]
    valid = shift_labels != -100
    valid_hidden = hidden[valid]               # [N_valid, D]
    valid_labels = shift_labels[valid]         # [N_valid]
    logits = qwen.lm_head(valid_hidden).float()
    return F.cross_entropy(logits, valid_labels)


def main():
    t0 = time.time()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Training Multimodal Meow2Text (AudioProjector + Qwen3-0.6B LoRA) on {device}...")

    corpus = torch.load(PROC_DIR / "meow_corpus.pt", weights_only=False)
    all_records = corpus["records"]
    pseudo_path = PROC_DIR / "pseudo_labels.json"
    pseudo_map = json.loads(pseudo_path.read_text()) if pseudo_path.exists() else {}
    m10k_caps = load_meow10k_captions(ROOT / "data" / "raw")

    train_records, train_moods = [], []
    val_records, val_moods = [], []

    for r in all_records:
        mid = int(r["mood_id"])
        if r["split"] == "val":
            if not r["is_aug"] and mid >= 0:
                val_records.append(r)
                val_moods.append(mid)
            continue

        # Use gold labeled train clips + high-confidence Meow-10K / pseudo-labeled clips
        if mid >= 0:
            train_records.append(r)
            train_moods.append(mid)
        else:
            pinfo = pseudo_map.get(r["base_uid"])
            if pinfo and pinfo["confidence"] >= 0.72:
                train_records.append(r)
                train_moods.append(int(pinfo["mood_id"]))

    print(f"Meow2Text train clips: {len(train_records)} | unseen val clips: {len(val_records)}")

    # Precompute grounded 8-dim mood anchors from our 80%-accurate CatMoodClassifier
    cls_ckpt = torch.load(CKPT_DIR / "cat_classifier.pt", map_location="cpu", weights_only=False)
    classifier = CatMoodClassifier(ClassifierConfig.from_dict(cls_ckpt["config"])).to(device)
    classifier.load_state_dict(cls_ckpt["state_dict"])
    classifier.eval()

    @torch.no_grad()
    def get_anchors(recs):
        out = []
        for r in recs:
            lat = r["latent"].float().unsqueeze(0).to(device)
            msk = torch.ones((1, lat.shape[2]), dtype=torch.bool, device=device)
            ac = r["acoustic"].float().unsqueeze(0).to(device)
            p = torch.softmax(classifier(lat, msk, ac)[0], dim=-1).cpu()
            out.append(p)
        return out

    train_anchors = get_anchors(train_records)
    val_anchors = get_anchors(val_records)
    del classifier

    tokenizer = AutoTokenizer.from_pretrained(LLM_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    qwen = AutoModelForCausalLM.from_pretrained(LLM_ID, dtype=torch.bfloat16).to(device)

    # Inject lightweight toggleable LoRA into Qwen3 attention projections
    lora_layers = inject_lora(qwen, target_names=("q_proj", "k_proj", "v_proj", "o_proj"), r=16, alpha=32.0, dropout=0.05)
    qwen.to(device)
    lora_params = [p for m in lora_layers for p in (m.lora_A, m.lora_B)]

    proj_cfg = AudioProjectorConfig(
        encodec_dim=128,
        acoustic_dim=24,
        llm_dim=int(qwen.config.hidden_size),
        hidden_dim=384,
        lora_r=16,
        lora_alpha=32.0,
        num_moods=NUM_MOODS,
    )
    projector = AudioToQwenProjector(proj_cfg).to(device)
    proj_params = list(projector.parameters())

    print(
        f"Trainable params: AudioProjector={sum(p.numel() for p in proj_params):,} | "
        f"Qwen3 LoRA={sum(p.numel() for p in lora_params):,} (frozen Qwen3={sum(p.numel() for p in qwen.parameters() if not p.requires_grad):,})"
    )

    pieces_zh = build_prompt_token_pieces(tokenizer, "zh")
    pieces_en = build_prompt_token_pieces(tokenizer, "en")

    epochs = 3
    batch_size = 4
    grad_accum = 2
    epoch_size = 512  # 128 micro-steps / 64 optimizer steps per epoch -> 192 opt steps total (~3 min on MPS!)
    train_ds = Meow2TextDataset(train_records, train_moods, train_anchors, m10k_caps, tokenizer, pieces_zh, pieces_en, epoch_size=epoch_size, train=True)
    val_ds = Meow2TextDataset(val_records, val_moods, val_anchors, m10k_caps, tokenizer, pieces_zh, pieces_en, train=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_m2t, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, collate_fn=collate_m2t)

    optimizer = torch.optim.AdamW(
        [
            {"params": proj_params, "lr": 1.5e-3, "weight_decay": 0.02},
            {"params": lora_params, "lr": 3.5e-4, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.95),
    )

    total_opt_steps = epochs * (len(train_loader) // grad_accum)
    warmup_steps = max(20, int(total_opt_steps * 0.12))
    base_lrs = [1.5e-3, 3.5e-4]

    def lr_scale(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

    best_val = float("inf")
    best_proj_state = None
    best_lora_state = None
    history = []
    opt_step = 0

    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        projector.train()
        qwen.train()
        tr_sum, n_st = 0.0, 0
        optimizer.zero_grad(set_to_none=True)

        for step_i, batch in enumerate(train_loader, 1):
            embeds, mask, labels, aux_logits, mood_tgts = build_batch_inputs(batch, projector, qwen, device)
            lm_loss = compute_selective_lm_loss(qwen, embeds, mask, labels)
            aux_loss = F.cross_entropy(aux_logits, mood_tgts)
            loss = lm_loss + 0.45 * aux_loss
            (loss / grad_accum).backward()
            tr_sum += float(lm_loss.item())
            n_st += 1

            if step_i % grad_accum == 0 or step_i == len(train_loader):
                sc = lr_scale(opt_step)
                for pg, blr in zip(optimizer.param_groups, base_lrs):
                    pg["lr"] = blr * sc
                torch.nn.utils.clip_grad_norm_(proj_params + lora_params, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

            if step_i % 32 == 0:
                print(
                    f"  [Ep {ep}/{epochs}] step {step_i}/{len(train_loader)} | lm_loss={tr_sum/n_st:.4f} aux={aux_loss.item():.3f} ({time.time()-ep_t0:.1f}s)",
                    flush=True,
                )

        projector.eval()
        qwen.eval()
        val_sum, v_st = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                embeds, mask, labels, _, _ = build_batch_inputs(batch, projector, qwen, device)
                val_sum += float(compute_selective_lm_loss(qwen, embeds, mask, labels).item())
                v_st += 1

        tr_avg = tr_sum / max(1, n_st)
        val_avg = val_sum / max(1, v_st)
        history.append({"epoch": ep, "train_loss": round(tr_avg, 4), "val_loss": round(val_avg, 4)})
        if val_avg < best_val:
            best_val = val_avg
            best_proj_state = {k: v.detach().cpu().clone() for k, v in projector.state_dict().items()}
            best_lora_state = extract_lora_state_dict(qwen)
            torch.save({
                "llm_id": LLM_ID,
                "config": proj_cfg.to_dict(),
                "projector_state": best_proj_state,
                "lora_state": best_lora_state,
                "best_val_loss": best_val,
            }, CKPT_DIR / "meow2text_qwen3_lora.pt")

        print(f"Epoch {ep:02d}/{epochs} ({time.time()-ep_t0:.1f}s) | train_loss={tr_avg:.4f} | val_loss={val_avg:.4f}", flush=True)

    metrics = {
        "llm_backbone": LLM_ID,
        "projector_params": sum(p.numel() for p in proj_params),
        "lora_params": sum(p.numel() for p in lora_params),
        "train_clips": len(train_records),
        "val_clips": len(val_records),
        "best_val_loss": round(best_val, 4),
        "train_time_s": round(time.time() - t0, 1),
        "history": history,
    }
    (CKPT_DIR / "meow2text_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"\nMeow2Text Qwen3-LoRA training complete in {time.time()-t0:.1f}s! Best val_loss={best_val:.4f}")

    # Live free-form generation check on 5 unseen real cat validation recordings!
    print("\n=== Live Qwen3-0.6B+LoRA Translations of Unseen Real Cat Meows ===")
    projector.load_state_dict(best_proj_state)
    projector.eval()
    qwen.eval()
    embed_layer = qwen.get_input_embeddings()
    llm_dtype = embed_layer.weight.dtype
    seen_moods = set()
    for r, mid, anc in zip(val_records, val_moods, val_anchors):
        if mid in seen_moods:
            continue
        seen_moods.add(mid)
        lat = r["latent"].float().unsqueeze(0).to(device)
        ac = torch.cat([r["acoustic"].float(), anc.float()], dim=-1).unsqueeze(0).to(device)
        with torch.no_grad():
            aud_e = projector(lat, ac)[0].to(llm_dtype)
            bef_e = embed_layer(torch.tensor(pieces_zh[0], dtype=torch.long, device=device))
            aft_e = embed_layer(torch.tensor(pieces_zh[1], dtype=torch.long, device=device))
            inp_e = torch.cat([bef_e, aud_e, aft_e], dim=0).unsqueeze(0)
            attn = torch.ones((1, inp_e.shape[1]), dtype=torch.long, device=device)
            gen_ids = qwen.generate(
                inputs_embeds=inp_e,
                attention_mask=attn,
                max_new_tokens=96,
                do_sample=True,
                temperature=0.65,
                top_p=0.9,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            txt = tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip()
        print(f"  [GT={MOODS[mid].zh_name:6s}] -> {txt.replace(chr(10), ' | ')}")
        if len(seen_moods) >= 6:
            break


if __name__ == "__main__":
    main()
