"""Build v2 large-scale multi-source cat vocalization corpus (7 internet & video sources) and extract EnCodec tokens.

Sources integrated:
  1. CatMeows (Zenodo 4008297) - studio/home labeled contexts (food / brushing / isolation)
  2. CatSound V2 (Zenodo 4724180) - 10-emotion labeled samples
  3. cat-meow-sounds (HF, deduplicated) - diverse cat vocalizations
  4. ESC-50 (GitHub) - 40 studio-grade feline clips
  5. Meow-10K Audios (HF, Freesound + curated) - 1,241 long studio cat recordings (~3.5h)
  6. Meow-10K YouTube Video Tracks (HF) - 600 vocalization-tagged YouTube cat clips (auto purity-filtered)
  7. Live Video Harvest (yt-dlp + afconvert) - freshly harvested YouTube cat clips (auto purity-filtered)
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch

ROOT = Path("/Users/apple/.gemini/antigravity/scratch/meow-gpt")
sys.path.insert(0, str(ROOT))

from src.audio_utils import (
    TARGET_SR,
    augment_waveform,
    estimate_f0_contour,
    extract_acoustic_profile,
    load_audio_mono,
    normalize_audio,
    trim_silence,
)
from src.codec import MeowCodec
from src.model_classifier import CatMoodClassifier, ClassifierConfig
from src.taxonomy import (
    CATMEOWS_PREFIX_MAP,
    CATSOUND_V2_MAP,
    MOOD_BY_KEY,
    MOODS,
)

RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
DEMO_DIR = ROOT / "data" / "demo_samples"
CKPT_DIR = ROOT / "checkpoints"

MAX_UTTERANCE_S = 3.4
MIN_UTTERANCE_S = 0.28


def split_active_segments(
    wav: np.ndarray,
    sr: int = TARGET_SR,
    max_segs: int = 3,
    min_dur: float = MIN_UTTERANCE_S,
    max_dur: float = MAX_UTTERANCE_S,
) -> list[np.ndarray]:
    """Extract up to `max_segs` active vocalization utterances from a short or long recording."""
    wav = trim_silence(wav, sr, top_db=30.0, pad_ms=70.0)
    dur = len(wav) / sr
    if dur < min_dur:
        return []
    if dur <= max_dur:
        if float(np.sqrt(np.mean(wav ** 2))) < 0.008:
            return []
        return [wav]

    # Energy-based active utterance segmentation for 5-15s recordings
    frame = int(sr * 0.04)
    hop = int(sr * 0.02)
    n_frames = max(1, 1 + (len(wav) - frame) // hop)
    rms = np.array([
        np.sqrt(np.mean(wav[i * hop : i * hop + frame] ** 2) + 1e-12)
        for i in range(n_frames)
    ])
    med = float(np.median(rms))
    peak = float(np.percentile(rms, 98))
    if peak < 0.012:
        return []

    thresh = max(med * 1.45, peak * 0.16, 0.010)
    active = rms >= thresh

    gap_frames = int(0.32 / 0.02)
    spans = []
    in_seg = False
    start = 0
    quiet = 0
    for i, a in enumerate(active):
        if a:
            if not in_seg:
                start = i
                in_seg = True
            quiet = 0
        elif in_seg:
            quiet += 1
            if quiet >= gap_frames:
                spans.append((start, i - quiet))
                in_seg = False
    if in_seg:
        spans.append((start, len(active) - 1))

    segs = []
    pad = int(0.07 * sr)
    for s_f, e_f in spans:
        s_idx = max(0, s_f * hop - pad)
        e_idx = min(len(wav), e_f * hop + frame + pad)
        chunk = wav[s_idx:e_idx]
        if len(chunk) < int(min_dur * sr):
            continue
        # If a continuous purr/yowl span is > max_dur, carve up to 2 windows from it
        if len(chunk) > int(max_dur * sr):
            step_s = int((max_dur - 0.3) * sr)
            for off in range(0, min(len(chunk) - int(min_dur * sr), step_s * 2), step_s):
                sub = chunk[off : off + int(max_dur * sr)]
                if len(sub) >= int(min_dur * sr) and float(np.sqrt(np.mean(sub ** 2))) > 0.010:
                    segs.append(sub)
                    if len(segs) >= max_segs:
                        break
        else:
            if float(np.sqrt(np.mean(chunk ** 2))) > 0.010:
                segs.append(chunk)
        if len(segs) >= max_segs:
            break

    if not segs:
        # Fallback: split cleanly into 2 chunks
        mid = len(wav) // 2
        for c in (wav[: int(max_dur * sr)], wav[mid : mid + int(max_dur * sr)]):
            c = trim_silence(c, sr, top_db=30.0)
            if len(c) >= int(min_dur * sr) and float(np.sqrt(np.mean(c ** 2))) > 0.010:
                segs.append(c)
    return segs[:max_segs]


def is_clean_video_cat_clip(wav: np.ndarray, sr: int = TARGET_SR) -> bool:
    """Reject noisy outdoor wind / flat BGM / human chatter from raw YouTube video tracks."""
    rms = float(np.sqrt(np.mean(wav ** 2) + 1e-12))
    if rms < 0.015 or len(wav) < int(0.40 * sr):
        return False
    prof = extract_acoustic_profile(wav, sr)
    # Reject flat white-noise/wind (high spectral flatness + no F0)
    if prof["pitch_hz"] < 100.0 and prof["low_ratio"] < 0.35 and prof["high_ratio"] < 0.40:
        return False
    # Reject likely adult male human monologue (sustained narrow F0 around 100-185Hz with low centroid)
    if 95.0 <= prof["pitch_hz"] <= 195.0 and prof["centroid_hz"] < 900.0 and prof["low_ratio"] < 0.55:
        return False
    # Require clear feline vocalization harmonics or strong low-freq purr / high-freq hiss
    f0s = estimate_f0_contour(wav, sr, fmin=220.0, fmax=1650.0)
    if len(f0s) >= 4:
        return True
    if prof["low_ratio"] >= 0.42:  # strong closeup purr / growl
        return True
    if prof["high_ratio"] >= 0.38 and prof["centroid_hz"] >= 1800.0:  # crisp hiss / chirp
        return True
    return False


def load_catmeows() -> list[dict]:
    items = []
    base = RAW_DIR / "catmeows"
    for sub, is_seq in [("dataset", False), ("other_vocalizations", False), ("sequences", True)]:
        folder = base / sub
        if not folder.exists():
            continue
        for p in sorted(folder.glob("*.wav")):
            parts = p.stem.split("_")
            prefix = parts[0]
            mood_key = CATMEOWS_PREFIX_MAP.get(prefix)
            if not mood_key:
                continue
            cat_id = parts[1] if len(parts) > 1 else "UNK"
            seq_num = parts[-1] if len(parts) > 2 else "0"
            wav, sr = load_audio_mono(p, TARGET_SR)
            segs = (
                split_active_segments(wav, sr, max_segs=3)
                if is_seq
                else [trim_silence(wav, sr, top_db=32.0)[: int(MAX_UTTERANCE_S * sr)]]
            )
            for seg_i, seg in enumerate(segs):
                if len(seg) < int(MIN_UTTERANCE_S * sr):
                    continue
                items.append({
                    "uid": f"catmeows_{sub}_{p.stem}_{seg_i}",
                    "source": "CatMeows (Zenodo 4008297)",
                    "mood_key": mood_key,
                    "mood_id": MOOD_BY_KEY[mood_key].id,
                    "is_gold_label": True,
                    "group_key": f"cm_{prefix}_{cat_id}_{seq_num[:1]}",
                    "order_key": f"{seq_num}_{seg_i}",
                    "wav": normalize_audio(seg),
                })
    return items


def load_catsound_v2() -> list[dict]:
    items = []
    base = RAW_DIR / "catsound_samples" / "CAT_SOUND_DB_SAMPLES"
    if not base.exists():
        return items
    for cls_dir in sorted(base.iterdir()):
        if not cls_dir.is_dir():
            continue
        mood_key = CATSOUND_V2_MAP.get(cls_dir.name.lower())
        if not mood_key:
            continue
        for p in sorted(cls_dir.glob("*.wav")):
            wav, sr = load_audio_mono(p, TARGET_SR)
            segs = split_active_segments(wav, sr, max_segs=2)
            for seg_i, seg in enumerate(segs):
                items.append({
                    "uid": f"catsound_{cls_dir.name}_{p.stem}_{seg_i}",
                    "source": "CatSound V2 (Zenodo 4724180)",
                    "mood_key": mood_key,
                    "mood_id": MOOD_BY_KEY[mood_key].id,
                    "is_gold_label": True,
                    "group_key": f"cs_{cls_dir.name}_{p.stem}",
                    "order_key": str(seg_i),
                    "wav": normalize_audio(seg),
                })
    return items


def load_liladhii_dedup() -> list[dict]:
    pq_path = RAW_DIR / "hf" / "liladhii_cat_meows.parquet"
    if not pq_path.exists():
        return []
    table = pq.read_table(pq_path)
    fps = []
    unique_rows = []
    for i in range(table.num_rows):
        b = table["audio"][i].as_py()["bytes"]
        wav, _ = load_audio_mono(b, TARGET_SR)
        if float(np.sqrt(np.mean(wav ** 2))) < 0.008:
            continue
        chunks = np.array_split(wav, 20)
        env = np.array([np.sqrt(np.mean(c ** 2) + 1e-12) for c in chunks], dtype=np.float32)
        env = env / (np.linalg.norm(env) + 1e-8)
        if fps and float(np.dot(np.stack(fps), env).max()) >= 0.992:
            continue
        fps.append(env)
        unique_rows.append((i, wav))

    items = []
    for row_i, wav in unique_rows:
        segs = split_active_segments(wav, TARGET_SR, max_segs=2)
        for seg_i, seg in enumerate(segs):
            items.append({
                "uid": f"liladhii_{row_i:04d}_{seg_i}",
                "source": "cat-meow-sounds (HF deduped)",
                "mood_key": None,
                "mood_id": -1,
                "is_gold_label": False,
                "group_key": f"lila_{row_i:04d}",
                "order_key": str(seg_i),
                "wav": normalize_audio(seg),
            })
    return items


def load_esc50_cats() -> list[dict]:
    folder = RAW_DIR / "esc50_cat"
    if not folder.exists():
        return []
    items = []
    for p in sorted(folder.glob("*.wav")):
        wav, sr = load_audio_mono(p, TARGET_SR)
        segs = split_active_segments(wav, sr, max_segs=2)
        for seg_i, seg in enumerate(segs):
            items.append({
                "uid": f"esc50_{p.stem}_{seg_i}",
                "source": "ESC-50 Cats (GitHub)",
                "mood_key": None,
                "mood_id": -1,
                "is_gold_label": False,
                "group_key": f"esc50_{p.stem}",
                "order_key": str(seg_i),
                "wav": normalize_audio(seg),
            })
    return items


def load_meow10k_audios() -> list[dict]:
    folder = RAW_DIR / "meow10k_audios"
    if not folder.exists():
        return []
    # Map strong behavioral intentions from meowOmni1_train.json where directly informative
    intent_lookup = {}
    meta_path = RAW_DIR / "hf" / "meowOmni1_train.json"
    if meta_path.exists():
        for row in json.loads(meta_path.read_text()):
            ap = row.get("audio_path", "")
            if ap:
                intent_lookup[Path(ap).name] = row.get("intention", "")

    intent_to_mood = {
        "active_purring": "affection",
        "maintenance_purring": "affection",
        "active_playfight.fighting": "angry",
    }

    items = []
    for p in sorted(folder.glob("*.wav")):
        try:
            wav, sr = load_audio_mono(p, TARGET_SR)
        except Exception:
            continue
        segs = split_active_segments(wav, sr, max_segs=3)
        intent = intent_lookup.get(p.name, "")
        mapped_mood = intent_to_mood.get(intent)
        for seg_i, seg in enumerate(segs):
            items.append({
                "uid": f"m10k_aud_{p.stem}_{seg_i}",
                "source": "Meow-10K Freesound+Curated (HF)",
                "mood_key": mapped_mood,
                "mood_id": MOOD_BY_KEY[mapped_mood].id if mapped_mood else -1,
                "is_gold_label": False,  # keep val set strictly CatMeows + CatSound V2
                "group_key": f"m10k_{p.stem}",
                "order_key": str(seg_i),
                "wav": normalize_audio(seg),
            })
    return items


def load_meow10k_youtube() -> list[dict]:
    folder = RAW_DIR / "meow10k_youtube"
    if not folder.exists():
        return []
    imap_path = folder / "intent_map.json"
    intent_lookup = json.loads(imap_path.read_text()) if imap_path.exists() else {}
    intent_to_mood = {
        "active_purring": "affection",
        "maintenance_purring": "affection",
        "active_playfight.fighting": "angry",
    }

    items = []
    kept, dropped = 0, 0
    for p in sorted(folder.glob("*.wav")):
        try:
            wav, sr = load_audio_mono(p, TARGET_SR)
        except Exception:
            continue
        segs = split_active_segments(wav, sr, max_segs=2)
        intent = intent_lookup.get(p.name, "")
        mapped_mood = intent_to_mood.get(intent)
        for seg_i, seg in enumerate(segs):
            if not is_clean_video_cat_clip(seg, sr):
                dropped += 1
                continue
            kept += 1
            items.append({
                "uid": f"m10k_yt_{p.stem}_{seg_i}",
                "source": "Meow-10K YouTube Video Tracks",
                "mood_key": mapped_mood,
                "mood_id": MOOD_BY_KEY[mapped_mood].id if mapped_mood else -1,
                "is_gold_label": False,
                "group_key": f"m10kyt_{p.stem}",
                "order_key": str(seg_i),
                "wav": normalize_audio(seg),
            })
    print(f"   Meow-10K YouTube purity filter: kept={kept}, filtered_noisy={dropped}")
    return items


def load_video_harvest() -> list[dict]:
    folder = RAW_DIR / "video_harvest"
    if not folder.exists():
        return []
    items = []
    kept, dropped = 0, 0
    for p in sorted(folder.glob("*.wav")):
        try:
            wav, sr = load_audio_mono(p, TARGET_SR)
        except Exception:
            continue
        if not is_clean_video_cat_clip(wav, sr):
            dropped += 1
            continue
        kept += 1
        # vid_{mood_hint}_{vidid}_{idx}.wav
        parts = p.stem.split("_")
        hint = parts[1] if len(parts) >= 4 and parts[1] in MOOD_BY_KEY else None
        items.append({
            "uid": f"vidharv_{p.stem}",
            "source": "Live YouTube Harvest (yt-dlp)",
            "mood_key": hint,
            "mood_id": MOOD_BY_KEY[hint].id if hint else -1,
            "is_gold_label": False,
            "group_key": f"vh_{parts[2] if len(parts) >= 3 else p.stem}",
            "order_key": parts[-1],
            "wav": normalize_audio(wav),
        })
    print(f"   Live YouTube Harvest purity filter: kept={kept}, filtered_noisy={dropped}")
    return items


def assign_splits(gold_items: list[dict], seed: int = 42) -> None:
    """Stratified train/val split strictly on gold-labeled clips (CatMeows + CatSound V2)."""
    rng = np.random.default_rng(seed)
    by_mood: dict[int, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for item in gold_items:
        base_clip = item["uid"].rsplit("_", 1)[0]
        by_mood[item["mood_id"]][base_clip].append(item)

    for mood_id, clip_map in by_mood.items():
        clip_keys = list(clip_map.keys())
        rng.shuffle(clip_keys)
        n_val = max(1, int(round(len(clip_keys) * 0.16)))
        if len(clip_keys) >= 8:
            n_val = max(2, n_val)
        val_set = set(clip_keys[:n_val])
        for k, grp in clip_map.items():
            split = "val" if k in val_set else "train"
            for it in grp:
                it["split"] = split


def main():
    t0 = time.time()
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    DEMO_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Loading all 7 internet & video cat audio sources...")
    cm_items = load_catmeows()
    cs_items = load_catsound_v2()
    lila_items = load_liladhii_dedup()
    esc_items = load_esc50_cats()
    m10k_aud_items = load_meow10k_audios()
    m10k_yt_items = load_meow10k_youtube()
    vh_items = load_video_harvest()

    print(f"   CatMeows:                 {len(cm_items)}")
    print(f"   CatSound V2:              {len(cs_items)}")
    print(f"   Liladhii (deduped):       {len(lila_items)}")
    print(f"   ESC-50 Cats:              {len(esc_items)}")
    print(f"   Meow-10K Freesound+Cur:   {len(m10k_aud_items)}")
    print(f"   Meow-10K YouTube (clean): {len(m10k_yt_items)}")
    print(f"   Live YT Harvest (clean):  {len(vh_items)}")

    gold_items = cm_items + cs_items
    assign_splits(gold_items, seed=42)

    extra_items = lila_items + esc_items + m10k_aud_items + m10k_yt_items + vh_items
    for it in extra_items:
        it["split"] = "unlabeled"

    # Export clean held-out real cat demo samples for Web UI
    print("2. Exporting real cat demo samples for Web UI...")
    demo_manifest = []
    by_mood_val = defaultdict(list)
    by_mood_all = defaultdict(list)
    for it in gold_items:
        by_mood_all[it["mood_key"]].append(it)
        if it["split"] == "val":
            by_mood_val[it["mood_key"]].append(it)

    for m in MOODS:
        cands = by_mood_val[m.key] if by_mood_val[m.key] else by_mood_all[m.key]
        cands = sorted(cands, key=lambda x: abs(len(x["wav"]) / TARGET_SR - 1.4))
        for idx, it in enumerate(cands[:2]):
            fname = f"demo_{m.key}_{idx + 1}.wav"
            sf.write(DEMO_DIR / fname, it["wav"], TARGET_SR, subtype="PCM_16")
            demo_manifest.append({
                "id": f"{m.key}_{idx + 1}",
                "filename": fname,
                "mood_key": m.key,
                "mood_zh": m.zh_name,
                "emoji": m.emoji,
                "source": it["source"],
                "split": it["split"],
                "duration_s": round(len(it["wav"]) / TARGET_SR, 2),
                "label": f"{m.emoji} {m.zh_name} · 真猫样本 #{idx + 1}",
            })
    (DEMO_DIR / "manifest.json").write_text(json.dumps(demo_manifest, ensure_ascii=False, indent=2))

    print("3. Loading EnCodec 24kHz (4 codebooks @ 75 Hz) on Apple Silicon MPS...")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    codec = MeowCodec(bandwidth=3.0, device=device)

    all_raw = gold_items + extra_items
    records = []
    mood_counts_raw = Counter()
    source_counts = Counter()
    total_raw_sec = 0.0
    total_aug_sec = 0.0
    total_frames = 0

    def encode_and_append(item: dict, wav: np.ndarray, aug_tag: str):
        nonlocal total_frames, total_aug_sec
        codes, latent = codec.encode(wav)
        prof = extract_acoustic_profile(wav, TARGET_SR)
        dur = len(wav) / TARGET_SR
        total_frames += codes.shape[1]
        if aug_tag != "orig":
            total_aug_sec += dur
        records.append({
            "uid": f"{item['uid']}__{aug_tag}",
            "base_uid": item["uid"],
            "source": item["source"],
            "mood_id": item["mood_id"],
            "mood_key": item["mood_key"],
            "is_gold_label": item["is_gold_label"],
            "split": item["split"],
            "aug": aug_tag,
            "is_aug": aug_tag != "orig",
            "group_key": item["group_key"],
            "order_key": item["order_key"],
            "duration_s": round(dur, 3),
            "codes": torch.from_numpy(codes),
            "latent": torch.from_numpy(latent.astype(np.float16)),
            "acoustic": torch.from_numpy(prof["vector"]),
        })

    print(f"4. Extracting EnCodec tokens + acoustic features for {len(all_raw)} raw segments (+ targeted augmentation)...")
    for idx, it in enumerate(all_raw):
        wav = it["wav"]
        total_raw_sec += len(wav) / TARGET_SR
        source_counts[it["source"]] += 1
        if it["mood_key"] is not None:
            mood_counts_raw[it["mood_key"]] += 1
        encode_and_append(it, wav, "orig")

        # Augment ONLY gold training clips (unlabeled pool is already huge & organically diverse!)
        if it["split"] == "train":
            if it["source"].startswith("CatSound V2"):
                aug_specs = [
                    ("p-2.5", -2.5, -1.0, 0.001),
                    ("p-1.5", -1.5,  0.5, 0.001),
                    ("p-0.7", -0.7, -0.5, 0.002),
                    ("p+0.7",  0.7,  0.5, 0.002),
                    ("p+1.5",  1.5, -0.5, 0.001),
                    ("p+2.5",  2.5,  0.5, 0.001),
                ]
            else:
                aug_specs = [
                    ("p-1.8", -1.8, -0.5, 0.001),
                    ("p+1.8",  1.8,  0.5, 0.001),
                ]
            for tag, semi, gdb, nstd in aug_specs:
                w_aug = augment_waveform(wav, TARGET_SR, semitones=semi, gain_db=gdb, noise_std=nstd)
                encode_and_append(it, w_aug, tag)
        elif it["source"] == "Live YouTube Harvest (yt-dlp)" and it["mood_key"] == "hunting":
            # Extra pitch shift on rare hunting/ekekek clips
            for tag, semi in [("p-1.2", -1.2), ("p+1.2", 1.2)]:
                encode_and_append(it, augment_waveform(wav, TARGET_SR, semitones=semi), tag)

        if (idx + 1) % 300 == 0 or (idx + 1) == len(all_raw):
            print(f"   processed {idx + 1}/{len(all_raw)} raw clips -> {len(records)} total records ({time.time() - t0:.1f}s)", flush=True)

    # Natural sequential pairs (same recording / cat session, matching aug tag)
    grouped = defaultdict(list)
    for rec_idx, r in enumerate(records):
        if r["split"] != "val":
            grouped[(r["group_key"], r["aug"])].append((r["order_key"], rec_idx))

    natural_pairs = []
    for _, lst in grouped.items():
        if len(lst) < 2:
            continue
        lst.sort(key=lambda x: x[0])
        for a, b in zip(lst[:-1], lst[1:]):
            natural_pairs.append((a[1], b[1]))

    print(f"5. Discovered {len(natural_pairs)} natural sequential (meow_A -> meow_B) pairs!")

    torch.save({
        "records": records,
        "natural_pairs": natural_pairs,
        "sample_rate": TARGET_SR,
        "n_codebooks": 4,
    }, PROC_DIR / "meow_corpus.pt")

    split_counts = Counter(r["split"] for r in records if not r["is_aug"])
    stats = {
        "corpus_version": "v2 (7 Internet & Video Sources)",
        "raw_total_clips": len(all_raw),
        "raw_labeled_clips": len(gold_items),
        "raw_unlabeled_dedup_clips": len(extra_items),
        "total_records_with_aug": len(records),
        "raw_split_counts": dict(split_counts),
        "mood_counts_raw": dict(mood_counts_raw),
        "raw_duration_minutes": round(total_raw_sec / 60.0, 2),
        "total_duration_minutes_with_aug": round((total_raw_sec + total_aug_sec) / 60.0, 2),
        "total_encodec_frames": int(total_frames),
        "total_rvq_tokens": int(total_frames * 4),
        "natural_dialogue_pairs": len(natural_pairs),
        "sources": dict(source_counts),
    }
    (PROC_DIR / "dataset_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2))
    print("\nDone! v2 Corpus summary:")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
