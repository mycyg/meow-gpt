"""Harvest fresh cat vocalization audio directly from internet videos (YouTube / Bilibili / URLs) via yt-dlp + macOS afconvert.

Automatically slices active cat-vocalization segments (removing silence and low-harmonic background noise).
Usage:
  .venv/bin/python scripts/harvest_video_meows.py --preset
  .venv/bin/python scripts/harvest_video_meows.py --urls "https://www.youtube.com/watch?v=..."
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path("/Users/apple/.gemini/antigravity/scratch/meow-gpt")
sys.path.insert(0, str(ROOT))

from src.audio_utils import TARGET_SR, estimate_f0_contour, load_audio_mono, normalize_audio

OUT_DIR = ROOT / "data" / "raw" / "video_harvest"
YTDLP = ROOT / ".venv" / "bin" / "yt-dlp"

# Targeted queries covering expressive / rare feline vocalizations (no music)
PRESET_QUERIES = [
    ("hunting", "ytsearch3:cat chirping ekekek at birds sound no music"),
    ("affection", "ytsearch3:cat trill chirrup greeting purr sound effect"),
    ("angry", "ytsearch3:angry cat growling hissing sound real"),
    ("food", "ytsearch3:hungry cat meowing loudly for food"),
    ("yowl", "ytsearch3:cat yowling howling sound real"),
]


def extract_clean_cat_segments(
    wav: np.ndarray,
    sr: int = TARGET_SR,
    min_dur: float = 0.45,
    max_dur: float = 3.4,
    max_segments: int = 25,
) -> list[np.ndarray]:
    """Slice active vocalization regions from a raw video track and filter out dead silence / flat noise."""
    frame = int(sr * 0.04)
    hop = int(sr * 0.02)
    if len(wav) < frame * 4:
        return []

    n_frames = 1 + (len(wav) - frame) // hop
    rms = np.array([
        np.sqrt(np.mean(wav[i * hop : i * hop + frame] ** 2) + 1e-12)
        for i in range(n_frames)
    ])
    med = float(np.median(rms))
    peak = float(np.percentile(rms, 98))
    if peak < 0.015:
        return []

    thresh = max(med * 2.2, peak * 0.16, 0.012)
    active = rms >= thresh

    # Merge tiny gaps (< 0.28s) and collect active spans
    gap_frames = int(0.28 / 0.02)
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

    segments = []
    pad = int(0.08 * sr)
    for s_f, e_f in spans:
        s_idx = max(0, s_f * hop - pad)
        e_idx = min(len(wav), e_f * hop + frame + pad)
        seg = wav[s_idx:e_idx]
        dur = len(seg) / sr
        if dur < min_dur:
            continue
        if dur > max_dur:
            seg = seg[: int(max_dur * sr)]

        # Acoustic cleanliness check: require either clear feline F0 harmonics OR high-freq hiss/purr dynamics
        f0s = estimate_f0_contour(seg, sr, fmin=140.0, fmax=1700.0)
        seg_rms = float(np.sqrt(np.mean(seg ** 2) + 1e-12))
        if seg_rms < 0.015:
            continue
        # Reject constant flat background hum/music (very low energy dynamic range)
        sub = np.array_split(seg, 8)
        sub_rms = np.array([np.sqrt(np.mean(c ** 2) + 1e-12) for c in sub])
        dyn = float(sub_rms.max() / (sub_rms.min() + 1e-6))
        if len(f0s) < 2 and dyn < 1.8:
            continue

        segments.append(normalize_audio(seg))
        if len(segments) >= max_segments:
            break
    return segments


def download_and_slice(target: str, mood_hint: str, max_video_dur: int = 180) -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    saved = 0
    with tempfile.TemporaryDirectory() as td:
        out_tmpl = str(Path(td) / "%(id)s.%(ext)s")
        cmd = [
            str(YTDLP),
            "--no-playlist",
            "--ignore-errors",
            "--no-warnings",
            "--match-filter", f"duration <= {max_video_dur}",
            "-f", "bestaudio[ext=m4a]/bestaudio[ext=mp4]/bestaudio",
            "-o", out_tmpl,
            target,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        files = [p for p in Path(td).iterdir() if p.is_file() and not p.name.endswith(".part")]
        if not files:
            print(f"  [video] No audio downloaded for {target}: {res.stderr.strip()[:160]}", flush=True)
            return 0

        for f in sorted(files):
            wav_path = Path(td) / f"{f.stem}.wav"
            conv = subprocess.run(
                ["afconvert", "-f", "WAVE", "-d", f"LEI16@{TARGET_SR}", "-c", "1", str(f), str(wav_path)],
                capture_output=True,
                text=True,
            )
            if conv.returncode != 0 or not wav_path.exists():
                print(f"  [video] afconvert skipped {f.name} (unsupported codec without ffmpeg)", flush=True)
                continue
            wav, sr = load_audio_mono(wav_path, TARGET_SR)
            segs = extract_clean_cat_segments(wav, sr)
            for idx, seg in enumerate(segs):
                dest = OUT_DIR / f"vid_{mood_hint}_{f.stem}_{idx:02d}.wav"
                sf.write(dest, seg, TARGET_SR, subtype="PCM_16")
                saved += 1
            print(f"  [video] {f.stem} ({len(wav)/sr:.1f}s) -> extracted {len(segs)} clean cat segments", flush=True)
    return saved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", action="store_true", help="Search and harvest preset cat vocalization videos")
    parser.add_argument("--urls", nargs="*", default=[], help="Explicit video URLs to harvest")
    parser.add_argument("--mood", default="uncond", help="Optional mood hint for --urls")
    args = parser.parse_args()

    total = 0
    if args.preset:
        for mood_hint, query in PRESET_QUERIES:
            print(f"\nHarvesting preset [{mood_hint}]: {query}", flush=True)
            total += download_and_slice(query, mood_hint)
    for url in args.urls:
        print(f"\nHarvesting URL: {url}", flush=True)
        total += download_and_slice(url, args.mood)

    manifest = sorted(p.name for p in OUT_DIR.glob("*.wav")) if OUT_DIR.exists() else []
    if OUT_DIR.exists():
        (OUT_DIR / "harvest_summary.json").write_text(json.dumps({"total_wavs": len(manifest)}, indent=2))
    print(f"\nVideo harvest finished! Newly saved: {total}, total in {OUT_DIR}: {len(manifest)}")


if __name__ == "__main__":
    main()
