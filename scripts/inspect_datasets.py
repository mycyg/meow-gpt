"""Inspect all downloaded open-source cat vocalization datasets."""

from collections import Counter
from pathlib import Path
import pyarrow.parquet as pq

ROOT = Path("/Users/apple/.gemini/antigravity/scratch/meow-gpt/data/raw")

print("=== 1. Zenodo CatMeows ===")
catmeows_dir = ROOT / "catmeows" / "dataset"
wavs = list(catmeows_dir.glob("*.wav"))
ctx = Counter(p.name.split("_")[0] for p in wavs)
print(f"dataset wavs: {len(wavs)}, contexts: {dict(ctx)}")
other_wavs = list((ROOT / "catmeows" / "other_vocalizations").glob("*.wav"))
seq_wavs = list((ROOT / "catmeows" / "sequences").glob("*.wav"))
print(f"other_vocalizations: {len(other_wavs)}, sequences: {len(seq_wavs)}")

print("\n=== 2. Zenodo CatSound V2 Samples ===")
samples_dir = ROOT / "catsound_samples" / "CAT_SOUND_DB_SAMPLES"
if samples_dir.exists():
    for d in sorted(samples_dir.iterdir()):
        if d.is_dir():
            files = [f for f in d.iterdir() if f.is_file() and not f.name.startswith(".")]
            print(f"  {d.name}: {len(files)}")

print("\n=== 3. HF DynamicSuperb CatSound V2 Parquet ===")
p1 = ROOT / "hf" / "catsound_v2_ds.parquet"
if p1.exists():
    t1 = pq.read_table(p1)
    print("columns:", t1.column_names, "rows:", t1.num_rows)
    for col in t1.column_names:
        if col != "audio":
            vals = t1[col].to_pylist()
            print(f"  {col} sample:", vals[:3])
            if col in ("label", "instruction", "text"):
                print(f"  {col} counts:", Counter(vals).most_common(15))

print("\n=== 4. HF liladhii/cat-meow-sounds Parquet ===")
p2 = ROOT / "hf" / "liladhii_cat_meows.parquet"
if p2.exists():
    t2 = pq.read_table(p2)
    print("columns:", t2.column_names, "rows:", t2.num_rows)
    labels = t2["label"].to_pylist()
    durs = t2["duration_ms"].to_pylist()
    srcs = t2["source_file"].to_pylist()
    print("  label counts:", Counter(labels).most_common(25))
    print(f"  unique source_files: {len(set(srcs))}")
    print(f"  duration_ms min={min(durs)}, median={sorted(durs)[len(durs)//2]}, max={max(durs)}, total_min={sum(durs)/60000:.2f}")
