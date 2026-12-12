"""Download large-scale, deduplicated internet cat vocalizations from Meow-10K (Freesound + YouTube) and ESC-50."""

from __future__ import annotations

import csv
import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from huggingface_hub import HfApi

ROOT = Path("/Users/apple/.gemini/antigravity/scratch/meow-gpt")
OUT_MEOW10K_AUD = ROOT / "data" / "raw" / "meow10k_audios"
OUT_MEOW10K_YT = ROOT / "data" / "raw" / "meow10k_youtube"
OUT_ESC50 = ROOT / "data" / "raw" / "esc50_cat"
META_PATH = ROOT / "data" / "raw" / "hf" / "meowOmni1_train.json"


def download_one(url: str, dest: Path, session: requests.Session) -> tuple[bool, str]:
    if dest.exists() and dest.stat().st_size > 1000:
        return True, "cached"
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            r = session.get(url, timeout=30)
            if r.ok and len(r.content) > 500:
                tmp = dest.with_suffix(".tmp")
                tmp.write_bytes(r.content)
                tmp.rename(dest)
                return True, "ok"
        except Exception:
            time.sleep(0.6 * (attempt + 1))
    return False, f"fail:{dest.name}"


def download_batch(jobs: list[tuple[str, Path]], label: str, workers: int = 12) -> int:
    t0 = time.time()
    ok_count = 0
    cached_count = 0
    fail_count = 0
    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=workers * 2, pool_maxsize=workers * 2)
    session.mount("https://", adapter)

    print(f"[{label}] Downloading {len(jobs)} files ({workers} workers)...", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(download_one, url, dest, session) for url, dest in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            ok, msg = fut.result()
            if ok:
                ok_count += 1
                if msg == "cached":
                    cached_count += 1
            else:
                fail_count += 1
            if i % 150 == 0 or i == len(jobs):
                print(
                    f"  [{label}] {i}/{len(jobs)} done (ok={ok_count}, cached={cached_count}, fail={fail_count}, {time.time()-t0:.1f}s)",
                    flush=True,
                )
    return ok_count


def fetch_esc50_cats() -> int:
    """Download the 40 clean 'cat' WAV files directly from ESC-50 GitHub repository."""
    OUT_ESC50.mkdir(parents=True, exist_ok=True)
    meta_url = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/meta/esc50.csv"
    r = requests.get(meta_url, timeout=20)
    if not r.ok:
        print(f"[ESC-50] Failed to fetch metadata: HTTP {r.status_code}")
        return 0
    rows = list(csv.DictReader(io.StringIO(r.text)))
    cat_files = [row["filename"] for row in rows if row.get("category") == "cat"]
    jobs = [
        (
            f"https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/{fn}",
            OUT_ESC50 / fn,
        )
        for fn in cat_files
    ]
    return download_batch(jobs, "ESC-50 cats", workers=8)


def fetch_meow10k(max_yt: int = 600) -> tuple[int, int]:
    """Download all 1,241 Meow-10K Freesound/curated WAVs + top vocalization-tagged YouTube audio tracks."""
    api = HfApi()
    base_url = "https://huggingface.co/datasets/smgjch/meow-10k/resolve/main"

    # 1. All 1,241 studio/Freesound WAVs in audios/
    aud_files = list(api.list_repo_tree("smgjch/meow-10k", path_in_repo="audios", repo_type="dataset", recursive=False))
    aud_paths = sorted(f.path for f in aud_files if getattr(f, "path", "").endswith(".wav"))
    aud_jobs = [(f"{base_url}/{p}", OUT_MEOW10K_AUD / Path(p).name) for p in aud_paths]
    n_aud = download_batch(aud_jobs, "Meow-10K audios (Freesound+Curated)", workers=12)

    # 2. Curated vocalization-rich YouTube clips from videos_with_audios/audios/
    yt_meta = {}
    if META_PATH.exists():
        data = json.loads(META_PATH.read_text())
        priority_intents = {
            "active_mewing": 1,
            "active_vocalizing": 1,
            "active_purring": 2,
            "maintenance_purring": 2,
            "active_playfight.fighting": 2,
            "active_waiting": 3,
            "active_playfight.playing": 3,
            "maintenance_nutrition.eating": 4,
            "active_watching": 5,
        }
        voc_kws = ("meow", "purr", "chirp", "hiss", "growl", "vocal", "cry", "yowl", "mew")
        cands = []
        seen = set()
        for x in data:
            ap = x.get("audio_path", "")
            if not ap.startswith("./data/videos_with_audios/audios/"):
                continue
            rel = ap.replace("./data/", "")
            if rel in seen:
                continue
            intent = x.get("intention", "")
            txt = " ".join(c.get("content", "") for c in x.get("conversations", [])).lower()
            prio = priority_intents.get(intent, 9)
            if prio <= 5 or any(k in txt for k in voc_kws):
                seen.add(rel)
                cands.append((prio, rel, intent))
                yt_meta[Path(rel).name] = intent
        cands.sort(key=lambda z: (z[0], z[1]))
        selected_yt = [rel for _, rel, _ in cands[:max_yt]]
    else:
        yt_files = list(api.list_repo_tree("smgjch/meow-10k", path_in_repo="videos_with_audios/audios", repo_type="dataset", recursive=False))
        selected_yt = sorted(f.path for f in yt_files if getattr(f, "path", "").endswith(".wav"))[:max_yt]

    OUT_MEOW10K_YT.mkdir(parents=True, exist_ok=True)
    (OUT_MEOW10K_YT / "intent_map.json").write_text(json.dumps(yt_meta, ensure_ascii=False, indent=2))
    yt_jobs = [(f"{base_url}/{p}", OUT_MEOW10K_YT / Path(p).name) for p in selected_yt]
    n_yt = download_batch(yt_jobs, f"Meow-10K YouTube vocalizations (top {len(selected_yt)})", workers=12)
    return n_aud, n_yt


def main():
    max_yt = int(sys.argv[1]) if len(sys.argv) > 1 else 600
    t0 = time.time()
    n_esc = fetch_esc50_cats()
    n_aud, n_yt = fetch_meow10k(max_yt=max_yt)
    print(f"\nAll internet downloads complete in {time.time()-t0:.1f}s: ESC-50={n_esc}, Meow10K_audios={n_aud}, Meow10K_YT={n_yt}")


if __name__ == "__main__":
    main()
