"""Evaluate end-to-end Cycle-Consistency Accuracy (Human Text -> Cat Meow -> Back-Translation) and Studio SNR."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path("/Users/apple/.gemini/antigravity/scratch/meow-gpt")
sys.path.insert(0, str(ROOT))

from src.inference import MeowEngine

TEST_CASES = [
    ("food", "乖宝过来吃罐头啦！今天加了个鸡肉冻干！"),
    ("affection", "小可爱快到我怀里来贴贴，呼噜呼噜睡大觉"),
    ("isolation", "屋里还有人吗？怎么把门关上了，快放我进去！"),
    ("brushing", "过来给你梳梳毛，顺便挠挠下巴和耳后"),
    ("hunting", "快看窗外！飞来一只大胖鸽子，快去抓它！"),
    ("yowl", "今天加班写周报好累好委屈啊，好难过"),
    ("warning", "警告你！站住别过来，不许再挠沙发！"),
    ("angry", "气死我了！滚出我的地盘，今天高低跟你干一架！"),
    ("food", "Come here sweetie, time for dinner and tuna treats!"),
    ("affection", "Good night kitty, come cuddle and purr on my lap."),
]


def main():
    t0 = time.time()
    eng = MeowEngine(ROOT)
    rows = []
    top1_hits = 0
    top2_hits = 0
    for idx, (expected_key, text) in enumerate(TEST_CASES):
        res = eng.translate_text_to_meow(
            text=text,
            temperature=0.86,
            cfg_scale=2.4,
            max_seconds=3.0,
            split_clauses=False,
            back_translate=True,
            back_lang="zh",
            seed=1200 + idx,
        )
        cls = res["classification"]
        top1_hit = cls["top_mood"]["key"] == expected_key
        top2_keys = [p["key"] for p in cls["probabilities"][:2]]
        hit = expected_key in top2_keys
        if top1_hit:
            top1_hits += 1
        if hit:
            top2_hits += 1
        back_first = res["qwen_back_translation"].split("\n")[0] if res["qwen_back_translation"] else ""
        row = {
            "expected": expected_key,
            "text": text,
            "top_back_key": cls["top_mood"]["key"],
            "top_back_zh": cls["top_mood"]["zh_name"],
            "top1_hit": top1_hit,
            "top2_hit": hit,
            "cycle_pct": res["cycle_consistency_pct"],
            "snr_db": res["snr_db"],
            "dur_s": res["duration_s"],
            "qwen_back": back_first,
        }
        rows.append(row)
        mark = "TOP1" if top1_hit else ("TOP2" if hit else "MISS")
        print(
            f"[{mark}] exp={expected_key:10s} -> back={cls['top_mood']['key']:10s} "
            f"| cyc={res['cycle_consistency_pct']:5.1f}% | snr={res['snr_db']:5.1f}dB | {res['duration_s']:.2f}s | {back_first[:48]}",
            flush=True,
        )

    avg_cyc = sum(r["cycle_pct"] for r in rows) / len(rows)
    avg_snr = sum(r["snr_db"] for r in rows) / len(rows)
    summary = {
        "n_cases": len(rows),
        "top1_alignment_acc": round(top1_hits / len(rows), 4),
        "top2_alignment_acc": round(top2_hits / len(rows), 4),
        "avg_cycle_consistency_pct": round(avg_cyc, 1),
        "avg_snr_db": round(avg_snr, 1),
        "elapsed_s": round(time.time() - t0, 1),
        "cases": rows,
    }
    (ROOT / "checkpoints" / "cycle_consistency_eval.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(
        f"\nSUMMARY: Top-1={top1_hits}/{len(rows)} ({top1_hits/len(rows)*100:.0f}%) | "
        f"Top-2={top2_hits}/{len(rows)} ({top2_hits/len(rows)*100:.0f}%) | "
        f"Avg Cycle Score={avg_cyc:.1f}% | Avg SNR={avg_snr:.1f} dB"
    )


if __name__ == "__main__":
    main()
