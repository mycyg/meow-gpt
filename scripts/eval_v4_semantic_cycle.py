"""Comprehensive v4 Benchmark: 32-Intent Original-Meaning Recovery + Hard Negation/Sarcasm + Long Multi-Clause Dialogue!"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path("/Users/apple/.gemini/antigravity/scratch/meow-gpt")
sys.path.insert(0, str(ROOT))

from src.audio_utils import TARGET_SR
from src.inference import MeowEngine
from src.taxonomy import INTENT_BY_KEY

HARD_CASES = [
    ("warn_knock", "今天别想吃罐头了！刚才谁把桌上的花盆推下去的？"),
    ("food_meal", "主子您老人家大驾光临，奴才这就给您开米其林三星晚宴"),
    ("food_treat", "乖宝表现太棒了，奖励你三颗冻干鸡肉小零食和猫条！"),
    ("hunt_bird", "窗台外面落了只小麻雀，一直在玻璃前蹦跶，快别睡了"),
    ("iso_miss", "这几天出差没法回家陪你，你一个人在屋里肯定无聊坏了吧"),
    ("warn_furniture", "Don't you dare touch my keyboard again or no tuna treats tonight!"),
    ("aff_sleep", "外面下暴雨好冷，快钻进被窝里，咱俩贴一块取暖睡大觉"),
    ("groom_brush", "掉毛季满屋子飘猫毛，老实坐好让我给你打理打理这身皮大衣"),
    ("iso_door", "门怎么关着呢？不管进不进去，你先给我把门打开！"),
    ("yowl_tired", "今天加班写周报工作好累好崩溃，压力好大叹口气"),
]

LONG_TWIST_DIALOGUE = (
    "本来今天下班想给你开个豪华金枪鱼大罐头的，"
    "结果一进门发现你把沙发抓了个大洞！"
    "站住不许跑！"
    "看你委屈巴巴躲在角落里，唉算了，"
    "过来让我抱抱蹭蹭吧。"
)


def main():
    t0 = time.time()
    eng = MeowEngine(ROOT, meowgpt_ckpt_name="meowgpt_v4_semantic.pt")
    out_dir = ROOT / "data" / "generated_eval_v4"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    nlu_hits = 0
    mood_top1, mood_top2 = 0, 0
    intent_top1, intent_top2 = 0, 0

    print("=== Part 1: 10 Hard / Negated / Implicit / Bilingual 32-Intent Original-Meaning Round-Trip ===", flush=True)
    for idx, (exp_ik, txt) in enumerate(HARD_CASES):
        exp_it = INTENT_BY_KEY[exp_ik]
        res = eng.translate_text_to_meow(
            text=txt,
            split_clauses=False,
            back_translate=True,
            back_lang="zh",
            reset_memory=True,
            seed=3200 + idx,
        )
        cls = res["classification"]
        cl0 = res["clauses"][0]
        nlu_ok = cl0["target_intent_key"] == exp_ik
        nlu_hits += int(nlu_ok)

        m_top2 = [p["id"] for p in cls["probabilities"][:2]]
        i_top2 = [p["id"] for p in cls["top_intents"][:2]]
        m1 = cls["top_mood"]["id"] == exp_it.mood_id
        m2 = exp_it.mood_id in m_top2
        i1 = cls["top_intent"]["id"] == exp_it.id
        i2 = exp_it.id in i_top2
        mood_top1 += int(m1)
        mood_top2 += int(m2)
        intent_top1 += int(i1)
        intent_top2 += int(i2)

        first_back = res["qwen_back_translation"].splitlines()[0] if res["qwen_back_translation"] else ""
        rows.append({
            "expected_intent": exp_ik,
            "nlu_intent": cl0["target_intent_key"],
            "nlu_ok": nlu_ok,
            "back_intent": cls["top_intent"]["key"],
            "back_intent_zh": cls["top_intent"]["zh_name"],
            "intent_top1": i1,
            "intent_top2": i2,
            "mood_top1": m1,
            "mood_top2": m2,
            "cycle_pct": res["cycle_consistency_pct"],
            "sem_pct": res["semantic_similarity_pct"],
            "snr_db": res["snr_db"],
            "dur_s": res["duration_s"],
            "back_line": first_back,
        })
        tag = "INT1" if i1 else ("INT2" if i2 else ("MOOD" if m1 else "MISS"))
        print(
            f"[{tag}] exp={exp_ik:14s} | NLU={cl0['target_intent_key']:14s} -> back={cls['top_intent']['key']:14s} "
            f"| cyc={res['cycle_consistency_pct']:5.1f}% sem={res['semantic_similarity_pct']:5.1f}% snr={res['snr_db']:5.1f}dB | {first_back[:42]}",
            flush=True,
        )

    print(
        f"\nPART 1 SUMMARY: NLU-32 Exact={nlu_hits}/10 ({nlu_hits*10}%) | "
        f"32-Intent Round-Trip Top-1={intent_top1}/10 ({intent_top1*10}%) Top-2={intent_top2}/10 ({intent_top2*10}%) | "
        f"8-Mood Top-1={mood_top1}/10 ({mood_top1*10}%) Top-2={mood_top2}/10 ({mood_top2*10}%) | "
        f"Avg Cycle={np.mean([r['cycle_pct'] for r in rows]):.1f}% | Avg SemCos={np.mean([r['sem_pct'] for r in rows]):.1f}% | Avg SNR={np.mean([r['snr_db'] for r in rows]):.1f} dB",
        flush=True,
    )

    print("\n=== Part 2: 5-Clause Twisting Long Dialogue (Full Multi-Segment Blind Audio Restoration) ===", flush=True)
    long_res = eng.translate_text_to_meow(
        text=LONG_TWIST_DIALOGUE,
        split_clauses=True,
        back_translate=True,
        back_lang="zh",
        reset_memory=True,
        seed=4200,
    )
    import base64
    (out_dir / "long_twist_5clauses.wav").write_bytes(base64.b64decode(long_res["audio_b64"]))
    print(f"Duration={long_res['duration_s']}s | Clauses={len(long_res['clauses'])} | Blind Segments={len(long_res['back_segments'])} | Cycle={long_res['cycle_consistency_pct']}% | Sem={long_res['semantic_similarity_pct']}% | SNR={long_res['snr_db']} dB")
    for cl in long_res["clauses"]:
        print(f"  Clause 「{cl['clause']}」 -> target={cl['target_intent']} -> audio_back={cl['back_intent']} (cyc={cl['cycle_pct']}%, sem={cl['sem_cos_pct']}%)")
    print(f"Blind Multi-Segment Storyline Restoration:\n{long_res['qwen_back_translation']}")

    summary = {
        "n_hard_cases": len(rows),
        "nlu_32_exact_acc": round(nlu_hits / len(rows), 4),
        "intent_32_top1_acc": round(intent_top1 / len(rows), 4),
        "intent_32_top2_acc": round(intent_top2 / len(rows), 4),
        "mood_8_top1_acc": round(mood_top1 / len(rows), 4),
        "mood_8_top2_acc": round(mood_top2 / len(rows), 4),
        "avg_cycle_pct": round(float(np.mean([r["cycle_pct"] for r in rows])), 1),
        "avg_sem_cos_pct": round(float(np.mean([r["sem_pct"] for r in rows])), 1),
        "avg_snr_db": round(float(np.mean([r["snr_db"] for r in rows])), 1),
        "long_dialogue": {
            "duration_s": long_res["duration_s"],
            "n_clauses": len(long_res["clauses"]),
            "n_blind_segments": len(long_res["back_segments"]),
            "cycle_pct": long_res["cycle_consistency_pct"],
            "sem_cos_pct": long_res["semantic_similarity_pct"],
            "snr_db": long_res["snr_db"],
            "clauses": long_res["clauses"],
            "blind_restoration": long_res["qwen_back_translation"],
        },
        "cases": rows,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (ROOT / "checkpoints" / "v4_semantic_eval.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nSaved checkpoints/v4_semantic_eval.json in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
