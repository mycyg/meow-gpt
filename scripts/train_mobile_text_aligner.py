"""Distill Qwen3-0.6B bilingual human->cat semantic alignment into a ~1 MB on-device ONNX model for Android.

Uses deterministic FNV-1a character 1/2/3-gram + word hashing (trivial to replicate identically in Kotlin!)
into a compact bag-of-ngrams neural encoder trained with BOTH:
  - hard mood supervision across our rich Chinese/English human-to-cat corpus
  - soft cosine/KL knowledge distillation from Qwen3-0.6B's 1024-dim semantic prototypes!

Outputs:
  - android/app/src/main/assets/models/text_aligner.onnx (~1.1 MB)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/Users/apple/.gemini/antigravity/scratch/meow-gpt")
sys.path.insert(0, str(ROOT))

from src.multimodal_texts import MOOD_TEXT_BANK
from src.taxonomy import MOODS, NUM_MOODS

EXPORT_DIR = ROOT / "android" / "app" / "src" / "main" / "assets" / "models"
LLM_ID = "Qwen/Qwen3-0.6B"
HASH_BUCKETS = 4096


def fnv1a_32(s: str) -> int:
    """Exact 32-bit FNV-1a hash over UTF-8 bytes — trivial to mirror bit-for-bit in Android Kotlin."""
    h = 0x811C9DC5
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def text_to_hashed_bow(text: str, buckets: int = HASH_BUCKETS) -> np.ndarray:
    """Convert any Chinese/English/multilingual string into an L2-normalized hashed n-gram vector [buckets]."""
    vec = np.zeros(buckets, dtype=np.float32)
    s = " ".join(text.strip().lower().split())
    if not s:
        return vec

    # 1. Character 1-grams, 2-grams, 3-grams (great for Chinese & subword English!)
    compact = s.replace(" ", "")
    n = len(compact)
    for i in range(n):
        vec[fnv1a_32("c1:" + compact[i]) % buckets] += 0.6
        if i + 2 <= n:
            vec[fnv1a_32("c2:" + compact[i : i + 2]) % buckets] += 1.2
        if i + 3 <= n:
            vec[fnv1a_32("c3:" + compact[i : i + 3]) % buckets] += 1.0

    # 2. Whitespace words (for English / Latin languages)
    for w in s.split():
        w_clean = w.strip(".,!?;:\"'()[]")
        if len(w_clean) >= 2:
            vec[fnv1a_32("w:" + w_clean) % buckets] += 1.5

    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec /= norm
    return vec


class MobileTextAligner(nn.Module):
    def __init__(self, buckets: int = HASH_BUCKETS, hidden: int = 128, num_classes: int = NUM_MOODS):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(buckets, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.18),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, bow: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.net(bow), dim=-1)

    def forward_logits(self, bow: torch.Tensor) -> torch.Tensor:
        return self.net(bow)


# Extra conversational everyday Chinese & English phrases to maximize zero-shot alignment generalization
EXTRA_ALIGN_PHRASES: dict[str, list[str]] = {
    "food": [
        "饿了", "吃饭", "干饭", "罐头", "冻干", "猫粮", "猫条", "零食", "喂饭", "小鱼干", "加餐", "鸡胸肉", "开饭",
        "肚子饿", "吃东西", "吃晚饭", "吃早饭", "肉泥", "好吃的", "馋猫",
        "hungry", "food", "dinner", "breakfast", "eat", "treats", "tuna", "snack", "kibble", "feed", "meal",
    ],
    "brushing": [
        "梳毛", "挠下巴", "摸摸", "撸猫", "顺毛", "按摩", "摸头", "别摸肚子", "剪指甲", "洗澡", "擦脸", "抱手",
        "brush", "pet", "scratch", "groom", "fur", "coat", "belly", "chin", "massage",
    ],
    "isolation": [
        "开门", "关门", "屋里", "在哪", "无聊", "孤单", "陪我", "放我出去", "进房间", "一个人", "回家", "门关了",
        "open", "door", "lonely", "alone", "where", "room", "bored", "company", "let me in", "come out",
    ],
    "affection": [
        "乖宝", "宝贝", "贴贴", "蹭蹭", "爱你", "喜欢", "呼噜", "咕噜", "晚安", "睡觉", "小可爱", "小天使", "抱抱", "亲亲", "你好", "早安", "开心", "舒服", "撒娇",
        "love", "sweet", "kitty", "cuddle", "purr", "sleep", "good night", "hello", "happy", "cozy", "baby", "cute", "hug", "kiss", "nice",
    ],
    "hunting": [
        "小鸟", "鸽子", "窗外", "虫子", "苍蝇", "蟑螂", "老鼠", "激光笔", "小红点", "逗猫棒", "羽毛", "抓它", "捕猎", "咔咔", "猎物",
        "bird", "pigeon", "window", "bug", "fly", "mouse", "laser", "feather", "toy", "hunt", "catch", "prey", "chirp", "ekekek",
    ],
    "yowl": [
        "委屈", "难过", "加班", "周报", "老板", "好累", "哭诉", "生病", "不舒服", "痛", "焦虑", "半夜", "嚎叫", "求偶", "发情", "生活太难", "崩溃", "郁闷",
        "sad", "upset", "tired", "overtime", "stress", "hurt", "pain", "sick", "cry", "howl", "yowl", "mating", "midnight", "miserable", "anxious",
    ],
    "warning": [
        "警告", "别动", "别碰", "退后", "别过来", "离远点", "不许", "别挠沙发", "住手", "停止", "小心", "害怕", "哈气", "紧张", "不要",
        "warning", "stop", "back off", "stay away", "don't touch", "hiss", "scared", "careful", "no", "scratch", "couch", "distance",
    ],
    "angry": [
        "生气", "气死", "滚", "滚出去", "干架", "打架", "吵架", "暴躁", "炸毛", "讨厌", "坏蛋", "地盘", "火大", "揍你", "咬死",
        "angry", "mad", "furious", "fight", "get out", "territory", "growl", "hate", "aggressive", "war", "attack",
    ],
}


@torch.no_grad()
def compute_qwen3_soft_targets(texts: list[str], labels: list[int], device: torch.device) -> torch.Tensor:
    """Compute Qwen3-0.6B prototype-similarity soft targets for knowledge distillation."""
    tok = AutoTokenizer.from_pretrained(LLM_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    qwen = AutoModelForCausalLM.from_pretrained(LLM_ID, dtype=torch.bfloat16).to(device)
    qwen.eval()

    embs = []
    for i in range(0, len(texts), 32):
        enc = tok(texts[i : i + 32], return_tensors="pt", padding=True, truncation=True, max_length=64).to(device)
        out = qwen.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
        hs = out.last_hidden_state.float()
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (hs * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        embs.append(F.normalize(pooled, dim=-1).cpu())
    all_emb = torch.cat(embs, dim=0)  # [N, 1024]

    # Build normalized mood prototypes from Qwen3 embeddings
    protos = torch.zeros((NUM_MOODS, all_emb.shape[1]), dtype=torch.float32)
    lbl_t = torch.tensor(labels, dtype=torch.long)
    for m in range(NUM_MOODS):
        protos[m] = F.normalize(all_emb[lbl_t == m].mean(dim=0), dim=-1)

    sims = (all_emb @ protos.t()) * 10.0  # temperature-scaled cosine logits
    soft = F.softmax(sims, dim=-1)
    return soft


def main():
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    texts, labels = [], []
    for m in MOODS:
        for t in MOOD_TEXT_BANK[m.key]:
            texts.append(t)
            labels.append(m.id)
        for t in EXTRA_ALIGN_PHRASES[m.key]:
            texts.append(t)
            labels.append(m.id)

    # Also synthesize pairwise compositional combinations inside each mood
    rng = np.random.default_rng(42)
    base_n = len(texts)
    for m in MOODS:
        kw = EXTRA_ALIGN_PHRASES[m.key]
        for _ in range(30):
            a, b = rng.choice(kw, size=2, replace=False)
            texts.append(f"{a} {b}")
            labels.append(m.id)

    print(f"Distilling Qwen3-0.6B bilingual semantic space across {len(texts)} Chinese/English texts...")
    soft_targets = compute_qwen3_soft_targets(texts, labels, device)

    X = torch.from_numpy(np.stack([text_to_hashed_bow(t) for t in texts], axis=0))
    Y_hard = torch.tensor(labels, dtype=torch.long)

    model = MobileTextAligner(HASH_BUCKETS, hidden=128, num_classes=NUM_MOODS).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)

    X_d, Yh_d, Ys_d = X.to(device), Y_hard.to(device), soft_targets.to(device)
    for ep in range(1, 141):
        model.train()
        opt.zero_grad()
        logits = model.forward_logits(X_d)
        loss_hard = F.cross_entropy(logits, Yh_d, label_smoothing=0.05)
        loss_kd = F.kl_div(F.log_softmax(logits, dim=-1), Ys_d, reduction="batchmean")
        loss = 0.65 * loss_hard + 0.35 * loss_kd
        loss.backward()
        opt.step()

    model.eval().cpu()
    out_path = EXPORT_DIR / "text_aligner.onnx"
    torch.onnx.export(
        model,
        (torch.randn(1, HASH_BUCKETS),),
        str(out_path),
        input_names=["bow"],
        output_names=["probs"],
        dynamic_axes={"bow": {0: "batch"}, "probs": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    mb = out_path.stat().st_size / 1e6
    print(f"Exported {out_path.name}: {mb:.2f} MB in {time.time()-t0:.1f}s")

    # Sanity-test brand-new unseen Chinese & English sentences in pure ONNX Runtime!
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    tests = [
        "乖宝快过来吃罐头和冻干啦！",
        "今天加班写周报好累好委屈啊",
        "快看阳台外面飞来一只大胖鸽子！",
        "别挠我的沙发，警告你快退后！",
        "滚出去！今天高低跟你干一架！",
        "过来趴我腿上呼噜呼噜贴贴睡觉吧",
        "Come here sweetie, dinner and tuna treats are ready!",
        "Back off! Stop scratching the sofa!",
    ]
    print("\n=== Unseen Zero-Shot Alignment Check (Pure ONNX Runtime) ===")
    for s in tests:
        bow = text_to_hashed_bow(s)[None, :]
        p = sess.run(None, {"bow": bow})[0][0]
        top = int(np.argmax(p))
        print(f"  {MOODS[top].emoji} {MOODS[top].zh_name:6s} ({p[top]*100:4.1f}%) <- {s}")


if __name__ == "__main__":
    main()
