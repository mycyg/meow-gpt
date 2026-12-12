"""Rich bilingual (Chinese + English) natural-language text bank & Meow-10K paired caption builder.

Used for:
  1. Training Text2MeowGPT (Qwen3-0.6B hidden states -> Perceiver Bridge -> Mini MeowGPT)
     so arbitrary conversational Chinese/English/multilingual sentences map cleanly into feline acoustics.
  2. Training Meow2Text (EnCodec Latents -> Audio Projector -> Qwen3-0.6B + LoRA)
     so Qwen3 genuinely listens to feline vocalization embeddings and generates free-form translations.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from .taxonomy import MOOD_BY_ID, MOODS

# Rich conversational human-to-cat & descriptive bilingual texts per mood
# Intentionally spans commands, affection, everyday chat, slang, emotions, and acoustic descriptors
MOOD_TEXT_BANK: dict[str, list[str]] = {
    "food": [
        "过来吃饭啦，给你开罐头！",
        "宝贝饿了吧？来吃冻干和小鱼干。",
        "开饭啦开饭啦，快过来炫猫粮！",
        "碗里没粮了，饿得喵喵叫催着开罐头。",
        "想吃猫条吗？过来坐好给你挤肉泥。",
        "两脚兽快起床喂饭，朕快饿扁了！",
        "给我点吃的吧，肚肚空空的，快倒猫粮。",
        "晚餐时间到，香喷喷的鸡胸肉罐头来了。",
        "饥饿的小猫急切地对着主人喵喵催饭。",
        "猫粮见底了，大声提醒铲屎官加餐。",
        "乞食、饥饿、想吃罐头零食和冻干。",
        "Come eat dinner, hungry kitty! Time for wet food and treats!",
        "Are you hungry? Let me open a can of tuna for you.",
        "Feed me right now! My food bowl is completely empty.",
        "An urgent hungry cat meowing loudly while waiting for food.",
        "Begging for treats, snacks, and dinner from its owner.",
        "Breakfast time kitty, come get your yummy kibble!",
        "Please give me some snacks, I am starving.",
    ],
    "brushing": [
        "来给你梳梳毛，顺顺背上的浮毛。",
        "乖宝别动，给你挠挠下巴和耳朵后面。",
        "摸摸头顺顺毛，舒服吧？但别碰肚子。",
        "陪你玩一会儿，过来让我撸两把。",
        "给你梳毛呢，别小声抱怨啦乖一点。",
        "正在被主人抚摸和梳毛时发出的互动喵叫。",
        "顺毛按摩时间，猫咪略带撒娇或小抗议地回应。",
        "行啦行啦别摸了，再梳我要抱手轻咬了。",
        "手别乱碰，轻一点给我梳毛。",
        "Come here for brushing and gentle chin scratches.",
        "Let me brush your fur and pet your back, good kitty.",
        "A domestic cat vocalizing interactively while being brushed and petted.",
        "Gentle grooming interaction, mild protest during brushing.",
        "Scratch behind the ears, keep petting me nicely.",
        "Okay that's enough brushing, be gentle with my coat.",
    ],
    "isolation": [
        "屋里还有人吗？怎么把门关上了，放我进去！",
        "你在哪儿呀？一只猫待着好无聊，快来陪我！",
        "开门开门！不管进不进去你先把门给我打开！",
        "喂，两脚兽跑哪儿去了？快回来看我一眼。",
        "好孤单啊，没人陪我玩，隔着门喊铲屎官。",
        "别把我一个人关在房间外面，我要进去找你。",
        "独自待在客厅里拖长声音呼唤主人过来。",
        "想你了，你在干嘛呢？快来找我玩呀。",
        "Hey, where did everyone go? Open this closed door right now!",
        "I am lonely in here, come keep me company please!",
        "A cat left alone in an unfamiliar room calling out loudly for its owner.",
        "Don't leave me alone behind the closed door, let me in!",
        "Where are you human? Calling across the house for attention.",
        "Seeking attention and calling out from isolation.",
    ],
    "affection": [
        "乖宝贴贴！蹭蹭你，今天心情超好，开启呼噜小马达。",
        "好喜欢你呀小猫咪，过来趴我腿上一起睡觉打呼噜。",
        "你好呀小乖乖，发射温柔的颤音跟你打招呼！",
        "蹭蹭你的脸，好舒服好安心，呼噜呼噜睡着了。",
        "真是个小天使，摸摸你的小脑袋，开心得咕噜咕噜响。",
        "母猫呼唤小猫或猫咪极度放松开心时的柔和呼噜与甜美颤音。",
        "放松休息、充满安全感、温柔撒娇和亲昵问候。",
        "晚安小宝贝，盖好被子一起呼噜呼噜做美梦。",
        "今天辛苦啦，快来我怀里贴贴蹭蹭安慰你。",
        "I love you sweet kitty, come cuddle and purr on my lap.",
        "Hello little baby, soft friendly trill and happy greeting!",
        "Warm relaxed purring engine, super cozy and affectionate cat.",
        "A happy, content cat purring loudly and trilling affectionately.",
        "Sweet mother cat calling her kittens gently with soft purrs.",
        "Good night sweetie, curl up, relax and purr softly.",
        "So happy to see you, rubbing against your leg affectionately.",
    ],
    "hunting": [
        "快看窗外！有只大肥鸟停在树枝上，咔咔咔！",
        "锁定猎物！窗台外面飞来一只鸽子和虫子！",
        "激光笔小红点别跑！看我伏低身子扑过去抓你！",
        "对着窗外小鸟极度兴奋发出的短促咔咔叫和碎碎念。",
        "发现猎物，进入潜行狩猎模式，嘴巴咔咔打颤。",
        "逗猫棒来了！快跳起来抓小羽毛！",
        "Look outside the window! A fat bird just landed, ekekek!",
        "Chattering and chirping excitedly at birds and bugs outside.",
        "Predatory hunting mode, stalking the red laser dot and prey.",
        "A cat making rapid chirping and chattering sounds while watching birds.",
        "Target locked on the flying insect, excited hunting chirp!",
    ],
    "yowl": [
        "呜呜呜好委屈啊，今天太难受了，大声哭诉抱怨！",
        "半夜三点客厅开演唱会，深情拉长音嚎叫求关注！",
        "好难过好焦虑啊，心里不痛快，嗷呜嗷呜长嚎。",
        "今天加班好累好委屈，生活太难了嗷呜！",
        "猫咪发情求偶、剧烈委屈、焦虑或身体不适时的长时程嚎叫。",
        "求偶呼唤、深夜独唱、满腹委屈和痛苦哀鸣。",
        "I feel so upset, stressed, and miserable, long mournful yowl!",
        "Midnight concert howling loudly across the living room.",
        "A cat yowling dramatically in distress, pain, or mating call.",
        "Feeling anxious, hurt, or calling out for a mate with a deep yowl.",
        "Lonely emotional howling and complaining loudly at night.",
    ],
    "warning": [
        "警告你！站住别过来，离我远一点！",
        "哈——！别碰我，再往前走一步我就要亮爪子了！",
        "别挠沙发了！退后！我认真警告你一次！",
        "这东西看着好吓人，保持安全距离，别靠近我！",
        "猫咪感到威胁或紧张时发出的防御性哈气与警戒警告音。",
        "防御警戒、受惊哈气、提醒对方退后不要靠近。",
        "Back off! Stop right there and stay away from me!",
        "Hiss! Warning you not to come any closer or touch me!",
        "Defensive hissing and tense warning sound from a threatened cat.",
        "Do not scratch the couch! Keep your distance, final warning!",
        "Stay back, I am scared and on high defensive alert.",
    ],
    "angry": [
        "气死我了！滚出我的地盘，今天高低跟你干一架！",
        "呜嗷——！极度暴躁，炸毛低吼，领地保卫战全面爆发！",
        "别惹我！我现在火气很大，立刻撤离战区！",
        "两只猫针锋相对、炸毛咆哮、激烈领地对骂与打架嘶吼。",
        "愤怒低吼、暴躁咆哮、激烈冲突与宣战。",
        "Get out of my territory right now! Ready to fight!",
        "Furious angry cat growling deeply and screaming in a cat fight!",
        "I am super mad and aggressive, back off before we fight!",
        "Intense territorial fighting, deep menacing growls and yowls.",
        "Fierce furious snarling and aggressive feline confrontation.",
    ],
}

# Mapping Meow-10K intention codes to concise Chinese + English natural phrasing
MEOW10K_INTENT_ZH = {
    "active_purring": "猫咪正在放松地发出呼噜声，心情愉悦且充满安全感。",
    "maintenance_purring": "猫咪在休息整理时伴随柔和的呼噜声，状态十分惬意。",
    "active_playfight.fighting": "猫咪进入激烈对抗或炸毛打闹状态，发声充满火药味和警告意味。",
    "active_playfight.playing": "猫咪正处于兴奋玩闹模式，发出活泼的互动叫声。",
    "active_vocalizing": "猫咪正在主动发声交流，试图引起注意或表达当下诉求。",
    "active_mewing": "猫咪发出清晰的喵喵叫声，正在向周围表达请求或打招呼。",
    "active_waiting": "猫咪正在耐心或略带急切地等待（比如等开饭或等开门）。",
    "active_watching": "猫咪正专注盯着目标观察，保持好奇与警惕。",
    "maintenance_nutrition.eating": "猫咪在干饭或期待进食，表现出对食物的浓厚兴趣。",
    "inactive_lying.resting": "猫咪正趴着休息，发声柔和慵懒。",
    "inactive_lying.down": "猫咪躺卧放松中，发声平稳安静。",
    "inactive_sitting.stationary": "猫咪静坐观察周围，偶尔发声试探回应。",
}


def load_meow10k_captions(raw_dir: Path) -> dict[str, tuple[str, str]]:
    """Map audio filename -> (intention, assistant_description_en) from meowOmni1_train.json."""
    meta_path = raw_dir / "hf" / "meowOmni1_train.json"
    if not meta_path.exists():
        return {}
    out: dict[str, tuple[str, str]] = {}
    for row in json.loads(meta_path.read_text()):
        ap = row.get("audio_path", "")
        if not ap:
            continue
        fn = Path(ap).name
        intent = row.get("intention", "")
        ans = [c["content"] for c in row.get("conversations", []) if c.get("role") == "assistant"]
        desc = ans[0].strip() if ans else ""
        if fn not in out or len(desc) > len(out[fn][1]):
            out[fn] = (intent, desc)
    return out


def describe_acoustics_zh(acoustic_vec) -> str:
    """Turn the 16-dim acoustic summary vector into a concise natural Chinese prosody tag."""
    dur = float(acoustic_vec[0]) * 5.0
    low_r = float(acoustic_vec[7])
    high_r = float(acoustic_vec[9])
    f0 = float(acoustic_vec[11]) * 1000.0
    slope = float(acoustic_vec[14])

    parts = []
    if dur < 0.7:
        parts.append("短促")
    elif dur > 2.0:
        parts.append("拖长")
    else:
        parts.append("中等时长")

    if f0 < 120.0 and low_r > 0.42:
        parts.append("低频呼噜/震动声")
    elif f0 < 120.0 and high_r > 0.38:
        parts.append("高频气音/哈气声")
    else:
        if f0 >= 650.0:
            parts.append("高亢清亮")
        elif f0 >= 320.0:
            parts.append("音高中正")
        elif f0 > 120.0:
            parts.append("低沉浑厚")
        if slope > 0.12:
            parts.append("尾音上扬")
        elif slope < -0.12:
            parts.append("尾音下沉")
    return "、".join(parts)


def build_meow2text_target(
    mood_id: int,
    acoustic_vec,
    lang: str = "zh",
    meow10k_intent: str = "",
    rng: random.Random | None = None,
) -> str:
    """Create a rich, grounded, natural-language translation target for Meow-to-Text LLM training."""
    r = rng or random
    m = MOOD_BY_ID[mood_id]
    prosody_zh = describe_acoustics_zh(acoustic_vec)

    if lang == "zh":
        quote = r.choice(m.translations)
        extra = MEOW10K_INTENT_ZH.get(meow10k_intent, "")
        if extra:
            return f"【{m.zh_name}】“{quote}”\n声学与行为解读：这是一段{prosody_zh}的猫叫。{extra}"
        return f"【{m.zh_name}】“{quote}”\n声学与行为解读：这是一段{prosody_zh}的发声。{m.ethology_tip}"
    else:
        en_quotes = {
            "food": ("Feed me! My bowl is empty, open a can right now!", "urgent begging vocalization requesting food"),
            "brushing": ("Keep brushing behind my ears, just be gentle!", "interactive vocalization during grooming or petting"),
            "isolation": ("Hey, where did you go? Open the door and come play!", "calling out from isolation to locate its human"),
            "affection": ("Purr~ So happy and cozy right next to you!", "relaxed affectionate purring or friendly greeting trill"),
            "hunting": ("Look at that bird outside the window! Ekekek!", "excited predatory chattering/chirping aimed at prey"),
            "yowl": ("Meeeooww... I feel distressed, lonely, or restless!", "drawn-out resonant yowl indicating distress or mating call"),
            "warning": ("Back off! Stay away and give me space!", "defensive hissing or tense warning signal"),
            "angry": ("Get out of my territory! Ready to fight!", "aggressive low growling or intense territorial fighting call"),
        }
        q_en, desc_en = en_quotes[m.key]
        return f"[{m.en_name}] \"{q_en}\"\nAcoustic & ethology note: This sounds like a {desc_en}."
