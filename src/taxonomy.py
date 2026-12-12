"""Unified 8-Mood × 4-Prosody = 32 Fine-Grained Feline Communicative Meaning Taxonomy (v4).

Moves beyond coarse 8-class emotion labels to 32 specific, acoustically grounded feline
communicative intents so both Human->Cat->Human back-translation and real-cat listening
can recover specific original meaning (原意) + prosodic nuance + emotional arc.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import numpy as np


@dataclass(frozen=True)
class MoodInfo:
    id: int
    key: str
    zh_name: str
    en_name: str
    emoji: str
    color: str
    tagline: str
    translations: tuple[str, ...]
    ethology_tip: str
    recommended_reply: str


@dataclass(frozen=True)
class IntentInfo:
    id: int                 # 0..31 (exact: mood_id * 4 + sub_idx)
    key: str                # e.g. "food_treat"
    mood_id: int            # 0..7
    mood_key: str
    sub_idx: int            # 0..3 acoustic-prosodic archetype inside parent mood
    zh_name: str            # Specific original-meaning label
    en_name: str
    emoji: str
    semantic_desc_zh: str   # Rich semantic description for Qwen3-Embedding-0.6B alignment
    semantic_desc_en: str
    restorations_zh: tuple[str, ...]  # Natural original-meaning restoration sentences
    restoration_en: str
    prosody_tag: str        # Physical acoustic signature description


MOODS: tuple[MoodInfo, ...] = (
    MoodInfo(
        id=0,
        key="food",
        zh_name="催饭乞食",
        en_name="Food Request",
        emoji="🥫",
        color="#f59e0b",
        tagline="“碗底都反光了，罐头还不安排？”",
        translations=(
            "两脚兽，饭盆见底了，立刻开罐！",
            "饿得前胸贴后背了，冻干先来两颗垫垫。",
            "听见我这声了吗？再不开饭我要踩你键盘了。",
        ),
        ethology_tip="猫对人类发出的请求音在进化中高度适配人类听觉敏感频段，按急迫度与音调斜率可区分正餐、零食、喝水与极速催饭。",
        recommended_reply="affection",
    ),
    MoodInfo(
        id=1,
        key="brushing",
        zh_name="互动/求撸",
        en_name="Brushing & Interaction",
        emoji="🪮",
        color="#38bdf8",
        tagline="“手感不错，继续顺毛（但别碰肚子）”",
        translations=(
            "嗯～再往耳后挠两下，就这儿！",
            "行了行了，梳得差不多了，再梳我可要抱手轻咬了。",
            "你在忙什么呢，顺手来摸摸朕。",
        ),
        ethology_tip="互动、梳毛或护理时的叫声往往音调温和、时长偏短，可细致区分求挠下巴、顺毛配合、摸够提醒与抗拒洗澡剪甲。",
        recommended_reply="affection",
    ),
    MoodInfo(
        id=2,
        key="isolation",
        zh_name="独处喊人",
        en_name="Isolation / Calling",
        emoji="🚪",
        color="#a78bfa",
        tagline="“屋里还有人吗？怎么把门关上了！”",
        translations=(
            "喂——人都去哪儿了？快出来陪我玩！",
            "门怎么关着呢？不管进不进去，你先给我打开！",
            "一只猫待着好无聊啊，快来瞅我一眼。",
        ),
        ethology_tip="独处、隔门或想找铲屎官时的呼唤音常带有定位功能，音尾上扬多为寻人/求开门，拖长低回多为想念无聊。",
        recommended_reply="affection",
    ),
    MoodInfo(
        id=3,
        key="affection",
        zh_name="撒娇呼噜",
        en_name="Affection / Purr / Greeting",
        emoji="💗",
        color="#fb7185",
        tagline="“心情极佳，发射友好颤音与呼噜引擎”",
        translations=(
            "嗯噜～见到你真开心，蹭蹭你！",
            "小马达已启动，今天允许你多吸两口。",
            "你好呀两脚兽，跟我来这边看看！",
        ),
        ethology_tip="友好颤音（trill）多用于迎门打招呼，平稳低频呼噜多用于钻被窝取暖安睡，柔和下沉软喵常见于和好撒娇。",
        recommended_reply="affection",
    ),
    MoodInfo(
        id=4,
        key="hunting",
        zh_name="盯鸟狩猎",
        en_name="Hunting Chirp",
        emoji="🪶",
        color="#34d399",
        tagline="“窗外那只小鸟看起来很脆……咔咔咔”",
        translations=(
            "快看窗外！那只鸟飞得也太嚣张了，咔咔咔！",
            "锁定目标，正在计算扑击弹道……",
            "激光笔红点别跑，今天必拿下你！",
        ),
        ethology_tip="咔咔颤音（ekekek）常见于窗外盯鸟，极短高频嘀嘀音常对虫子/激光红点，轻气声多为伏击盯梢。",
        recommended_reply="hunting",
    ),
    MoodInfo(
        id=5,
        key="yowl",
        zh_name="深情嚎叫",
        en_name="Yowl / Distress",
        emoji="🌙",
        color="#c084fc",
        tagline="“半夜三点客厅开演唱会 / 满腹委屈”",
        translations=(
            "嗷呜——这事儿我越想越委屈，必须大声控诉！",
            "深夜独唱时间到，整栋楼都得听我深情呼唤。",
            "有点不太舒服或焦躁，快过来看看我怎么了。",
        ),
        ethology_tip="长时程强共振嚎叫常见于委屈求安慰、疲惫烦躁、深夜精力过剩或惊吓不适；真猫若频繁如此建议留意健康。",
        recommended_reply="affection",
    ),
    MoodInfo(
        id=6,
        key="warning",
        zh_name="警戒哈气",
        en_name="Warning / Defense",
        emoji="⚡",
        color="#f97316",
        tagline="“保持安全距离，别逼我亮爪子”",
        translations=(
            "站住别过来！我警告你，退后两步！",
            "哈——！这东西看着不对劲，离我远点！",
            "我现在很不爽，再伸手就要吃猫猫拳了。",
        ),
        ethology_tip="高频宽带气音与强硬短警告属于防御与边界信号，包含制止破坏家具、打翻物品训斥、保持距离与没收奖励。",
        recommended_reply="affection",
    ),
    MoodInfo(
        id=7,
        key="angry",
        zh_name="炸毛对线",
        en_name="Angry / Fighting",
        emoji="🔥",
        color="#ef4444",
        tagline="“全功率低吼，领地保卫战模式开启”",
        translations=(
            "呜嗷——这片地盘归我管，谁来都不好使！",
            "今天高低得跟你掰头一下，别拦着我！",
            "极度暴躁模式！建议两脚兽立刻撤离战区。",
        ),
        ethology_tip="低沉喉音低吼与激烈撕叫代表高度敌意、领地冲突或彻底发火；实验室测试好玩，切勿对着真猫循环播放。",
        recommended_reply="warning",
    ),
)

# 32 Fine-Grained Original-Meaning Intents (id = mood_id * 4 + sub_idx)
INTENTS: tuple[IntentInfo, ...] = (
    # --- 0: FOOD (0..3) ---
    IntentInfo(
        id=0, key="food_meal", mood_id=0, mood_key="food", sub_idx=0,
        zh_name="开饭吃正餐/罐头", en_name="Mealtime / Canned Food", emoji="🥫",
        semantic_desc_zh="准备开饭、给猫喂主粮、开金枪鱼大罐头、盛猫粮、请主子吃大餐晚宴、米其林晚宴、叫猫过来吃饭晚餐",
        semantic_desc_en="Serving dinner, opening a tuna or chicken food can, calling the cat over for a meal or feast",
        restorations_zh=(
            "开饭啦！快把主粮和大罐头端上来吧！",
            "正餐时间到，闻到金枪鱼罐头的香味啦！",
        ),
        restoration_en="It's mealtime! Open the food can and serve dinner!",
        prosody_tag="中频饱满平稳连叫",
    ),
    IntentInfo(
        id=1, key="food_treat", mood_id=0, mood_key="food", sub_idx=1,
        zh_name="奖励冻干/猫条零食", en_name="Snacks / Freeze-Dried Treats", emoji="🍤",
        semantic_desc_zh="给猫加餐奖励、鸡肉三文鱼冻干、喂猫条小鱼干零食、馋嘴讨要小零食点心、买好吃的零食",
        semantic_desc_en="Offering tasty snacks, chicken or salmon freeze-dried treats, Churu tubes, reward nibbles",
        restorations_zh=(
            "加餐时间！快给我来点冻干小零食或猫条吧！",
            "奖励几颗鸡肉冻干好不好？嘴馋啦！",
        ),
        restoration_en="Treat time! Give me some freeze-dried snacks or cat treats!",
        prosody_tag="清亮上扬短促甜叫",
    ),
    IntentInfo(
        id=2, key="food_water", mood_id=0, mood_key="food", sub_idx=2,
        zh_name="提醒喝水/碗空添粮", en_name="Water / Empty Bowl Reminder", emoji="💧",
        semantic_desc_zh="提醒猫多喝水、换新鲜凉白开、水碗或食盆空了见底了需要添水加粮、检查饮水机",
        semantic_desc_en="Reminding to drink fresh water, refilling an empty water or kibble bowl",
        restorations_zh=(
            "水碗和饭盆空啦，快帮忙换点新鲜水添点粮！",
            "口渴了，记得给我倒满干净的水哦。",
        ),
        restoration_en="The water or food bowl is empty, please refill it with fresh water!",
        prosody_tag="轻柔短促低缓提示音",
    ),
    IntentInfo(
        id=3, key="food_urgent", mood_id=0, mood_key="food", sub_idx=3,
        zh_name="饿坏了极速催饭", en_name="Starving / Urgent Feeding Demand", emoji="⏰",
        semantic_desc_zh="饿极了饿得前胸贴后背、起床晚了立刻催促开饭、再不喂饭就要发飙、急切催促马上给吃的",
        semantic_desc_en="Starving and urgently demanding to be fed right this second, impatient meal demand",
        restorations_zh=(
            "饿坏了！别磨蹭了，现在立刻马上给我开饭！",
            "等得花儿都谢了，快点放饭不然要催疯啦！",
        ),
        restoration_en="I'm starving! Stop stalling and feed me right now!",
        prosody_tag="高频急促强能量连喵",
    ),
    # --- 1: BRUSHING / GROOMING (4..7) ---
    IntentInfo(
        id=4, key="groom_chin", mood_id=1, mood_key="brushing", sub_idx=0,
        zh_name="挠下巴/摸耳后求撸", en_name="Chin & Ear Scratches", emoji="🥰",
        semantic_desc_zh="给猫挠下巴、摸头摸耳后、顺手撸猫摸摸头、拍屁股按摩、舒服地享受抚摸",
        semantic_desc_en="Scratching under the chin, rubbing behind the ears, gentle petting and head rubs",
        restorations_zh=(
            "手感超棒，继续帮我挠挠下巴和耳后吧！",
            "就是这个位置，顺手多撸两把别停呀！",
        ),
        restoration_en="That feels great, keep scratching under my chin and behind my ears!",
        prosody_tag="柔和短颤音伴轻呼噜",
    ),
    IntentInfo(
        id=5, key="groom_brush", mood_id=1, mood_key="brushing", sub_idx=1,
        zh_name="梳毛打理掉毛", en_name="Brushing & Coat Grooming", emoji="🪮",
        semantic_desc_zh="掉毛季给猫梳毛、打理皮毛皮大衣、清理满屋浮毛、乖乖坐好梳顺毛发",
        semantic_desc_en="Brushing shedding fur, grooming the cat's coat, tidying up loose hair",
        restorations_zh=(
            "老实坐好啦，快拿梳子帮我把浮毛和皮大衣打理顺吧！",
            "掉毛季确实该梳梳毛了，力道轻一点哦。",
        ),
        restoration_en="Okay I'll sit still, brush my shedding coat gently please!",
        prosody_tag="中频平稳温和互动音",
    ),
    IntentInfo(
        id=6, key="groom_enough", mood_id=1, mood_key="brushing", sub_idx=2,
        zh_name="摸够了/轻咬提醒停手", en_name="Petting Limit / Gentle Protest", emoji="🐾",
        semantic_desc_zh="撸够了别再摸了、不要碰肚子和爪子、再摸就要轻咬提醒、过度抚摸后的礼貌制止",
        semantic_desc_en="Enough petting for now, don't touch the belly, polite warning before a love bite",
        restorations_zh=(
            "行了行了摸够啦，别碰我肚子不然要轻咬提醒了！",
            "梳得差不多了，先停手让我自己舔毛整理下。",
        ),
        restoration_en="That's enough petting, hands off my belly before I give a gentle nip!",
        prosody_tag="短促下沉轻抗议音",
    ),
    IntentInfo(
        id=7, key="groom_bath", mood_id=1, mood_key="brushing", sub_idx=3,
        zh_name="抗拒洗澡/剪指甲吃药", en_name="Resisting Bath / Nail Trim", emoji="🛁",
        semantic_desc_zh="要给猫洗澡吹毛、剪指甲、擦眼屎、掏耳朵、喂药打针体检、猫咪配合度低委屈抗拒护理",
        semantic_desc_en="Time for a bath, nail clipping, ear cleaning, taking medicine or vet care resistance",
        restorations_zh=(
            "不要洗澡也不要剪指甲！放开我，这次真的忍不了啦！",
            "救命啊，又要剪指甲吃药，能不能商量一下放过我！",
        ),
        restoration_en="No bath and no nail trimming! Let me go, I hate grooming chores!",
        prosody_tag="拉长高亢委屈抗拒喵",
    ),
    # --- 2: ISOLATION / CALLING (8..11) ---
    IntentInfo(
        id=8, key="iso_door", mood_id=2, mood_key="isolation", sub_idx=0,
        zh_name="把门打开放我进出", en_name="Open the Closed Door", emoji="🚪",
        semantic_desc_zh="门怎么关上了、快把门打开放猫进去或出去、不要把猫关在房间外面、叩门抗议关门",
        semantic_desc_en="Asking to open a closed door, complaining about being locked outside a room",
        restorations_zh=(
            "怎么把门关上了？不管进不进去，快把门给我打开！",
            "别把我关在门外呀，快开门放我进去看看！",
        ),
        restoration_en="Why is this door closed? Open it right now and let me in!",
        prosody_tag="断续高扬叩门式呼唤",
    ),
    IntentInfo(
        id=9, key="iso_miss", mood_id=2, mood_key="isolation", sub_idx=1,
        zh_name="出差想念/独处寂寞", en_name="Missing You / Lonely Home Alone", emoji="🏠",
        semantic_desc_zh="出差不在家没法陪你、一个人在屋里肯定无聊寂寞、很想念你、快点回家陪猫别留猫独自在家",
        semantic_desc_en="Away on a trip, missing each other, feeling lonely and bored home alone",
        restorations_zh=(
            "你出门好久了，我一个人在家好想你好无聊呀！",
            "什么时候才回家陪我？屋里空荡荡的太寂寞了。",
        ),
        restoration_en="You've been away so long, I'm lonely and miss you here alone!",
        prosody_tag="低回拖长思念呼唤",
    ),
    IntentInfo(
        id=10, key="iso_where", mood_id=2, mood_key="isolation", sub_idx=2,
        zh_name="找人在哪/确认位置", en_name="Where Are You? Locating Human", emoji="🔍",
        semantic_desc_zh="屋里还有人吗、铲屎官躲哪儿去了、呼喊确认主人在哪个房间、过来回应一下",
        semantic_desc_en="Calling out to ask where the human went and locate them in the house",
        restorations_zh=(
            "喂——屋里还有人吗？你跑到哪个房间去啦？",
            "你在哪儿呢？快应我一声让我找到你！",
        ),
        restoration_en="Hey, is anyone home? Where did you go—answer me!",
        prosody_tag="尾音明显上扬疑问喵",
    ),
    IntentInfo(
        id=11, key="iso_play", mood_id=2, mood_key="isolation", sub_idx=3,
        zh_name="别看手机了快来陪我玩", en_name="Attention Seeking / Come Play", emoji="🎮",
        semantic_desc_zh="别一直盯电脑和手机了、无聊求关注、快来陪我玩一会儿互动、别冷落小猫",
        semantic_desc_en="Stop staring at your phone or computer, pay attention and come play with me",
        restorations_zh=(
            "别老盯着屏幕看了，好无聊呀，快来陪我玩一会儿嘛！",
            "关注我一下好不好？别冷落你家小猫咪啦！",
        ),
        restoration_en="Stop looking at your screen and come give me attention and play!",
        prosody_tag="活泼多音节求关注叫",
    ),
    # --- 3: AFFECTION / PURR (12..15) ---
    IntentInfo(
        id=12, key="aff_greet", mood_id=3, mood_key="affection", sub_idx=0,
        zh_name="回家迎门开心打招呼", en_name="Happy Welcome Home Greeting", emoji="👋",
        semantic_desc_zh="下班回家啦、欢迎回来、门口迎接打招呼、早安问好、见到你真开心主动来蹭蹭",
        semantic_desc_en="Warmly greeting upon returning home, saying good morning or hello with a happy trill",
        restorations_zh=(
            "你回来啦！见到你超开心，快过来蹭蹭打个招呼！",
            "嗨两脚兽～早安呀，快跟我来这边看看！",
        ),
        restoration_en="Welcome home! So happy to see you, come get headbutts!",
        prosody_tag="经典上扬友好颤音(Trill)",
    ),
    IntentInfo(
        id=13, key="aff_sleep", mood_id=3, mood_key="affection", sub_idx=1,
        zh_name="钻被窝取暖/一起睡觉", en_name="Cozy Cuddle & Nap Together", emoji="🛌",
        semantic_desc_zh="晚安睡觉、外面下雨好冷快钻进被窝一起取暖、上床睡午觉贴着暖和、困了窝在怀里打呼噜睡觉",
        semantic_desc_en="Good night, cold rainy weather, crawling under the blanket to stay warm and sleep together",
        restorations_zh=(
            "好暖和好困呀，快钻进被窝贴一块呼噜呼噜睡觉吧～",
            "晚安啦，让我窝在你怀里开着小马达一起睡大觉！",
        ),
        restoration_en="It's so cozy—let's crawl under the blanket, purr, and nap together!",
        prosody_tag="平稳低频深沉呼噜",
    ),
    IntentInfo(
        id=14, key="aff_praise", mood_id=3, mood_key="affection", sub_idx=2,
        zh_name="夸夸小可爱/亲密贴贴", en_name="Sweet Praise & Affection", emoji="💗",
        semantic_desc_zh="夸猫真乖真可爱真漂亮、最爱你了乖宝宝、求抱抱亲亲贴贴、心情超好允许吸猫",
        semantic_desc_en="Praising the sweet cute kitty, expressing love, cuddling and happy purring",
        restorations_zh=(
            "我也最喜欢你啦！小马达全开，今天允许你多吸两口！",
            "嗯噜～被夸得好开心，快抱抱我贴贴吧！",
        ),
        restoration_en="I love you too! Purr engine at full speed, come cuddle me!",
        prosody_tag="柔滑甜美呼噜+轻喵",
    ),
    IntentInfo(
        id=15, key="aff_forgive", mood_id=3, mood_key="affection", sub_idx=3,
        zh_name="心软原谅/哄哄和好", en_name="Forgiving & Making Up Gently", emoji="🤍",
        semantic_desc_zh="看你委屈巴巴躲角落唉算了原谅你吧、不生你气了别害怕、哄哄和好过来抱抱安慰一下",
        semantic_desc_en="Softening up, forgiving the cat after scolding, saying it's okay come here for a hug",
        restorations_zh=(
            "唉算了不生你气啦，别委屈躲角落了，过来抱抱和好吧。",
            "好啦原谅你这一次，快过来贴贴别害怕哦。",
        ),
        restoration_en="Alright, I forgive you—don't hide in the corner, come here for a hug.",
        prosody_tag="轻柔缓降安抚长音",
    ),
    # --- 4: HUNTING (16..19) ---
    IntentInfo(
        id=16, key="hunt_bird", mood_id=4, mood_key="hunting", sub_idx=0,
        zh_name="窗外有小鸟/鸽子麻雀", en_name="Bird / Pigeon Outside Window", emoji="🐦",
        semantic_desc_zh="快看窗外窗台落了只小麻雀大胖鸽子、飞来一只小鸟在玻璃前蹦跶、对着窗外鸟类咔咔激动盯梢",
        semantic_desc_en="Spotting a bird, sparrow, or pigeon hopping right outside the window, excited chattering",
        restorations_zh=(
            "快看窗外！落了只小麻雀/胖鸽子在蹦跶，咔咔咔好想抓！",
            "窗玻璃外面那只鸟也太嚣张了，快开窗让我拿下它！",
        ),
        restoration_en="Look outside the window! A sparrow/pigeon is hopping there—ekekek!",
        prosody_tag="高频急促咔咔颤音(Ekekek)",
    ),
    IntentInfo(
        id=17, key="hunt_bug", mood_id=4, mood_key="hunting", sub_idx=1,
        zh_name="发现虫子/激光笔红点", en_name="Bug / Moth / Laser Dot Spotted", emoji="🪲",
        semantic_desc_zh="发现天花板墙上有飞蛾蚊子蟑螂小虫子、激光笔红点在乱跑、抓虫子打飞虫",
        semantic_desc_en="Spotting a flying moth, bug, insect on the wall, or chasing a red laser dot",
        restorations_zh=(
            "发现目标！墙上有只小飞虫/激光红点在乱窜，必拿下！",
            "别让那只虫子跑了，快把我举高高去抓它！",
        ),
        restoration_en="Target locked! There's a bug/laser dot moving—lift me up to catch it!",
        prosody_tag="极短高频嘀嘀急促叫",
    ),
    IntentInfo(
        id=18, key="hunt_toy", mood_id=4, mood_key="hunting", sub_idx=2,
        zh_name="玩逗猫棒/追逐捕猎游戏", en_name="Feather Wand / Chase Play", emoji="🪶",
        semantic_desc_zh="拿出羽毛逗猫棒、扔小球老鼠玩具、一起玩追逐扑击捕猎游戏、快甩逗猫棒",
        semantic_desc_en="Playing with a feather wand, toy mouse, tossing balls, energetic chase play",
        restorations_zh=(
            "快甩逗猫棒！我要全速冲刺扑倒这个羽毛猎物！",
            "玩具扔过来吧，狩猎追逐模式已启动！",
        ),
        restoration_en="Wave the feather wand! I'm ready to pounce and chase!",
        prosody_tag="兴奋中高频清脆短叫",
    ),
    IntentInfo(
        id=19, key="hunt_stalk", mood_id=4, mood_key="hunting", sub_idx=3,
        zh_name="悄悄伏击/屏息盯梢", en_name="Stealth Stalking & Ambush", emoji="👀",
        semantic_desc_zh="嘘安静别出声、悄悄压低身子伏击埋伏、屏息凝神锁定猎物弹道、准备突袭",
        semantic_desc_en="Quietly crouching low to stalk and ambush a target, calculating the pounce",
        restorations_zh=(
            "嘘——别出声，我正在压低身子悄悄伏击锁定目标！",
            "屏住呼吸，三二一准备突袭扑击……",
        ),
        restoration_en="Shhh—stay quiet, I'm crouching low to stalk and ambush my target!",
        prosody_tag="极轻短促气声颤鸣",
    ),
    # --- 5: YOWL / DISTRESS (20..23) ---
    IntentInfo(
        id=20, key="yowl_sad", mood_id=5, mood_key="yowl", sub_idx=0,
        zh_name="委屈难过/求安慰诉苦", en_name="Sad / Hurt Feelings / Comfort", emoji="🥺",
        semantic_desc_zh="今天好委屈好难过伤心、受了气想哭诉苦、心里不舒服求抱抱安慰倾听",
        semantic_desc_en="Feeling sad, wronged, heartbroken, venting and seeking gentle comfort",
        restorations_zh=(
            "呜嗷——今天真的好委屈好难过，快过来听我诉苦安慰一下！",
            "心里闷闷的不开心，需要贴贴抱抱充充电……",
        ),
        restoration_en="I feel so sad and wronged today—come comfort me and listen!",
        prosody_tag="低沉拖长颤抖呜咽",
    ),
    IntentInfo(
        id=21, key="yowl_tired", mood_id=5, mood_key="yowl", sub_idx=1,
        zh_name="加班心累/疲惫叹气", en_name="Exhausted / Stressed Sigh", emoji="😮‍💨",
        semantic_desc_zh="今天加班写周报工作好累好崩溃、压力好大精疲力尽、不想动了叹气吐槽生活辛苦",
        semantic_desc_en="Exhausted from overtime work and stress, burnt out, sighing and venting fatigue",
        restorations_zh=(
            "嗷呜——累瘫了压力好大，只想躺平摆烂什么都不管了……",
            "忙了一整天精疲力尽，让我大声叹口气发泄一下！",
        ),
        restoration_en="I'm completely exhausted and stressed out—just need to vent and collapse!",
        prosody_tag="浑厚下沉长调叹嚎",
    ),
    IntentInfo(
        id=22, key="yowl_pain", mood_id=5, mood_key="yowl", sub_idx=2,
        zh_name="惊吓不安/身体不适求助", en_name="Startled / Discomfort Distress", emoji="🚑",
        semantic_desc_zh="吓一跳好害怕、打雷鞭炮吸尘器吓到了、肚子疼不舒服难受焦虑、需要赶紧检查照顾",
        semantic_desc_en="Startled, scared by loud noises, anxious, or feeling physically unwell and asking for help",
        restorations_zh=(
            "吓死我了/有点不舒服！好焦虑不安，快过来看看我怎么了！",
            "这声音太吓人了，快保护我检查一下有没有事！",
        ),
        restoration_en="I'm scared or feeling unwell—please come check on me right away!",
        prosody_tag="尖锐拉长高亢哀鸣",
    ),
    IntentInfo(
        id=23, key="yowl_night", mood_id=5, mood_key="yowl", sub_idx=3,
        zh_name="深夜精力过剩/客厅独唱", en_name="Midnight Restless Yowling", emoji="🌙",
        semantic_desc_zh="半夜三点睡不着觉、精力过剩满屋子嚎叫开演唱会、深夜发情躁动不安呼唤",
        semantic_desc_en="Restless at 3 AM, bursting with midnight energy, singing loud yowls in the living room",
        restorations_zh=(
            "半夜睡不着觉精力爆棚，整栋楼都得听我深情独唱！",
            "呜嗷——现在是凌晨客厅演唱会时间，都别睡起来嗨！",
        ),
        restoration_en="Wide awake at 3 AM with restless energy—time for my midnight solo!",
        prosody_tag="高共鸣起伏长嚎",
    ),
    # --- 6: WARNING / DEFENSE (24..27) ---
    IntentInfo(
        id=24, key="warn_furniture", mood_id=6, mood_key="warning", sub_idx=0,
        zh_name="不许抓沙发/碰键盘电线", en_name="Don't Scratch Sofa or Touch Gear", emoji="🛋️",
        semantic_desc_zh="不许抓沙发抓窗帘、把沙发抓了个大洞、别踩键盘咬数据线电线、严厉制止破坏家具电器",
        semantic_desc_en="Stop scratching the sofa or curtains, don't touch the keyboard or chew cables",
        restorations_zh=(
            "严厉警告！不许再抓沙发碰键盘咬电线了，立刻停爪！",
            "你看沙发被抓成什么样了？再碰一下试试看！",
        ),
        restoration_en="Stop scratching the sofa and stay off my keyboard and cables right now!",
        prosody_tag="尖锐短促制止哈气",
    ),
    IntentInfo(
        id=25, key="warn_knock", mood_id=6, mood_key="warning", sub_idx=1,
        zh_name="打翻花盆水杯/闯祸训斥", en_name="Scolding for Knocking Things Over", emoji="🪴",
        semantic_desc_zh="谁把桌上的花盆推下去了、打碎杯子推倒水杯垃圾桶、闯祸搞破坏被现场抓包质问训斥",
        semantic_desc_en="Scolding after knocking over a flowerpot, breaking a cup, or causing a mess",
        restorations_zh=(
            "谁干的好事？把桌上的花盆水杯推下去还想装无辜！",
            "闯大祸了！站好接受批评，不许再往桌下推东西！",
        ),
        restoration_en="Who knocked the flowerpot and cup off the table? Stand still for a scolding!",
        prosody_tag="强硬双段警告训斥音",
    ),
    IntentInfo(
        id=26, key="warn_boundary", mood_id=6, mood_key="warning", sub_idx=2,
        zh_name="站住别过来/保持距离", en_name="Stop! Back Off & Keep Distance", emoji="🚧",
        semantic_desc_zh="警告你站住不许跑、别过来退后两步、保持安全距离、离陌生东西远点、不要靠近",
        semantic_desc_en="Freeze, don't run, stay back, keep a safe distance and don't come closer",
        restorations_zh=(
            "哈——站住别动！退后保持安全距离，不许再靠近一步！",
            "警告你停下别乱跑，现在立刻原地立正！",
        ),
        restoration_en="Hiss—freeze right there! Back off and keep your distance!",
        prosody_tag="持续高频宽带嘶嘶哈气",
    ),
    IntentInfo(
        id=27, key="warn_no_treat", mood_id=6, mood_key="warning", sub_idx=3,
        zh_name="犯错扣罐头/没收零食惩罚", en_name="No Treats Tonight / Grounded", emoji="🚫",
        semantic_desc_zh="今天别想吃罐头了、扣你半罐头没收今天的小鱼干冻干、再犯错就不给零食了、取消奖励惩罚",
        semantic_desc_en="No tuna treats or canned food tonight as punishment for misbehaving",
        restorations_zh=(
            "别想吃罐头了！今天犯错扣掉全部冻干和零食作为惩罚！",
            "再调皮今晚的罐头和小鱼干直接没收取消！",
        ),
        restoration_en="No canned food or tuna treats for you tonight—your snacks are revoked!",
        prosody_tag="低沉严厉短警告音",
    ),
    # --- 7: ANGRY / FIGHTING (28..31) ---
    IntentInfo(
        id=28, key="angry_fight", mood_id=7, mood_key="angry", sub_idx=0,
        zh_name="忍无可忍/算总账干一架", en_name="Last Straw / Settling the Score", emoji="🥊",
        semantic_desc_zh="忍你很久了今天必须算总账、高低跟你干一架掰头、彻底爆发全面开火",
        semantic_desc_en="Had enough for too long, settling the score today, ready for a full-blown fight",
        restorations_zh=(
            "忍你很久了！今天必须算总账，高低跟你干这一架！",
            "彻底惹毛我了，谁拦着都不好使，直接开火！",
        ),
        restoration_en="I've had enough—we're settling the score and fighting right now!",
        prosody_tag="低频胸腔轰鸣低吼+怒嚎",
    ),
    IntentInfo(
        id=29, key="angry_territory", mood_id=7, mood_key="angry", sub_idx=1,
        zh_name="滚出地盘/护食驱赶", en_name="Get Out of My Territory!", emoji="🚩",
        semantic_desc_zh="滚出我的地盘、出去别进我房间、护食驱赶外来入侵者、这片地方归我管",
        semantic_desc_en="Get out of my territory, leave this room, aggressive territorial defense",
        restorations_zh=(
            "呜嗷——滚出我的地盘！这片地方归我管，立刻离开！",
            "护食警告！别打我领地的主意，马上给我出去！",
        ),
        restoration_en="Get out of my territory right now—this space is mine!",
        prosody_tag="粗粝低沉持续咆哮",
    ),
    IntentInfo(
        id=30, key="angry_night_zoom", mood_id=7, mood_key="angry", sub_idx=2,
        zh_name="凌晨跑酷吵醒/彻底发火", en_name="Furious Over 3 AM Chaos", emoji="💢",
        semantic_desc_zh="天天凌晨三点在我脸上跑酷蹦迪吵得没法睡觉、半夜拆家彻底把人逼疯发火怒吼",
        semantic_desc_en="Furious about 3 AM zoomies on my face ruining sleep, losing temper completely",
        restorations_zh=(
            "天天凌晨三点在脸上跑酷蹦迪，彻底把我逼疯了！",
            "半夜拆家不让睡觉，忍无可忍彻底发火啦！",
        ),
        restoration_en="3 AM zoomies on my face every night—I'm losing my temper!",
        prosody_tag="高频爆裂愤怒撕叫",
    ),
    IntentInfo(
        id=31, key="angry_betray", mood_id=7, mood_key="angry", sub_idx=3,
        zh_name="气死我了/彻底炸毛抗议", en_name="Fuming Mad / Puffed-Up Fury", emoji="🔥",
        semantic_desc_zh="气死我了彻底炸毛、超级生气暴躁、被惹急了非常愤怒绝不妥协、强烈抗议",
        semantic_desc_en="Fuming mad, puffed-up tail fury, intensely angry and refusing to back down",
        restorations_zh=(
            "气死我了！彻底炸毛进入暴躁模式，现在谁都别惹我！",
            "真的太生气了！浑身炸毛提出最强烈抗议！",
        ),
        restoration_en="I'm fuming mad and totally puffed up—do not mess with me!",
        prosody_tag="双峰强烈咆哮怒吼",
    ),
)

MOOD_BY_KEY = {m.key: m for m in MOODS}
MOOD_BY_ID = {m.id: m for m in MOODS}
NUM_MOODS = len(MOODS)

INTENT_BY_KEY = {i.key: i for i in INTENTS}
INTENT_BY_ID = {i.id: i for i in INTENTS}
NUM_INTENTS = len(INTENTS)

CATSOUND_V2_MAP = {
    "happy": "affection",
    "resting": "affection",
    "mothercall": "affection",
    "mother call": "affection",
    "huntingmind": "hunting",
    "hunting": "hunting",
    "mating": "yowl",
    "paining": "yowl",
    "warning": "warning",
    "defense": "warning",
    "angry": "angry",
    "fighting": "angry",
}

CATMEOWS_PREFIX_MAP = {
    "F": "food",
    "B": "brushing",
    "I": "isolation",
}


def compute_mood_acoustic_stats(records: list[dict]) -> dict[int, dict[str, list[float]]]:
    """Compute per-mood median & IQR for acoustic dims (dur, rms, high_r, f0, slope) to build balanced 4-way prosodic sub-clusters."""
    by_mood: dict[int, list[np.ndarray]] = {m.id: [] for m in MOODS}
    for r in records:
        mid = int(r.get("mood_id", -1))
        if 0 <= mid < NUM_MOODS:
            ac = r["acoustic"]
            arr = ac.numpy() if hasattr(ac, "numpy") else np.asarray(ac, dtype=np.float32)
            by_mood[mid].append(arr)
    stats: dict[int, dict[str, list[float]]] = {}
    for mid, arrs in by_mood.items():
        if not arrs:
            stats[mid] = {"med": [0.0] * 16, "std": [1.0] * 16}
            continue
        mat = np.stack(arrs, axis=0)
        med = np.median(mat, axis=0)
        std = np.std(mat, axis=0) + 1e-5
        stats[mid] = {"med": med.tolist(), "std": std.tolist()}
    return stats


def assign_prosodic_sub_intent(mood_id: int, acoustic_vec: np.ndarray, mood_stats: dict[int, dict[str, list[float]]]) -> int:
    """Physically grounded assignment of a real cat utterance into 1 of 4 acoustic-prosodic sub-intents inside its parent mood.

    Uses standardized 16-d acoustic dimensions:
      [0] duration, [1] rms_mean, [2] rms_std (burstiness/multi-syllable),
      [4] centroid, [7] low_ratio, [9] high_ratio, [11] f0, [14] pitch_slope.
    Each sub_idx (0..3) corresponds to a genuinely distinct, learnable acoustic quadrant so
    MiniMeowGPT v4 produces 32 audibly distinct vocalizations and CatSemanticDecoder recovers them!
    """
    st = mood_stats.get(mood_id)
    if st is None:
        return mood_id * 4
    med = np.asarray(st["med"], dtype=np.float32)
    std = np.asarray(st["std"], dtype=np.float32)
    z = (np.asarray(acoustic_vec, dtype=np.float32) - med) / std

    dur_z = float(z[0])
    rms_z = float(z[1])
    burst_z = float(z[2])
    cent_z = float(z[4])
    low_z = float(z[7])
    high_z = float(z[9])
    f0_z = float(z[11])
    slope_z = float(z[14])

    # Score each of the 4 physical archetypes (0..3) tailored to each mood's ethology:
    if mood_id == 0:  # food: 0=meal(steady mid), 1=treat(bright rising short), 2=water(soft low), 3=urgent(loud long/bursty)
        scores = [
            -0.5 * abs(f0_z) - 0.4 * abs(dur_z) + 0.3 * rms_z,
            0.75 * f0_z + 0.70 * slope_z - 0.55 * dur_z,
            -0.75 * rms_z - 0.45 * f0_z - 0.35 * burst_z,
            0.70 * rms_z + 0.65 * dur_z + 0.55 * burst_z,
        ]
    elif mood_id == 1:  # brushing: 0=chin(warm low/purr), 1=brush(steady mid), 2=enough(short falling), 3=bath(long loud high)
        scores = [
            0.70 * low_z - 0.40 * high_z - 0.35 * rms_z,
            -0.5 * abs(dur_z) - 0.4 * abs(slope_z) + 0.25 * cent_z,
            -0.70 * dur_z - 0.75 * slope_z + 0.35 * high_z,
            0.80 * dur_z + 0.60 * rms_z + 0.55 * f0_z,
        ]
    elif mood_id == 2:  # isolation: 0=door(high bursty), 1=miss(long low), 2=where(rising slope), 3=play(short lively)
        scores = [
            0.60 * f0_z + 0.60 * burst_z + 0.35 * rms_z,
            0.80 * dur_z - 0.55 * f0_z + 0.40 * low_z,
            0.85 * slope_z + 0.35 * cent_z - 0.25 * dur_z,
            -0.75 * dur_z + 0.45 * cent_z + 0.40 * burst_z,
        ]
    elif mood_id == 3:  # affection: 0=greet(rising bright trill), 1=sleep(low deep purr), 2=praise(warm mid), 3=forgive(long soft falling)
        scores = [
            0.75 * f0_z + 0.75 * slope_z + 0.35 * cent_z,
            0.85 * low_z - 0.70 * f0_z - 0.45 * high_z,
            -0.45 * abs(f0_z) + 0.45 * rms_z - 0.35 * dur_z,
            0.65 * dur_z - 0.65 * slope_z - 0.45 * rms_z,
        ]
    elif mood_id == 4:  # hunting: 0=bird(high rapid ekekek), 1=bug(short sharp high), 2=toy(loud energetic), 3=stalk(quiet soft)
        scores = [
            0.75 * burst_z + 0.65 * high_z + 0.40 * dur_z,
            -0.75 * dur_z + 0.65 * f0_z + 0.50 * cent_z,
            0.80 * rms_z + 0.35 * f0_z - 0.25 * low_z,
            -0.85 * rms_z + 0.45 * low_z - 0.35 * burst_z,
        ]
    elif mood_id == 5:  # yowl: 0=sad(low soft), 1=tired(falling deep), 2=pain(high sharp loud), 3=night(long resonant burst)
        scores = [
            -0.60 * rms_z + 0.55 * low_z - 0.35 * high_z,
            -0.75 * slope_z + 0.55 * low_z - 0.35 * f0_z,
            0.80 * f0_z + 0.60 * high_z + 0.45 * rms_z,
            0.85 * dur_z + 0.55 * rms_z + 0.45 * burst_z,
        ]
    elif mood_id == 6:  # warning: 0=furniture(short sharp), 1=knock(bursty loud), 2=boundary(long high hiss), 3=no_treat(low stern)
        scores = [
            -0.75 * dur_z + 0.55 * high_z + 0.35 * rms_z,
            0.75 * burst_z + 0.65 * rms_z - 0.25 * low_z,
            0.70 * dur_z + 0.80 * high_z + 0.40 * cent_z,
            0.80 * low_z - 0.65 * high_z - 0.35 * f0_z,
        ]
    else:  # angry: 0=fight(low loud), 1=territory(long deep growl), 2=night_zoom(high explosive), 3=betray(bursty peak)
        scores = [
            0.70 * rms_z + 0.55 * low_z - 0.30 * dur_z,
            0.80 * dur_z + 0.65 * low_z - 0.55 * f0_z,
            0.80 * f0_z + 0.70 * high_z + 0.40 * cent_z,
            0.80 * burst_z + 0.55 * rms_z + 0.35 * slope_z,
        ]

    sub_idx = int(np.argmax(scores))
    return mood_id * 4 + sub_idx


def moods_as_dicts() -> list[dict]:
    return [asdict(m) for m in MOODS]


def intents_as_dicts() -> list[dict]:
    return [asdict(i) for i in INTENTS]


# Natural per-intent prosodic envelope: (min_frames, max_frames, semitone_shift, gain_scale)
# Mirrors the exact real-cat acoustic archetypes in assign_prosodic_sub_intent so each of the
# 32 communicative meanings speaks with its authentic duration, pitch height, and vocal intensity!
INTENT_PROSODY_CONTROL: dict[str, tuple[int, int, float, float]] = {
    # Food (0..3)
    "food_meal":        (52,  86,  0.0, 0.92),
    "food_treat":       (30,  58, +2.4, 0.90),
    "food_water":       (34,  66, -1.6, 0.58),
    "food_urgent":      (86, 136, +1.0, 1.00),
    # Brushing / Grooming (4..7)
    "groom_chin":       (48,  84, -2.0, 0.72),
    "groom_brush":      (48,  80,  0.0, 0.88),
    "groom_enough":     (28,  54, -1.2, 0.92),
    "groom_bath":       (88, 136, +2.0, 1.00),
    # Isolation / Calling (8..11)
    "iso_door":         (54,  92, +1.8, 0.96),
    "iso_miss":         (86, 136, -2.0, 0.82),
    "iso_where":        (48,  82, +1.4, 0.88),
    "iso_play":         (30,  56, +1.2, 0.94),
    # Affection / Purr (12..15)
    "aff_greet":        (42,  76, +2.4, 0.92),
    "aff_sleep":        (82, 132, -2.6, 0.80),
    "aff_praise":       (46,  80,  0.0, 0.94),
    "aff_forgive":      (78, 124, -1.2, 0.62),
    # Hunting (16..19)
    "hunt_bird":        (76, 124, +1.5, 0.94),
    "hunt_bug":         (28,  54, +2.6, 0.92),
    "hunt_toy":         (48,  84, +0.8, 1.00),
    "hunt_stalk":       (44,  78, -1.5, 0.56),
    # Yowl / Distress (20..23)
    "yowl_sad":         (54,  92, -2.0, 0.62),
    "yowl_tired":       (48,  80, -2.2, 0.78),
    "yowl_pain":        (56,  96, +2.8, 0.98),
    "yowl_night":       (92, 142, +0.5, 1.00),
    # Warning / Defense (24..27)
    "warn_furniture":   (28,  54, +1.4, 0.95),
    "warn_knock":       (54,  92,  0.0, 1.00),
    "warn_boundary":    (84, 134, +1.6, 0.96),
    "warn_no_treat":    (40,  72, -2.4, 0.84),
    # Angry / Fighting (28..31)
    "angry_fight":      (50,  86, -2.2, 0.98),
    "angry_territory":  (88, 138, -2.6, 0.94),
    "angry_night_zoom": (36,  66, +2.5, 0.98),
    "angry_betray":     (68, 114, +0.8, 1.00),
}

