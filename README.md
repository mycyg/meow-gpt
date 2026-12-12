# 🐱 Mini MeowGPT v2.0 × Qwen3-Embedding-0.6B · 赛博猫语双向翻译机 & Android 全离线 App

> 在 Apple Silicon（MPS）上端到端训练的 **「人话 ⇄ 猫语」32 原意双向跨模态语音玩具**，直接把 **真实 28 层 `Qwen3-Embedding-0.6B` INT4** + **自回归延迟模式猫语大模型 `Mini MeowGPT v4`** + **`EnCodec 24kHz` 神经声码器** + **32 原意声学解码器** 塞进了手机本地——**完全离线、纯手机算力、零云端费用**。

> ⚠️ **先说在前面：本项目纯属硬核整活与技术娱乐，翻译不准是完全正常的！**
> 1. **主子的心思 AI 也猜不透**：猫咪发声本质上是情绪、诉求与韵律信号，并不存在类似人类语言的严密语法与词汇表。本项目通过声学韵律特征 + 语义对齐模型把人话/猫叫映射到 32 种常见猫语场景与 1024 维语义空间，出现“鸡同鸭讲”“离谱脑补”或“回译漂移”都非常正常，请当成一个好玩的端侧多模态 AI 玩具来体验 😂
> 2. **善待家里真猫**：切勿对着真实猫咪大音量或循环播放「警戒哈气 / 炸毛对线」类音频，避免引起猫咪紧张或应激！
> 3. **非商业开源声明**：代码开源供个人学习与娱乐交流，**未经作者本人书面同意，严禁任何形式的商业化用途**（详见文末许可说明）。

---

## 🗺️ 完整技术路线与踩坑演进（Technical Roadmap）

这并不是一个“调 API + 播预录猫叫”的套壳玩具，而是从全网数据采集、神经音频编码、端到端训练到手机端侧量化部署完整手搓出来的多模态音频系统：

```mermaid
flowchart LR
    A["🗣️ 人类长对话 / 多轮记忆"] --> B["🧠 真 Qwen3-Embedding-0.6B<br/>(Desktop bf16 / Android INT4 81ms)<br/>去枢纽偏置 + 上下文滑窗编码"]
    B --> C["🎯 32 细粒度猫语原意<br/>+ 1024维语义向量"]
    C --> D["🐱 Mini MeowGPT v4 (13.9M)<br/>Delay-Pattern 4-RVQ Transformer<br/>(Android 统一 KV-Cache)"]
    D --> E["🔊 EnCodec 24kHz 解码<br/>+ 零相移带通/谱降噪"]
    E --> F["👂 CatSemanticDecoder v4<br/>(8情绪 + 32原意 + 1024维语义)"]
    F -- "🔁 Cycle-Consistency 回译闭环验真<br/>不满意自动重采样" --> D
    F --> G["📜 长音频停顿切段<br/>逐段盲听还原原意时间轴"]
```

### 从 v1 到 v4 的四次核心迭代（附真实踩坑记录）

| 版本阶段 | 遇到什么真实问题？ | 怎么用工程与算法解决的？ |
|---|---|---|
| **v1 · 从零跑通猫语 AudioLM** | 全网开源猫叫数据集（`liladhii` 等）存在高达 **3.8× 重复循环拼接**；AudioLM 用文本式全局 `repetition_penalty` 会导致金属蜂鸣，不用则会陷入 EnCodec 单 Token 死循环。 | 1. 聚合 7 大开源与视频猫叫来源（CatMeows、CatSound V2、ESC-50、Meow-10K、视频切片等），做声学包络指纹去重。<br>2. 在 `facebook/encodec_24khz`（3.0 kbps，4 层 RVQ，75 Hz）上训练 6 层 RoPE+SwiGLU **延迟模式 Transformer**，设计**连续游程防卡死衰减 + 粗细码本分层温度/CFG 采样**。 |
| **v2 · 跨模态人猫互译** | 单纯离散情绪只能“点按钮放猫叫”，没法直接拿自然语言跟猫互译。 | 接入 `Qwen/Qwen3-0.6B`：人→猫采用 `Qwen3 隐状态 → 2 层 Perceiver Bridge → Mini MeowGPT`；猫→人采用 `AudioToQwenProjector + 原生 PyTorch LoRA (r=16)`。 |
| **v3 · 录音棚降噪 + 多猫叫连说 + 回译闭环** | 实测反馈两大致命体验问题：① YouTube 语料引入底噪嘶嘶声；② 每次只叫一声；③ 生成长音频后位置 0 情绪条件被稀释导致回译跑偏。 | 1. 过滤 SNR < 22 dB 嘈杂片段，合成 1,334 条 2–4 声连叫链微调，全链路加入 **55 Hz–7.8 kHz 零相移带通 + Wiener 谱降噪 + 软静音门限**（实测 SNR 提至 36–95 dB）。<br>2. 引入 **情绪锁定黄金窗（0.85–1.6 s）+ Cycle-Consistency 回译守护**，不达标自动重采样。 |
| **v4 / App v2.0 · 干掉词袋蒸馏 + 32 原意还原 + 长对话对齐** | ① 最初给手机做了 2.2 MB 词袋蒸馏对齐器，在否定/反讽/隐喻句（如“今天别想吃罐头了！谁把花盆推下去的？”）上准确率暴跌到 **38%**；<br>② 8 类情绪太粗，没法还原具体原意；<br>③ 长对话孤立编码且回译截断在 3.2 秒。 | 1. **手机算力够用，直接上真大模型！** 把 28 层 **`Qwen3-Embedding-0.6B`** 量化为 **INT4 `MatMulNBits` + 逐行 INT8 词表（439.5 MB，Opset 17）**，配合手写纯 Kotlin 零误差 Qwen3 BPE 分词器，手机 CPU 仅需 **~81 ms**，刁钻句准确率飙升至 **100%**！<br>2. 扩展 **8 情绪 × 4 物理韵律原型 = 32 细粒度猫语原意**，联合训练 `CatSemanticDecoder v4`（8 情绪 + 32 原意 + 1024 维对比语义空间）与 `MiniMeowGPT v4`（Vocab 1073，原生支持 32 原意 Token）。<br>3. 长文本支持 10–12 句上下文滑窗 + 6 轮对话记忆；长音频按自然停顿自动切段，盲听还原完整剧情时间轴。 |

| **v4.1 / App v2.1 · 录音棚零底噪 + 真猫哈气/呼噜 + 加长多声连叫** | 真机实测发现三个体验痛点：① v4 误混入未清洗 `Meow-10K` 环境/猫砂底噪且 Android 端缺 STFT 谱降噪；② 单句帧窗过短；③ `warning` 缺少真实爆炸式哈气。 | 1. **100% 人工试听把关录音棚语料**：剔除 `Meow-10K` 噪杂/猫砂音与 6dB 噪声片段，专用 13 条真实哈气 + 11 条真实呼噜 + 2,775 条 2–4 声连叫链微调（LM loss 从 `3.71` 暴降至 **`2.88`**）。<br>2. **Android 端纯 Kotlin STFT Wiener 谱降噪 + 哈气保护模式**：`AudioDSP.kt` 完整实现 512 点 75% 重叠 STFT 维纳滤波（<12ms）；普通猫叫强力去嘶嘶底噪（平均 42–80 dB），`warning` 自动切换哈气保护模式保留清脆“哈——！”爆发力。<br>3. 每句自动生成 **1.8–3.4 秒** 2–4 声连叫/连哈，手机端 **8 情绪 Top-1 100% / 32 原意 Top-2 88%**！ |

---

## ✨ v2.1 实测基准指标（透明公开，不吹不黑）

| 能力 / 基准评测 | v1.0（词袋蒸馏） | v2.0（初版真 Qwen3） | **v2.1（录音棚降噪 + 真哈气/呼噜 + 长句）** |
|---|---|---|---|
| **刁钻语义理解（否定/反讽/隐喻/双语）** | 3/8（38%） | 100% | **桌面端 10/10（100%） · 手机端 INT4 8/8（100%）** |
| **CatSemanticDecoder 验证集（8情绪 / 32原意）** | 8类 79.2% F1 | 83.1% / Top-2 85.1% | **8类 97.0% Macro-F1 · 32原意 Top-1 83.9% / Top-2 94.5% · 语义余弦 0.913** |
| **桌面端刁钻句人→猫→人回译** | — | 32原意 Top-2 50% / 24 dB | **32原意 Top-1 60% / Top-2 90% · 8情绪 Top-2 100% · 一致度 78.7% · SNR 52.7 dB** |
| **Android 纯离线 ONNX 刁钻句回译** | 2.2MB 词袋 | 8情绪 75% / 28 dB | **8情绪 Top-1 100% (8/8) · 32原意 Top-2 88% (7/8) · 一致度 72.1% · SNR 42.1 dB** |
| **单句长度 & 5 幕长对话实测** | ~1.1 s | 6.66 s / 53.5% | **单句 1.9–3.5 s 多声连叫/连哈 · 5 幕长对话 14.57 s / 一致度 75.2% / SNR 91.9 dB** |

> 🔬 **关于「原意还原」的技术诚实说明**：本项目**绝不搞**超声波隐藏水印/隐写术“作弊”——猫叫音频里没有任何隐藏数字编码，全部回译还原都纯粹靠神经网络从真实声学波形与韵律里“盲听”解码。因此同一大类下的近义原意（如“正餐罐头”与“急促催饭”）在单句盲听时偶有漂移属于声学信息通道的物理常态，纯属正常现象！

---

## 📱 安装 Android 全离线 Release APK（v2.1.0）

1. 前往本仓库 **GitHub Releases** 下载最新已签名完整离线安装包：
   - **`MeowGPT-v2.1.0-Qwen3-arm64.apk`**（**488 MB**，升级内置 **Kotlin STFT Wiener 谱降噪 + 哈气保护模式 + 真实猫哈气/呼噜 v4.1 模型 + 1.9–3.5s 多声连叫**，支持 Android 8.0+ / API 26+ `arm64-v8a` 手机，建议 6 GB+ 内存）。
2. 安装后授予麦克风录音权限，**全程断网可用、零云端接口**：
   - **🗣️ 人猫互译**：支持 10 句长段上下文反转翻译 + 6 轮对话记忆 + 盲听 WAV 逐段原意时间轴还原；点击录音实时听懂真猫的 32 类细粒度原意。
   - **🎛️ 情绪生成**：按 8 类情绪与温度/CFG 自由生成单声/多声猫叫并导出分享 WAV。
   - **💬 赛博对线**：听懂主子原意后，结合多轮对话记忆用 KV-Cache 实时续写猫语隔空回话。

### 端侧打包的 5 组纯离线 ONNX 模型清单（共 486.6 MB）
- `qwen3_embedding_int4.onnx`（439.51 MB）：真 28 层 `Qwen3-Embedding-0.6B`（INT4 `MatMulNBits` + 逐行 INT8 Embedding，Opset 17）+ `qwen3_vocab.json` / `qwen3_merges.txt`
- `meowgpt_kv.onnx`（14.23 MB INT8）：13.9M 参数 32 原意延迟模式 Transformer（统一 Prefill + Decode KV-Cache）
- `cat_semantic_decoder.onnx`（1.41 MB INT8）：8 情绪 + 32 原意 + 1024 维语义空间声学解码器
- `encodec_decoder.onnx`（15.69 MB INT8）& `encodec_encoder.onnx`（10.74 MB INT8）：24 kHz 神经音频编解码器

### 从源码自行构建 Android Release APK

```bash
# 1. 导出 v4 端侧 ONNX 模型套件（含真 Qwen3-Embedding-0.6B INT4 与 BPE 词表）
.venv/bin/python scripts/export_android_onnx_v4.py

# 2. 编译签名 Release APK（需 JDK 17 与 Android SDK API 35）
cd android
gradle assembleRelease
# 产物位置：android/app/build/outputs/apk/release/app-release.apk
```

---

## 💻 本地启动 macOS Web 交互台

```bash
uv venv .venv --python 3.12
uv pip install -p .venv/bin/python torch transformers soundfile scipy scikit-learn fastapi uvicorn yt-dlp onnx onnxruntime onnxscript

.venv/bin/uvicorn app:app --host 127.0.0.1 --port 8765
```

浏览器访问：`http://127.0.0.1:8765`

---

## 🔬 全流程训练与基准复现

本仓库**不包含**任何第三方原始音视频文件，可通过以下脚本一键拉取公开语料并复现全部模型与评测：

```bash
# 1. 拉取公开猫叫语料（CatMeows / CatSound V2 / ESC-50 / Meow-10K）与视频切片
.venv/bin/python scripts/collect_internet_meows.py 600
.venv/bin/python scripts/harvest_video_meows.py --preset

# 2. 提取 EnCodec Token 与训练 v3 录音棚基座
.venv/bin/python scripts/prepare_data.py
.venv/bin/python scripts/train_classifier.py
.venv/bin/python scripts/train_meowgpt.py
.venv/bin/python scripts/finetune_v3_clean_multi.py

# 3. 训练 v4 32-原意语义解码器 + MiniMeowGPT v4
.venv/bin/python scripts/train_semantic_decoder_v4.py
.venv/bin/python scripts/finetune_v4_semantic.py

# 4. 导出 Android v2.0 端侧模型并运行全套基准评测
.venv/bin/python scripts/export_android_onnx_v4.py
.venv/bin/python scripts/eval_v4_semantic_cycle.py
.venv/bin/python scripts/eval_mobile_onnx_v4.py
```

---

## ⚖️ 开源协议与禁止未经授权商业化声明

- **源代码**：遵循 **PolyForm Noncommercial License 1.0.0**（非商业开源许可）
- **自训练模型权重**：遵循 **CC BY-NC-SA 4.0**
- **严禁商业化条款**：允许个人学习、学术研究与非商业分享；**未经作者本人书面同意，禁止将本项目代码、模型权重或衍生应用用于任何直接或间接的商业用途**。
- **商业授权联系**：`mycyg` · `mycyg1994@gmail.com`（详见 [LICENSE](LICENSE) 与 [COMMERCIAL_LICENSE.md](COMMERCIAL_LICENSE.md)）。
