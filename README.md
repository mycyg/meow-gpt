# 🐱 Mini MeowGPT v2.0 × Qwen3-Embedding-0.6B · 赛博猫语原意互译 & Android 全离线 App

> 在本地 Apple Silicon（MPS）端到端训练的 **「人话 ⇄ 猫语」32 细粒度原意双向语音模型**，内置 **真实 28 层 `Qwen3-Embedding-0.6B`（放弃弱词袋蒸馏！）**、**长对话上下文感知 + 多轮记忆**、**长音频时间轴分段盲听还原** 与 **录音棚级高信噪比降噪（Studio-Clean）**。同时提供 **macOS 本地 Web 交互台** 与 **100% 手机端侧离线运行的 Android Release APK**。

---

## ✨ v2.0 核心突破与实测指标

| 能力 / 基准评测 | v1.0（词袋蒸馏 + 8 情绪） | **v2.0（真 Qwen3-Embedding-0.6B + 32 原意）** |
|---|---|---|
| **刁钻语义理解（否定/反讽/隐喻/双语）** | 3/8（38%） | **桌面端 10/10（100%） · 手机端 INT4 8/8（100%）** |
| **猫语原意还原粒度** | 仅 8 类粗情绪 | **32 类细粒度猫语原意 + 1024 维连续语义空间对齐** |
| **CatSemanticDecoder v4 未见真猫验证集** | 8 类 79.2% Macro-F1 | **8 类 83.1% Macro-F1 · 32 原意 Top-1 76.2% / Top-2 85.1% · 语义余弦 0.867** |
| **刁钻句人→猫→人回译（桌面端）** | — | **8 情绪 Top-1 90% / Top-2 100% · 32 原意 Top-2 50%**（高于随机 16×） |
| **Android 端侧纯离线 ONNX 流水线** | 2.2 MB 词袋蒸馏 | **真 28 层 Qwen3-Embedding-0.6B INT4（439 MB，81 ms CPU）+ 32 原意 KV-Cache，单句 ~957 ms** |
| **长对话 & 长音频支持** | 限 6 句、孤立编码、音频截断 3.2 s | **支持 10–12 句长段上下文编码 + 6 轮对话记忆 + 长音频暂停点自动切段逐段盲听还原（75.0 dB）** |

> 🔬 **关于「猫叫还原原意」的诚实边界**：
> 本项目**绝不使用**超声波隐藏水印/隐写术“作弊”，所有原意还原完全依靠 **32 类细粒度猫科声学韵律原型（音高、音调斜率、时长、连叫节奏、能量包络）+ EnCodec 神经声学特征 + 1024 维 `Qwen3-Embedding-0.6B` 连续语义对齐**。因此它不仅能盲听回译模型生成的猫语，更能听懂家里**真实猫咪**的细粒度诉求（如“想要冻干零食” vs “正餐开罐”、“求开门” vs “找人在哪”、“不许抓沙发” vs “站住保持距离”、“窗外有小鸟咔咔叫” vs “钻被窝取暖睡觉”）。

---

## 🧠 系统架构（Desktop & Android 同源全栈）

1. **真实 `Qwen/Qwen3-Embedding-0.6B` 语境语义编码器（零词袋妥协）**：
   - 桌面端直接运行 `bfloat16` 原版；Android 端以 **INT4 `MatMulNBits` + 逐行 INT8 词表（439.5 MB，Opset 17）+ 纯 Kotlin 零误差字节级 BPE 分词器（`QwenBpeTokenizer.kt`）** 全离线运行，单句编码仅 **~81 ms**。
   - 采用中心化去枢纽偏置（Hubness Debiasing）+ `0.80 当前句 + 0.20 前文对话语境` 滑窗融合，精准理解否定（*“今天别想吃罐头了！谁把花盆推下去的？”*）、隐喻（*“开米其林三星晚宴 / 打理皮大衣”*）与长句反转。
2. **Mini MeowGPT v4（13.92M 参数，Vocab 1073）**：
   - 6 层 RoPE + SwiGLU 延迟模式（Delay Pattern）自回归音频 Transformer，在录音棚高信噪比语料上微调，支持 **8 大情绪 + 32 细粒度原意条件 Token** 与 **双轮续写对线**，端侧提供统一 Prefill + Decode **KV-Cache**（`14.23 MB INT8`）。
3. **CatSemanticDecoder v4（1.34M 参数，端侧 `1.41 MB INT8`）**：
   - 多尺度 1D 卷积 + 注意力统计池化 + 16 维声学韵律特征，联合输出 **8 类情绪概率 + 32 类细粒度原意概率 + 1024 维 `Qwen3-Embedding` 对齐语义向量**，用于闭环回译验真与长音频时间轴盲听还原。
4. **MeowCodec（`facebook/encodec_24khz`，3.0 kbps RVQ-4）+ Studio-Clean 降噪**：
   - 55 Hz–7.8 kHz 零相移带通 + Wiener 谱降噪 + 软静音门限（桌面 Python 与 Android 纯 Kotlin `AudioDSP.kt` 双端对齐）。

---

## 📱 安装 Android 全离线 Release APK（v2.0.0）

1. 前往本仓库 **GitHub Releases** 下载已签名完整离线安装包：
   - **`MeowGPT-v2.0.0-Qwen3-arm64.apk`**（**488 MB**，内含完整 **28 层真 `Qwen3-Embedding-0.6B` INT4** + `Mini MeowGPT v4` + `CatSemanticDecoder v4` + `EnCodec 24kHz`，支持 Android 8.0+ / API 26+ `arm64-v8a` 手机，建议 6 GB+ 内存）。
2. 安装后授予麦克风录音权限，**全程断网可用**：
   - **🗣️ 人猫互译**：支持 10 句长段上下文反转翻译 + 6 轮对话记忆 + 盲听 WAV 逐段原意时间轴还原；点击录音实时听懂真猫的 32 类细粒度原意。
   - **🎛️ 情绪生成**：按 8 类情绪与温度/CFG 自由生成单声/多声猫叫并导出分享 WAV。
   - **💬 赛博对线**：听懂主子原意后，结合多轮对话记忆用 KV-Cache 实时续写猫语隔空回话。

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
