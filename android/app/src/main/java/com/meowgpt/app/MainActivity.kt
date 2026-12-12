package com.meowgpt.app

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.media.AudioTrack
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import com.meowgpt.app.ml.*
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import kotlin.math.*

private val BgDark = Color(0xFF0C0D11)
private val CardBg = Color(0xFF191C25)
private val ElevBg = Color(0xFF13151C)
private val BorderCol = Color(0x18FFFFFF)
private val TextHi = Color(0xFFF3F4F8)
private val TextDim = Color(0xFF9AA2B6)
private val Amber = Color(0xFFF59E0B)
private val Coral = Color(0xFFFB7185)
private val Cyan = Color(0xFF38BDF8)
private val Mint = Color(0xFF34D399)

class MainActivity : ComponentActivity() {
    private lateinit var engine: MeowOnnxEngine
    private var activeTrack: AudioTrack? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        engine = MeowOnnxEngine(applicationContext)

        setContent {
            MaterialTheme(
                colorScheme = darkColorScheme(
                    background = BgDark,
                    surface = CardBg,
                    primary = Amber,
                    secondary = Cyan,
                    onBackground = TextHi,
                    onSurface = TextHi,
                )
            ) {
                MeowStudioApp(
                    engine = engine,
                    onPlayWav = { wav ->
                        try { activeTrack?.stop(); activeTrack?.release() } catch (_: Exception) {}
                        activeTrack = AudioDSP.playPcm24k(wav)
                    },
                    onShareWav = { wav, name ->
                        val f = AudioDSP.writeWavFile(wav, File(cacheDir, "wavs/$name"))
                        val uri = FileProvider.getUriForFile(this, "${packageName}.fileprovider", f)
                        val intent = Intent(Intent.ACTION_SEND).apply {
                            type = "audio/wav"
                            putExtra(Intent.EXTRA_STREAM, uri)
                            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                        }
                        startActivity(Intent.createChooser(intent, "分享猫语音频"))
                    },
                )
            }
        }
    }

    override fun onDestroy() {
        try { activeTrack?.stop(); activeTrack?.release() } catch (_: Exception) {}
        super.onDestroy()
    }
}

@Composable
fun MeowStudioApp(
    engine: MeowOnnxEngine,
    onPlayWav: (FloatArray) -> Unit,
    onShareWav: (FloatArray, String) -> Unit,
) {
    var ready by remember { mutableStateOf(false) }
    var initErr by remember { mutableStateOf<String?>(null) }
    var tab by remember { mutableIntStateOf(0) }
    var showLicense by remember { mutableStateOf(false) }

    LaunchedEffect(Unit) {
        withContext(Dispatchers.IO) {
            try {
                engine.init()
                ready = true
            } catch (e: Exception) {
                initErr = e.message ?: e.toString()
            }
        }
    }

    Scaffold(
        containerColor = BgDark,
        topBar = {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(ElevBg)
                    .statusBarsPadding()
                    .padding(horizontal = 16.dp, vertical = 12.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text("🐱", fontSize = 24.sp)
                    Spacer(Modifier.width(10.dp))
                    Column {
                        Text("Mini MeowGPT v2", fontWeight = FontWeight.ExtraBold, fontSize = 17.sp, color = TextHi)
                        Text("⚡ 真 Qwen3-0.6B INT4 · 32 原意全离线", fontSize = 11.sp, color = Mint, fontFamily = FontFamily.Monospace)
                    }
                }
                TextButton(onClick = { showLicense = true }) {
                    Text("协议/关于", color = TextDim, fontSize = 12.sp)
                }
            }
        },
        bottomBar = {
            NavigationBar(containerColor = ElevBg) {
                NavigationBarItem(
                    selected = tab == 0,
                    onClick = { tab = 0 },
                    icon = { Text("🗣️", fontSize = 18.sp) },
                    label = { Text("人猫互译", fontSize = 11.sp) },
                )
                NavigationBarItem(
                    selected = tab == 1,
                    onClick = { tab = 1 },
                    icon = { Text("🎛️", fontSize = 18.sp) },
                    label = { Text("情绪生成", fontSize = 11.sp) },
                )
                NavigationBarItem(
                    selected = tab == 2,
                    onClick = { tab = 2 },
                    icon = { Text("💬", fontSize = 18.sp) },
                    label = { Text("赛博对线", fontSize = 11.sp) },
                )
            }
        },
    ) { pad ->
        Box(modifier = Modifier.fillMaxSize().padding(pad)) {
            when {
                initErr != null -> {
                    Column(Modifier.align(Alignment.Center).padding(24.dp), horizontalAlignment = Alignment.CenterHorizontally) {
                        Text("⚠️ 模型加载失败", color = Coral, fontWeight = FontWeight.Bold, fontSize = 16.sp)
                        Spacer(Modifier.height(8.dp))
                        Text(initErr!!, color = TextDim, fontSize = 12.sp)
                    }
                }
                !ready -> {
                    Column(Modifier.align(Alignment.Center), horizontalAlignment = Alignment.CenterHorizontally) {
                        CircularProgressIndicator(color = Amber)
                        Spacer(Modifier.height(14.dp))
                        Text("正在加载本地真 Qwen3-Embedding-0.6B INT4 + 猫语大模型...", color = TextDim, fontSize = 13.sp)
                        Text("Qwen3-0.6B INT4 · 32-Intent MeowGPT KV · EnCodec · SemanticDecoder", color = Color(0xFF666E82), fontSize = 10.5.sp, fontFamily = FontFamily.Monospace)
                    }
                }
                else -> {
                    when (tab) {
                        0 -> TranslateTab(engine, onPlayWav, onShareWav)
                        1 -> GenerateTab(engine, onPlayWav, onShareWav)
                        else -> ConverseTab(engine, onPlayWav, onShareWav)
                    }
                }
            }
        }
    }

    if (showLicense) {
        AlertDialog(
            onDismissRequest = { showLicense = false },
            containerColor = CardBg,
            title = { Text("🐱 Mini MeowGPT · 开源非商业声明", fontSize = 16.sp, fontWeight = FontWeight.Bold) },
            text = {
                Text(
                    "本应用所有神经网络（28 层真 Qwen3-Embedding-0.6B INT4、13.9M 32 原意 Mini MeowGPT v4 KV-Cache、32 原意声学解码器、EnCodec 24kHz）全部 100% 在手机本地离线运行，零数据上传。\n\n" +
                    "• 源代码：PolyForm Noncommercial 1.0.0\n" +
                    "• 模型权重：CC BY-NC-SA 4.0\n" +
                    "• 严禁未经作者书面同意的任何商业化用途。\n" +
                    "• 商业授权联系：mycyg (mycyg1994@gmail.com)\n\n" +
                    "⚠️ 温馨提示：对家里真猫播放“警戒哈气 / 炸毛对线”可能引发应激，请轻声慎用！",
                    fontSize = 13.sp,
                    color = TextDim,
                    lineHeight = 20.sp,
                )
            },
            confirmButton = {
                TextButton(onClick = { showLicense = false }) { Text("明白啦", color = Amber) }
            },
        )
    }
}

@Composable
fun TranslateTab(
    engine: MeowOnnxEngine,
    onPlayWav: (FloatArray) -> Unit,
    onShareWav: (FloatArray, String) -> Unit,
) {
    val scope = rememberCoroutineScope()
    val context = LocalContext.current

    var inputText by remember { mutableStateOf("本来想给你开金枪鱼大罐头，结果你把沙发抓了个大洞！站住不许跑！看你委屈巴巴算了，过来抱抱吧。") }
    var busyT2M by remember { mutableStateOf(false) }
    var t2mRes by remember { mutableStateOf<MeowGenResult?>(null) }
    var memTurns by remember { mutableIntStateOf(engine.getDialogueHistory().size) }

    val recorder = remember { AudioDSP.MicRecorder() }
    var recording by remember { mutableStateOf(false) }
    var micLevel by remember { mutableFloatStateOf(0f) }
    var busyM2T by remember { mutableStateOf(false) }
    var m2tWav by remember { mutableStateOf<FloatArray?>(null) }
    var m2tProf by remember { mutableStateOf<AcousticProfile?>(null) }
    var m2tCls by remember { mutableStateOf<ClassificationResult?>(null) }
    var m2tMel by remember { mutableStateOf<Array<FloatArray>?>(null) }

    val permLauncher = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) {
            recording = true
            recorder.start { lvl -> micLevel = lvl }
        }
    }

    val presets = listOf(
        "🎭 长对话反转" to "本来想给你开金枪鱼大罐头，结果你把沙发抓了个大洞！站住不许跑！看你委屈巴巴算了，过来抱抱吧。",
        "🪴 否定训斥" to "今天别想吃罐头了！刚才谁把桌上的花盆推下去的？",
        "🍤 奖励冻干" to "主子大驾光临，奴才这就给您开米其林三星晚宴，再加鸡肉冻干！",
        "🐦 窗外麻雀" to "窗台外面落了只小麻雀，一直在玻璃前蹦跶，快别睡了！",
        "🛌 钻被窝睡" to "外面下暴雨好冷，快钻进被窝里，咱俩贴一块取暖睡大觉",
        "🪮 打理皮大衣" to "掉毛季满屋子飘猫毛，老实坐好让我给你打理打理这身皮大衣",
    )

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(14.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        // Card 1: Human -> Cat
        StudioCard(title = "🗣️ 长对话原意 → 猫语（真 Qwen3-Embedding-0.6B INT4）") {
            Row(
                modifier = Modifier.fillMaxWidth().padding(bottom = 6.dp),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text("🧠 多轮对话记忆：$memTurns / 6 轮 · 支持 10 句长段上下文", fontSize = 11.sp, color = Mint, fontFamily = FontFamily.Monospace)
                if (memTurns > 0) {
                    Text(
                        "清空记忆",
                        fontSize = 11.sp,
                        color = Coral,
                        modifier = Modifier.clickable { engine.resetMemory(); memTurns = 0 },
                    )
                }
            }
            OutlinedTextField(
                value = inputText,
                onValueChange = { inputText = it },
                modifier = Modifier.fillMaxWidth(),
                minLines = 2,
                maxLines = 4,
                placeholder = { Text("输入任意中/英文人话，按意群自动对齐猫语...", color = TextDim) },
                colors = OutlinedTextFieldDefaults.colors(
                    focusedBorderColor = Amber,
                    unfocusedBorderColor = BorderCol,
                    focusedContainerColor = ElevBg,
                    unfocusedContainerColor = ElevBg,
                    focusedTextColor = TextHi,
                    unfocusedTextColor = TextHi,
                ),
                shape = RoundedCornerShape(12.dp),
            )
            Spacer(Modifier.height(8.dp))
            Row(modifier = Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                presets.forEach { (lbl, txt) ->
                    SuggestionChip(
                        onClick = { inputText = txt },
                        label = { Text(lbl, fontSize = 11.5.sp) },
                    )
                }
            }
            Spacer(Modifier.height(8.dp))
            Button(
                onClick = {
                    if (inputText.isBlank() || busyT2M) return@Button
                    busyT2M = true
                    scope.launch {
                        val res = withContext(Dispatchers.Default) { engine.translateHumanToCat(inputText) }
                        t2mRes = res
                        memTurns = engine.getDialogueHistory().size
                        busyT2M = false
                        onPlayWav(res.wav)
                    }
                },
                enabled = !busyT2M,
                modifier = Modifier.fillMaxWidth().height(46.dp),
                colors = ButtonDefaults.buttonColors(containerColor = Amber, contentColor = Color(0xFF0C0D11)),
                shape = RoundedCornerShape(12.dp),
            ) {
                Text(if (busyT2M) "⏳ 手机本地逐 Token 吐猫语中..." else "🐾 离线翻译成猫语", fontWeight = FontWeight.Bold)
            }

            t2mRes?.let { res ->
                Spacer(Modifier.height(12.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                    MetricBadge("🎯 原意一致", "${res.cycleConsistencyPct?.toInt() ?: 0}%", Mint, Modifier.weight(1f))
                    MetricBadge("🧬 语义还原", "${res.semanticSimilarityPct?.toInt() ?: 0}%", Cyan, Modifier.weight(1f))
                    MetricBadge("🎙️ 清晰度", "${res.profile.snrDb.toInt()} dB", Amber, Modifier.weight(1f))
                }
                Spacer(Modifier.height(10.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton(onClick = { onPlayWav(res.wav) }, modifier = Modifier.weight(1f)) {
                        Text("▶️ 重播 (${String.format("%.1f", res.profile.durationSec)}s)")
                    }
                    OutlinedButton(onClick = { onShareWav(res.wav, "meow_t2m.wav") }, modifier = Modifier.weight(1f)) {
                        Text("📤 分享 WAV")
                    }
                }
                Spacer(Modifier.height(10.dp))
                SpectrogramCanvas(res.melGrid)
                Spacer(Modifier.height(6.dp))
                TokenMatrixCanvas(res.codes)
                Spacer(Modifier.height(10.dp))
                // Back-translation alignment card
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(12.dp))
                        .background(Color(0x1E38BDF8))
                        .border(1.dp, Color(0x4438BDF8), RoundedCornerShape(12.dp))
                        .padding(12.dp)
                ) {
                    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        Text("🔁 盲听音频原意还原（32 原意解码 · 仅听生成的 WAV）：", fontSize = 11.sp, color = Cyan, fontFamily = FontFamily.Monospace)
                        if (res.backSegments.size > 1) {
                            res.backSegments.forEachIndexed { idx, seg ->
                                Text(
                                    "${idx + 1}. [${String.format("%.1f", seg.startSec)}-${String.format("%.1f", seg.endSec)}s] ${seg.intent.emoji} 【${seg.intent.zhName}】“${seg.restorationZh}”",
                                    fontSize = 12.5.sp, fontWeight = FontWeight.SemiBold, color = TextHi,
                                )
                            }
                        } else {
                            Text(
                                "${res.classification.topIntent.emoji} 【${res.classification.topIntent.zhName}】“${res.classification.translation}”",
                                fontSize = 14.sp, fontWeight = FontWeight.Bold, color = TextHi,
                            )
                        }
                        Spacer(Modifier.height(4.dp))
                        Text("📋 逐句对齐明细：", fontSize = 10.5.sp, color = TextDim, fontFamily = FontFamily.Monospace)
                        res.clausesSummary.forEach { line ->
                            Text("• $line", fontSize = 11.sp, color = TextDim)
                        }
                    }
                }
            }
        }

        // Card 2: Cat -> Human (Mic Listener)
        StudioCard(title = "👂 猫语 → 人话（手机麦克风实时听译）") {
            Button(
                onClick = {
                    if (!recording) {
                        val ok = ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
                        if (ok) {
                            recording = true
                            recorder.start { lvl -> micLevel = lvl }
                        } else {
                            permLauncher.launch(Manifest.permission.RECORD_AUDIO)
                        }
                    } else {
                        recording = false
                        busyM2T = true
                        scope.launch {
                            val wav = withContext(Dispatchers.IO) { recorder.stop() }
                            if (wav.size > AudioDSP.SAMPLE_RATE / 6) {
                                val (_, prof, cls) = withContext(Dispatchers.Default) { engine.classifyAudio(wav, includeTimeline = true) }
                                m2tWav = wav; m2tProf = prof; m2tCls = cls; m2tMel = AudioDSP.computeMelGrid(wav)
                            }
                            busyM2T = false
                        }
                    }
                },
                modifier = Modifier.fillMaxWidth().height(48.dp),
                colors = ButtonDefaults.buttonColors(
                    containerColor = if (recording) Color(0xFFEF4444) else Cyan,
                    contentColor = if (recording) Color.White else Color(0xFF090C14),
                ),
                shape = RoundedCornerShape(12.dp),
            ) {
                Text(
                    when {
                        recording -> "⏹️ 正在收音（电平 ${(micLevel * 100).toInt()}%）· 点击结束翻译"
                        busyM2T -> "⏳ 手机本地分析声纹中..."
                        else -> "🎙️ 点击录一段猫叫并翻译"
                    },
                    fontWeight = FontWeight.Bold,
                )
            }

            if (recording) {
                Spacer(Modifier.height(8.dp))
                LinearProgressIndicator(
                    progress = { (micLevel * 4f).coerceIn(0.05f, 1f) },
                    modifier = Modifier.fillMaxWidth().height(8.dp).clip(RoundedCornerShape(4.dp)),
                    color = Coral,
                    trackColor = ElevBg,
                )
            }

            m2tCls?.let { cls ->
                Spacer(Modifier.height(12.dp))
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(12.dp))
                        .background(Color(0x1FF59E0B))
                        .border(1.dp, Color(0x44F59E0B), RoundedCornerShape(12.dp))
                        .padding(12.dp)
                ) {
                    Column(verticalArrangement = Arrangement.spacedBy(5.dp)) {
                        Text(
                            "${cls.topIntent.emoji} 原意还原：【${cls.topIntent.zhName}】（${(cls.topIntents.first().prob * 100).toInt()}%）",
                            fontWeight = FontWeight.Bold, fontSize = 15.sp, color = Color(0xFFFEF3C7),
                        )
                        Text("“${cls.translation}”", fontSize = 14.sp, color = TextHi)
                        Text("所属情绪：${cls.topMood.emoji} ${cls.topMood.zhName} · 声学特征：${cls.topIntent.prosodyTag}", fontSize = 11.5.sp, color = Cyan)
                        if (cls.segments.size > 1) {
                            Spacer(Modifier.height(4.dp))
                            Text("⏱️ 长段猫语时间轴逐段还原：", fontSize = 11.sp, color = Mint, fontFamily = FontFamily.Monospace)
                            cls.segments.forEachIndexed { idx, seg ->
                                Text(
                                    "${idx + 1}. [${String.format("%.1f", seg.startSec)}-${String.format("%.1f", seg.endSec)}s] ${seg.intent.emoji} ${seg.intent.zhName}：${seg.restorationZh}",
                                    fontSize = 11.5.sp, color = TextHi,
                                )
                            }
                        }
                        m2tProf?.let { p ->
                            Text("基频 ${p.pitchHz.toInt()}Hz · ${p.intonation} · ${String.format("%.2f", p.durationSec)}s", fontSize = 11.5.sp, color = TextDim, fontFamily = FontFamily.Monospace)
                        }
                        Text("🔬 ${cls.ethologyTip}", fontSize = 12.sp, color = TextDim)
                    }
                }
                Spacer(Modifier.height(8.dp))
                m2tMel?.let { SpectrogramCanvas(it) }
                Spacer(Modifier.height(8.dp))
                ProbBars(cls.probs.take(5))
                Spacer(Modifier.height(6.dp))
                m2tWav?.let { w ->
                    OutlinedButton(onClick = { onPlayWav(w) }, modifier = Modifier.fillMaxWidth()) {
                        Text("▶️ 回放刚才录的猫叫")
                    }
                }
            }
        }
    }
}

@Composable
fun GenerateTab(
    engine: MeowOnnxEngine,
    onPlayWav: (FloatArray) -> Unit,
    onShareWav: (FloatArray, String) -> Unit,
) {
    val scope = rememberCoroutineScope()
    var selectedMoodId by remember { mutableStateOf<Int?>(0) }
    var multiMeow by remember { mutableStateOf(true) }
    var temp by remember { mutableFloatStateOf(0.88f) }
    var cfg by remember { mutableFloatStateOf(2.1f) }
    var busy by remember { mutableStateOf(false) }
    var result by remember { mutableStateOf<MeowGenResult?>(null) }

    Column(
        modifier = Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(14.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        StudioCard(title = "🎛️ 选猫猫情绪 · 本地 KV-Cache 逐 Token 生成") {
            val chunks = (engine.moods + listOf(null)).chunked(3)
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                chunks.forEach { row ->
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                        row.forEach { m ->
                            val isSel = selectedMoodId == m?.id
                            val accent = if (m != null) Color(m.colorHex) else Color(0xFF94A3B8)
                            Box(
                                modifier = Modifier
                                    .weight(1f)
                                    .clip(RoundedCornerShape(11.dp))
                                    .background(if (isSel) accent.copy(alpha = 0.18f) else ElevBg)
                                    .border(1.dp, if (isSel) accent else BorderCol, RoundedCornerShape(11.dp))
                                    .clickable { selectedMoodId = m?.id }
                                    .padding(vertical = 10.dp, horizontal = 8.dp)
                            ) {
                                Column {
                                    Text(if (m != null) "${m.emoji} ${m.zhName}" else "🎲 自由发挥", fontSize = 12.5.sp, fontWeight = FontWeight.Bold, color = TextHi)
                                    Text(m?.key ?: "uncond", fontSize = 10.sp, color = TextDim, fontFamily = FontFamily.Monospace)
                                }
                            }
                        }
                    }
                }
            }
            Spacer(Modifier.height(10.dp))
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.SpaceBetween, modifier = Modifier.fillMaxWidth()) {
                Text("🎵 自然多声连叫（2–4 声）", fontSize = 13.sp, color = TextHi)
                Switch(checked = multiMeow, onCheckedChange = { multiMeow = it })
            }
            Text("撒野度 Temp: ${String.format("%.2f", temp)}   |   情绪引导 CFG: ${String.format("%.1f", cfg)}", fontSize = 12.sp, color = TextDim, fontFamily = FontFamily.Monospace)
            Slider(value = temp, onValueChange = { temp = it }, valueRange = 0.60f..1.20f)
            Slider(value = cfg, onValueChange = { cfg = it }, valueRange = 1.0f..3.4f)

            Button(
                onClick = {
                    if (busy) return@Button
                    busy = true
                    scope.launch {
                        val res = withContext(Dispatchers.Default) {
                            engine.generateByMood(selectedMoodId, multiMeow, temp, cfg)
                        }
                        result = res
                        busy = false
                        onPlayWav(res.wav)
                    }
                },
                enabled = !busy,
                modifier = Modifier.fillMaxWidth().height(46.dp),
                colors = ButtonDefaults.buttonColors(containerColor = Amber, contentColor = Color(0xFF0C0D11)),
                shape = RoundedCornerShape(12.dp),
            ) {
                Text(if (busy) "⏳ 正在手机本地生成猫叫..." else "✨ 生成全新高清猫叫", fontWeight = FontWeight.Bold)
            }
        }

        result?.let { res ->
            StudioCard(title = "🔊 生成结果（${res.genMs}ms · ${String.format("%.2f", res.profile.durationSec)}s · SNR ${res.profile.snrDb.toInt()}dB）") {
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton(onClick = { onPlayWav(res.wav) }, modifier = Modifier.weight(1f)) { Text("▶️ 播放") }
                    OutlinedButton(onClick = { onShareWav(res.wav, "meow_gen.wav") }, modifier = Modifier.weight(1f)) { Text("📤 分享 WAV") }
                }
                Spacer(Modifier.height(10.dp))
                SpectrogramCanvas(res.melGrid)
                Spacer(Modifier.height(6.dp))
                TokenMatrixCanvas(res.codes)
                Spacer(Modifier.height(10.dp))
                Text(
                    "分类器自检：${res.classification.topMood.emoji} ${res.classification.topMood.zhName}（${(res.classification.probs.first().prob * 100).toInt()}%）——“${res.classification.translation}”",
                    fontSize = 13.sp, color = TextHi,
                )
                Spacer(Modifier.height(6.dp))
                ProbBars(res.classification.probs.take(4))
            }
        }
    }
}

@Composable
fun ConverseTab(
    engine: MeowOnnxEngine,
    onPlayWav: (FloatArray) -> Unit,
    onShareWav: (FloatArray, String) -> Unit,
) {
    val scope = rememberCoroutineScope()
    val context = LocalContext.current
    val recorder = remember { AudioDSP.MicRecorder() }
    var recording by remember { mutableStateOf(false) }
    var micLevel by remember { mutableFloatStateOf(0f) }
    var busy by remember { mutableStateOf(false) }
    var replyMode by remember { mutableStateOf("auto") }
    var conv by remember { mutableStateOf<ConverseResult?>(null) }

    val permLauncher = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) {
            recording = true
            recorder.start { lvl -> micLevel = lvl }
        }
    }

    val replyOptions = listOf("auto" to "✨ 智能安抚", "free" to "🎲 自由发挥", "affection" to "💗 撒娇呼噜", "food" to "🥫 一起催饭", "angry" to "🔥 炸毛对骂")

    Column(
        modifier = Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(14.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        StudioCard(title = "💬 赛博猫猫对线（录猫叫 → 手机离线自动接话）") {
            Row(modifier = Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                replyOptions.forEach { (k, label) ->
                    FilterChip(selected = replyMode == k, onClick = { replyMode = k }, label = { Text(label, fontSize = 12.sp) })
                }
            }
            Spacer(Modifier.height(10.dp))
            Button(
                onClick = {
                    if (!recording) {
                        val ok = ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
                        if (ok) {
                            recording = true
                            recorder.start { lvl -> micLevel = lvl }
                        } else {
                            permLauncher.launch(Manifest.permission.RECORD_AUDIO)
                        }
                    } else {
                        recording = false
                        busy = true
                        scope.launch {
                            val wav = withContext(Dispatchers.IO) { recorder.stop() }
                            if (wav.size > AudioDSP.SAMPLE_RATE / 6) {
                                val res = withContext(Dispatchers.Default) { engine.converseWithCat(wav, replyMode) }
                                conv = res
                                onPlayWav(res.reply.wav)
                            }
                            busy = false
                        }
                    }
                },
                enabled = !busy,
                modifier = Modifier.fillMaxWidth().height(50.dp),
                colors = ButtonDefaults.buttonColors(
                    containerColor = if (recording) Color(0xFFEF4444) else Amber,
                    contentColor = if (recording) Color.White else Color(0xFF0C0D11),
                ),
                shape = RoundedCornerShape(12.dp),
            ) {
                Text(
                    when {
                        recording -> "⏹️ 收音中（${(micLevel * 100).toInt()}%）· 松开/点击让 AI 接话"
                        busy -> "⏳ 解析猫意 & KV-Cache 续写回话中..."
                        else -> "🎙️ 对着猫（或自己学喵）录一声！"
                    },
                    fontWeight = FontWeight.Bold,
                )
            }
        }

        conv?.let { c ->
            StudioCard(title = "👂 听懂原意：${c.inputClass.topIntent.emoji} ${c.inputClass.topIntent.zhName}（记忆 ${c.memoryTurns} 轮）") {
                Text("“${c.inputClass.translation}”", fontSize = 14.sp, fontWeight = FontWeight.Bold, color = TextHi)
                Spacer(Modifier.height(4.dp))
                Text("所属情绪：${c.inputClass.topMood.emoji} ${c.inputClass.topMood.zhName} · ${c.inputClass.topIntent.prosodyTag}", fontSize = 11.5.sp, color = Cyan)
                Spacer(Modifier.height(4.dp))
                Text("🔬 ${c.inputClass.ethologyTip}", fontSize = 12.sp, color = TextDim)
                Spacer(Modifier.height(8.dp))
                SpectrogramCanvas(c.inputMel)
            }
            StudioCard(title = "🤖 AI 续写回话（${c.totalMs}ms · ${String.format("%.2f", c.reply.profile.durationSec)}s）") {
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton(onClick = { onPlayWav(c.reply.wav) }, modifier = Modifier.weight(1f)) { Text("▶️ 播放回话") }
                    OutlinedButton(onClick = { onShareWav(c.reply.wav, "meow_reply.wav") }, modifier = Modifier.weight(1f)) { Text("📤 分享 WAV") }
                }
                Spacer(Modifier.height(8.dp))
                SpectrogramCanvas(c.reply.melGrid)
                Spacer(Modifier.height(6.dp))
                TokenMatrixCanvas(c.reply.codes)
                Spacer(Modifier.height(10.dp))
                Button(
                    onClick = {
                        if (busy) return@Button
                        busy = true
                        scope.launch {
                            val next = withContext(Dispatchers.Default) { engine.converseWithCat(c.reply.wav, replyMode) }
                            conv = next
                            busy = false
                            onPlayWav(next.reply.wav)
                        }
                    },
                    enabled = !busy,
                    modifier = Modifier.fillMaxWidth(),
                    colors = ButtonDefaults.buttonColors(containerColor = Cyan, contentColor = Color(0xFF090C14)),
                ) {
                    Text("🔁 赛博互喵：让 AI 接着这句继续对线！", fontWeight = FontWeight.Bold)
                }
            }
        }
    }
}

@Composable
fun StudioCard(title: String, content: @Composable ColumnScope.() -> Unit) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(16.dp))
            .background(CardBg)
            .border(1.dp, BorderCol, RoundedCornerShape(16.dp))
            .padding(14.dp)
    ) {
        Text(title, fontSize = 13.5.sp, fontWeight = FontWeight.Bold, color = TextHi)
        Spacer(Modifier.height(10.dp))
        content()
    }
}

@Composable
fun MetricBadge(label: String, value: String, accent: Color, modifier: Modifier = Modifier) {
    Column(
        modifier = modifier
            .clip(RoundedCornerShape(10.dp))
            .background(ElevBg)
            .border(1.dp, BorderCol, RoundedCornerShape(10.dp))
            .padding(8.dp)
    ) {
        Text(label, fontSize = 10.sp, color = TextDim)
        Text(value, fontSize = 14.sp, fontWeight = FontWeight.ExtraBold, color = accent, fontFamily = FontFamily.Monospace)
    }
}

@Composable
fun ProbBars(probs: List<MoodProb>) {
    Column(verticalArrangement = Arrangement.spacedBy(5.dp)) {
        probs.forEach { mp ->
            Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
                Text("${mp.mood.emoji} ${mp.mood.zhName}", fontSize = 11.5.sp, color = TextHi, modifier = Modifier.width(86.dp))
                Box(modifier = Modifier.weight(1f).height(7.dp).clip(RoundedCornerShape(4.dp)).background(Color(0x14FFFFFF))) {
                    Box(
                        modifier = Modifier
                            .fillMaxHeight()
                            .fillMaxWidth(mp.prob.coerceIn(0.02f, 1f))
                            .background(Color(mp.mood.colorHex))
                    )
                }
                Text("${(mp.prob * 100).toInt()}%", fontSize = 11.sp, color = TextDim, fontFamily = FontFamily.Monospace, modifier = Modifier.width(36.dp).padding(start = 6.dp))
            }
        }
    }
}

@Composable
fun SpectrogramCanvas(grid: Array<FloatArray>) {
    Canvas(modifier = Modifier.fillMaxWidth().height(76.dp).clip(RoundedCornerShape(8.dp)).background(Color(0xFF0A0B0E))) {
        val rows = grid.size
        val cols = if (rows > 0) grid[0].size else 0
        if (rows == 0 || cols == 0) return@Canvas
        val cw = size.width / cols
        val ch = size.height / rows
        for (r in 0 until rows) {
            val y = size.height - (r + 1) * ch
            for (c in 0 until cols) {
                val v = grid[r][c]
                if (v < 0.05f) continue
                val red = (20 + 235 * v.pow(0.72f)).toInt().coerceIn(0, 255)
                val grn = (12 + 210 * v.pow(1.55f)).toInt().coerceIn(0, 255)
                val blu = (38 + 145 * sin(v * PI * 0.9)).toInt().coerceIn(0, 255)
                drawRect(Color(red, grn, blu), topLeft = Offset(c * cw, y), size = Size(cw + 0.8f, ch + 0.8f))
            }
        }
    }
}

@Composable
fun TokenMatrixCanvas(codes: Array<IntArray>) {
    Canvas(modifier = Modifier.fillMaxWidth().height(46.dp).clip(RoundedCornerShape(8.dp)).background(Color(0xFF0A0B0E))) {
        val K = codes.size
        val T = if (K > 0) codes[0].size else 0
        if (K == 0 || T == 0) return@Canvas
        val rowH = size.height / K
        val cw = size.width / T
        for (k in 0 until K) {
            for (t in 0 until T) {
                val tok = codes[k][t]
                val hue = ((tok * 137.508f) % 360f)
                val col = Color.hsl(hue, 0.72f, 0.50f)
                drawRect(col, topLeft = Offset(t * cw, k * rowH + 1f), size = Size(max(1.2f, cw + 0.5f), max(2f, rowH - 2f)))
            }
        }
    }
}
