package com.meowgpt.app.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.LongBuffer
import kotlin.math.*
import kotlin.random.Random

data class MoodMeta(
    val id: Int,
    val key: String,
    val zhName: String,
    val enName: String,
    val emoji: String,
    val colorHex: Long,
    val tagline: String,
    val translations: List<String>,
    val ethologyTip: String,
    val recommendedReply: String,
)

data class IntentMeta(
    val id: Int,
    val key: String,
    val moodId: Int,
    val moodKey: String,
    val zhName: String,
    val enName: String,
    val emoji: String,
    val prosodyTag: String,
    val restorationsZh: List<String>,
    val restorationEn: String,
)

data class MoodProb(val mood: MoodMeta, val prob: Float)
data class IntentProb(val intent: IntentMeta, val prob: Float)

data class AudioSegmentMeaning(
    val startSec: Float,
    val endSec: Float,
    val intent: IntentMeta,
    val intentProb: Float,
    val mood: MoodMeta,
    val restorationZh: String,
)

data class ClassificationResult(
    val topMood: MoodMeta,
    val probs: List<MoodProb>,
    val probVec: FloatArray,
    val topIntent: IntentMeta,
    val topIntents: List<IntentProb>,
    val intentProbVec: FloatArray,
    val semEmbed: FloatArray,
    val translation: String,
    val ethologyTip: String,
    val segments: List<AudioSegmentMeaning> = emptyList(),
)

data class MeowGenResult(
    val wav: FloatArray,
    val codes: Array<IntArray>,
    val melGrid: Array<FloatArray>,
    val profile: AcousticProfile,
    val classification: ClassificationResult,
    val genMs: Long,
    val cycleConsistencyPct: Float? = null,
    val semanticSimilarityPct: Float? = null,
    val clausesSummary: List<String> = emptyList(),
    val backSegments: List<AudioSegmentMeaning> = emptyList(),
)

data class ConverseResult(
    val inputWav: FloatArray,
    val inputProfile: AcousticProfile,
    val inputClass: ClassificationResult,
    val inputMel: Array<FloatArray>,
    val reply: MeowGenResult,
    val totalMs: Long,
    val memoryTurns: Int = 0,
)

data class DialogueTurn(
    val role: String,
    val text: String,
    val intentZh: String,
    val moodZh: String,
)

/**
 * 100% On-Device Offline Neural Feline Engine v2.0 (v4 Full Semantic Architecture).
 * Zero distilled BoW compromise — runs REAL 28-layer Qwen3-Embedding-0.6B INT4 + 32-Intent
 * MiniMeowGPT v4 KV-Cache + CatSemanticDecoder v4 + EnCodec 24kHz directly on phone CPU:
 *   1. qwen3_embedding_int4.onnx (~439 MB INT4) - Real Qwen3-Embedding-0.6B semantic encoder
 *   2. meowgpt_kv.onnx           (~13.2 MB INT8) - 13.9M 32-Intent Delay-Pattern Transformer (KV-Cache)
 *   3. cat_semantic_decoder.onnx (~1.4 MB INT8)  - 8 moods + 32 original meanings + 1024-d semantic space
 *   4. encodec_decoder.onnx      (~15 MB INT8)   - EnCodec 24kHz RVQ-4 neural vocoder
 *   5. encodec_encoder.onnx      (~10.7 MB INT8) - EnCodec 24kHz RVQ-4 encoder
 */
class MeowOnnxEngine(private val context: Context) {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private lateinit var sessQwenEmb: OrtSession
    private lateinit var sessGpt: OrtSession
    private lateinit var sessDec: OrtSession
    private lateinit var sessEnc: OrtSession
    private lateinit var sessSem: OrtSession
    private lateinit var qwenTokenizer: QwenBpeTokenizer

    lateinit var moods: List<MoodMeta>
        private set
    lateinit var intents: List<IntentMeta>
        private set

    private lateinit var protosDebiased: Array<FloatArray> // [32][1024]
    private lateinit var protoMean: FloatArray             // [1024]
    private lateinit var protosRaw: Array<FloatArray>      // [32][1024]

    private var nLayers = 6
    private var nHeads = 6
    private var headDim = 64
    private var codebookSize = 1024
    private var padId = 1024
    private var eosId = 1026
    private var sepId = 1027
    private var uncondId = 1028
    private var emoOffset = 1029
    private var intentOffset = 1041
    private var embedDim = 1024
    private var debiasAlpha = 0.85f
    private var qwenInstr = "Instruct: Given what a human says to a cat, match the exact communicative meaning.\nQuery: "

    // Stateful Multi-Turn Dialogue Memory (up to 6 turns)
    private val memory = ArrayList<DialogueTurn>()

    @Volatile var isReady = false
        private set

    fun getDialogueHistory(): List<DialogueTurn> = synchronized(memory) { memory.toList() }

    fun resetMemory() = synchronized(memory) { memory.clear() }

    private fun pushMemory(role: String, text: String, intentZh: String, moodZh: String) = synchronized(memory) {
        memory.add(DialogueTurn(role, text.take(100), intentZh, moodZh))
        while (memory.size > 6) memory.removeAt(0)
    }

    fun init() {
        if (isReady) return
        val metaJson = context.assets.open("models/meow_meta.json").bufferedReader().use { it.readText() }
        val root = JSONObject(metaJson)
        nLayers = root.getInt("n_layers")
        nHeads = root.getInt("n_heads")
        headDim = root.getInt("head_dim")
        codebookSize = root.getInt("codebook_size")
        padId = root.getInt("pad_id")
        eosId = root.getInt("eos_id")
        sepId = root.getInt("sep_id")
        uncondId = root.getInt("uncond_id")
        emoOffset = root.getInt("emo_offset")
        intentOffset = root.optInt("intent_offset", 1041)
        embedDim = root.optInt("embed_dim", 1024)
        debiasAlpha = root.optDouble("debias_alpha", 0.85).toFloat()
        qwenInstr = root.optString("qwen_instruction", qwenInstr)

        val mArr = root.getJSONArray("moods")
        val mList = ArrayList<MoodMeta>()
        for (i in 0 until mArr.length()) {
            val o = mArr.getJSONObject(i)
            val trans = ArrayList<String>()
            val ta = o.getJSONArray("translations")
            for (j in 0 until ta.length()) trans.add(ta.getString(j))
            val hex = o.getString("color").removePrefix("#").toLong(16) or 0xFF000000L
            mList.add(
                MoodMeta(
                    id = o.getInt("id"),
                    key = o.getString("key"),
                    zhName = o.getString("zh_name"),
                    enName = o.getString("en_name"),
                    emoji = o.getString("emoji"),
                    colorHex = hex,
                    tagline = o.getString("tagline"),
                    translations = trans,
                    ethologyTip = o.getString("ethology_tip"),
                    recommendedReply = o.getString("recommended_reply"),
                )
            )
        }
        moods = mList

        val iArr = root.getJSONArray("intents")
        val iList = ArrayList<IntentMeta>()
        for (i in 0 until iArr.length()) {
            val o = iArr.getJSONObject(i)
            val rest = ArrayList<String>()
            val ra = o.getJSONArray("restorations_zh")
            for (j in 0 until ra.length()) rest.add(ra.getString(j))
            iList.add(
                IntentMeta(
                    id = o.getInt("id"),
                    key = o.getString("key"),
                    moodId = o.getInt("mood_id"),
                    moodKey = o.getString("mood_key"),
                    zhName = o.getString("zh_name"),
                    enName = o.getString("en_name"),
                    emoji = o.getString("emoji"),
                    prosodyTag = o.getString("prosody_tag"),
                    restorationsZh = rest,
                    restorationEn = o.getString("restoration_en"),
                )
            )
        }
        intents = iList

        // Load binary 32x1024 Qwen3-Embedding prototypes (debiased + mean + raw = 65 * 1024 floats)
        val protoBytes = context.assets.open("models/intent_protos_32x1024.bin").use { it.readBytes() }
        val fb = ByteBuffer.wrap(protoBytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        val nInt = intents.size
        protosDebiased = Array(nInt) { FloatArray(embedDim).also { fb.get(it) } }
        protoMean = FloatArray(embedDim).also { fb.get(it) }
        protosRaw = Array(nInt) { FloatArray(embedDim).also { fb.get(it) } }

        // Load Qwen3 byte-level BPE tokenizer
        qwenTokenizer = QwenBpeTokenizer(context, "models")

        val cpuThreads = max(2, min(4, Runtime.getRuntime().availableProcessors() / 2))
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(cpuThreads)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        val qwenOpts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(max(4, min(6, Runtime.getRuntime().availableProcessors())))
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }

        sessGpt = env.createSession(copyAssetToCache("models/meowgpt_kv.onnx").absolutePath, opts)
        sessDec = env.createSession(copyAssetToCache("models/encodec_decoder.onnx").absolutePath, opts)
        sessEnc = env.createSession(copyAssetToCache("models/encodec_encoder.onnx").absolutePath, opts)
        sessSem = env.createSession(copyAssetToCache("models/cat_semantic_decoder.onnx").absolutePath, opts)
        sessQwenEmb = env.createSession(copyAssetToCache("models/qwen3_embedding_int4.onnx").absolutePath, qwenOpts)
        isReady = true
    }

    private fun copyAssetToCache(assetPath: String): File {
        val outFile = File(context.filesDir, assetPath)
        val assetLen = try {
            context.assets.openFd(assetPath).length
        } catch (_: Exception) { -1L }
        if (outFile.exists() && (assetLen < 0 || outFile.length() == assetLen)) {
            return outFile
        }
        outFile.parentFile?.mkdirs()
        context.assets.open(assetPath).use { inp ->
            outFile.outputStream().use { out -> inp.copyTo(out, bufferSize = 1024 * 256) }
        }
        return outFile
    }

    /** Run REAL 28-layer Qwen3-Embedding-0.6B INT4 directly on phone CPU -> L2-normalized 1024-d semantic vector. */
    private fun encodeQwenEmbedding(text: String): FloatArray {
        val (ids, mask) = qwenTokenizer.encodeForEmbedding(text, maxLen = 192)
        val len = ids.size.toLong()
        OnnxTensor.createTensor(env, LongBuffer.wrap(ids), longArrayOf(1, len)).use { tIds ->
            OnnxTensor.createTensor(env, LongBuffer.wrap(mask), longArrayOf(1, len)).use { tMask ->
                sessQwenEmb.run(mapOf("input_ids" to tIds, "attention_mask" to tMask)).use { res ->
                    @Suppress("UNCHECKED_CAST")
                    return (res[0].value as Array<FloatArray>)[0]
                }
            }
        }
    }

    /** Context-aware real Qwen3-Embedding-0.6B 32-intent semantic alignment (handles negation, humor, twists & dialogue history!). */
    private fun alignClauseSemantics(
        clause: String,
        prevClause: String = "",
        dialogueCtx: String = "",
    ): Triple<FloatArray, FloatArray, FloatArray> {
        val vCur = encodeQwenEmbedding(qwenInstr + clause)
        val vRaw = if (prevClause.isNotEmpty() || dialogueCtx.isNotEmpty()) {
            val ctxPrefix = listOf(dialogueCtx, prevClause).filter { it.isNotEmpty() }.joinToString("；")
            val vCtx = encodeQwenEmbedding("${qwenInstr}前文语境：${ctxPrefix}；当前这句重点：${clause}")
            val fused = FloatArray(embedDim) { i -> 0.80f * vCur[i] + 0.20f * vCtx[i] }
            normalizeVec(fused)
        } else {
            vCur
        }

        val vDeb = normalizeVec(FloatArray(embedDim) { i -> vRaw[i] - debiasAlpha * protoMean[i] })
        val nInt = intents.size
        val sims = FloatArray(nInt)
        var maxS = -1e9f
        for (k in 0 until nInt) {
            var dot = 0f
            val p = protosDebiased[k]
            for (d in 0 until embedDim) dot += p[d] * vDeb[d]
            sims[k] = dot
            if (dot > maxS) maxS = dot
        }
        val intentProbs = FloatArray(nInt)
        var sumExp = 0.0
        for (k in 0 until nInt) {
            val e = exp(((sims[k] - maxS) * 14.0f).toDouble())
            intentProbs[k] = e.toFloat()
            sumExp += e
        }
        for (k in 0 until nInt) intentProbs[k] = (intentProbs[k] / sumExp).toFloat()

        val moodProbs = FloatArray(moods.size)
        for (m in moods.indices) {
            var s = 0f
            for (sub in 0 until 4) s += intentProbs[m * 4 + sub]
            moodProbs[m] = s
        }
        return Triple(intentProbs, moodProbs, vRaw)
    }

    private fun normalizeVec(v: FloatArray): FloatArray {
        var sq = 0.0
        for (x in v) sq += x * x
        val inv = (1.0 / (sqrt(sq) + 1e-8)).toFloat()
        for (i in v.indices) v[i] *= inv
        return v
    }

    private data class ProsodyCtrl(val minF: Int, val maxF: Int, val semi: Float, val gain: Float)

    private fun intentProsodyControl(key: String): ProsodyCtrl = when (key) {
        "food_meal" -> ProsodyCtrl(132, 196, 0.0f, 0.94f)
        "food_treat" -> ProsodyCtrl(96, 148, 1.2f, 0.92f)
        "food_water" -> ProsodyCtrl(102, 156, -0.8f, 0.72f)
        "food_urgent" -> ProsodyCtrl(168, 240, 0.6f, 1.00f)
        "groom_chin" -> ProsodyCtrl(128, 188, -1.0f, 0.80f)
        "groom_brush" -> ProsodyCtrl(132, 192, 0.0f, 0.90f)
        "groom_enough" -> ProsodyCtrl(96, 148, -0.8f, 0.94f)
        "groom_bath" -> ProsodyCtrl(166, 236, 1.0f, 1.00f)
        "iso_door" -> ProsodyCtrl(136, 200, 1.0f, 0.96f)
        "iso_miss" -> ProsodyCtrl(168, 240, -1.0f, 0.86f)
        "iso_where" -> ProsodyCtrl(126, 186, 0.8f, 0.90f)
        "iso_play" -> ProsodyCtrl(104, 160, 0.8f, 0.94f)
        "aff_greet" -> ProsodyCtrl(118, 176, 1.2f, 0.94f)
        "aff_sleep" -> ProsodyCtrl(168, 240, -0.6f, 0.88f)
        "aff_praise" -> ProsodyCtrl(132, 194, 0.0f, 0.94f)
        "aff_forgive" -> ProsodyCtrl(154, 222, -0.8f, 0.78f)
        "hunt_bird" -> ProsodyCtrl(156, 228, 0.8f, 0.96f)
        "hunt_bug" -> ProsodyCtrl(104, 158, 1.2f, 0.94f)
        "hunt_toy" -> ProsodyCtrl(132, 196, 0.5f, 1.00f)
        "hunt_stalk" -> ProsodyCtrl(120, 180, -0.8f, 0.72f)
        "yowl_sad" -> ProsodyCtrl(142, 206, -1.0f, 0.78f)
        "yowl_tired" -> ProsodyCtrl(136, 198, -1.2f, 0.84f)
        "yowl_pain" -> ProsodyCtrl(146, 212, 1.2f, 0.98f)
        "yowl_night" -> ProsodyCtrl(172, 244, 0.4f, 1.00f)
        "warn_furniture" -> ProsodyCtrl(96, 150, 0.8f, 0.96f)
        "warn_knock" -> ProsodyCtrl(128, 190, 0.0f, 1.00f)
        "warn_boundary" -> ProsodyCtrl(160, 232, 0.8f, 0.98f)
        "warn_no_treat" -> ProsodyCtrl(120, 180, -1.0f, 0.90f)
        "angry_fight" -> ProsodyCtrl(140, 206, -1.0f, 0.98f)
        "angry_territory" -> ProsodyCtrl(168, 240, -1.2f, 0.96f)
        "angry_night_zoom" -> ProsodyCtrl(118, 178, 1.2f, 0.98f)
        "angry_betray" -> ProsodyCtrl(154, 224, 0.4f, 1.00f)
        else -> ProsodyCtrl(130, 195, 0.0f, 0.92f)
    }

    /** Long-dialogue semantic clause splitter supporting up to 10 clauses (no harsh truncation!). */
    private fun splitSemanticClauses(text: String): List<String> {
        val raw = text.trim().split(Regex("[。！？!?；;，,\n]+")).map { it.trim() }.filter { it.isNotEmpty() }
        if (raw.isEmpty()) return listOf(text.trim())
        val merged = ArrayList<String>()
        for (p in raw) {
            if (merged.isNotEmpty() && (merged.last().length < 4 || p.length < 4)) {
                merged[merged.lastIndex] = merged.last() + "，" + p
            } else {
                merged.add(p)
            }
        }
        return merged.take(10)
    }

    fun encodeAudio(wav: FloatArray): Pair<Array<IntArray>, FloatArray> {
        val trimmed = wav.copyOf(min(wav.size, AudioDSP.SAMPLE_RATE * 3))
        val shape = longArrayOf(1, 1, trimmed.size.toLong())
        OnnxTensor.createTensor(env, FloatBuffer.wrap(trimmed), shape).use { t ->
            sessEnc.run(mapOf("wav" to t)).use { res ->
                @Suppress("UNCHECKED_CAST")
                val codes3d = res[0].value as Array<Array<LongArray>>
                val T = codes3d[0][0].size
                val codes = Array(4) { k -> IntArray(T) { ti -> codes3d[k][0][ti].toInt().coerceIn(0, 1023) } }
                val latTensor = res[1] as OnnxTensor
                val latFlat = FloatArray(128 * T)
                latTensor.floatBuffer.get(latFlat)
                return Pair(codes, latFlat)
            }
        }
    }

    fun decodeCodes(codes: Array<IntArray>, denoise: Boolean = true, isHiss: Boolean = false): FloatArray {
        val T = codes[0].size
        val flat = LongArray(4 * T)
        for (k in 0 until 4) {
            for (t in 0 until T) flat[k * T + t] = codes[k][t].toLong().coerceIn(0L, 1023L)
        }
        OnnxTensor.createTensor(env, LongBuffer.wrap(flat), longArrayOf(4, 1, T.toLong())).use { t ->
            sessDec.run(mapOf("codes" to t)).use { res ->
                val wavTensor = res[0] as OnnxTensor
                val n = wavTensor.info.shape[2].toInt()
                val raw = FloatArray(n)
                wavTensor.floatBuffer.get(raw)
                return if (denoise) AudioDSP.denoiseCatAudio(raw, isHiss = isHiss) else AudioDSP.normalizeAudio(raw)
            }
        }
    }

    fun decodeSemanticLatent(latentFlat: FloatArray, nFrames: Int, profile: AcousticProfile): ClassificationResult {
        OnnxTensor.createTensor(env, FloatBuffer.wrap(latentFlat), longArrayOf(1, 128, nFrames.toLong())).use { tLat ->
            OnnxTensor.createTensor(env, FloatBuffer.wrap(profile.vector), longArrayOf(1, 16)).use { tAc ->
                sessSem.run(mapOf("latent" to tLat, "acoustic" to tAc)).use { res ->
                    @Suppress("UNCHECKED_CAST")
                    val mProbs = (res[0].value as Array<FloatArray>)[0]
                    @Suppress("UNCHECKED_CAST")
                    val iProbs = (res[1].value as Array<FloatArray>)[0]
                    @Suppress("UNCHECKED_CAST")
                    val semEmb = (res[2].value as Array<FloatArray>)[0]

                    val rankedMoods = moods.map { m -> MoodProb(m, mProbs[m.id]) }.sortedByDescending { it.prob }
                    val rankedIntents = intents.map { it -> IntentProb(it, iProbs[it.id]) }.sortedByDescending { it.prob }
                    val topM = rankedMoods.first().mood
                    val topI = rankedIntents.first().intent
                    val restZh = topI.restorationsZh[Random.nextInt(topI.restorationsZh.size)]
                    return ClassificationResult(
                        topMood = topM,
                        probs = rankedMoods,
                        probVec = mProbs,
                        topIntent = topI,
                        topIntents = rankedIntents.take(5),
                        intentProbVec = iProbs,
                        semEmbed = semEmb,
                        translation = restZh,
                        ethologyTip = topM.ethologyTip,
                    )
                }
            }
        }
    }

    /** Split long cat recordings (> 2.2s) along natural pauses or speech windows so nothing is truncated at 3s! */
    private fun segmentLongAudio(wav: FloatArray): List<Triple<Float, Float, FloatArray>> {
        val sr = AudioDSP.SAMPLE_RATE
        val totalSec = wav.size.toFloat() / sr
        if (totalSec <= 2.25f) return listOf(Triple(0f, totalSec, wav))

        val win = (sr * 0.04f).toInt()
        val hop = (sr * 0.02f).toInt()
        val nF = max(1, (wav.size - win) / hop + 1)
        val rms = FloatArray(nF)
        for (i in 0 until nF) {
            var s = 0.0
            val base = i * hop
            for (j in 0 until win) {
                val v = wav[base + j]
                s += v * v
            }
            rms[i] = sqrt(s / win + 1e-12).toFloat()
        }
        val sortedRms = rms.sortedArray()
        val peak = sortedRms[(nF * 0.95f).toInt().coerceIn(0, nF - 1)] + 1e-6f
        val thresh = peak * 0.08f

        val segIdx = ArrayList<Pair<Int, Int>>()
        val minGap = 7 // 0.14s
        var inSeg = false; var curS = 0; var gap = 0
        for (i in 0 until nF) {
            if (rms[i] >= thresh) {
                if (!inSeg) { curS = i; inSeg = true }
                gap = 0
            } else if (inSeg) {
                gap++
                if (gap >= minGap) {
                    val endI = i - gap
                    if ((endI - curS) * 0.02f >= 0.30f) segIdx.add(Pair(curS, endI))
                    inSeg = false
                }
            }
        }
        if (inSeg && (nF - curS) * 0.02f >= 0.30f) segIdx.add(Pair(curS, nF - 1))

        val out = ArrayList<Triple<Float, Float, FloatArray>>()
        if (segIdx.size >= 2) {
            for ((sf, ef) in segIdx.take(10)) {
                val sIdx = max(0, sf * hop - (0.04f * sr).toInt())
                val eIdx = min(wav.size, ef * hop + win + (0.04f * sr).toInt())
                val sub = AudioDSP.normalizeAudio(wav.copyOfRange(sIdx, eIdx))
                out.add(Triple(sIdx.toFloat() / sr, eIdx.toFloat() / sr, sub))
            }
        } else {
            val nWin = min(8, max(2, round(totalSec / 1.55f).toInt()))
            val step = wav.size / nWin
            for (k in 0 until nWin) {
                val sIdx = k * step
                val eIdx = if (k == nWin - 1) wav.size else (k + 1) * step
                out.add(Triple(sIdx.toFloat() / sr, eIdx.toFloat() / sr, AudioDSP.normalizeAudio(wav.copyOfRange(sIdx, eIdx))))
            }
        }
        return out.take(10)
    }

    /** Decode arbitrary-length cat audio into chronological 32-intent original meanings! */
    fun decodeAudioTimeline(wav: FloatArray): List<AudioSegmentMeaning> {
        val rawSegs = segmentLongAudio(wav)
        return rawSegs.map { (st, et, segWav) ->
            val (codes, latFlat) = encodeAudio(segWav)
            val prof = AudioDSP.extractAcousticProfile(segWav)
            val cls = decodeSemanticLatent(latFlat, codes[0].size, prof)
            AudioSegmentMeaning(
                startSec = st,
                endSec = et,
                intent = cls.topIntent,
                intentProb = cls.topIntents.first().prob,
                mood = cls.topMood,
                restorationZh = cls.translation,
            )
        }
    }

    fun classifyAudio(wav: FloatArray, includeTimeline: Boolean = false): Triple<Array<IntArray>, AcousticProfile, ClassificationResult> {
        val (codes, latFlat) = encodeAudio(wav)
        val prof = AudioDSP.extractAcousticProfile(wav)
        val baseCls = decodeSemanticLatent(latFlat, codes[0].size, prof)
        val finalCls = if (includeTimeline && wav.size > AudioDSP.SAMPLE_RATE * 2.25f) {
            baseCls.copy(segments = decodeAudioTimeline(wav))
        } else {
            baseCls
        }
        return Triple(codes, prof, finalCls)
    }

    private fun buildDelayedBlock(codes: Array<IntArray>, condToken: Int, endToken: Int): Array<LongArray> {
        val T = codes[0].size
        val L = 1 + T + 4
        val out = Array(4) { LongArray(L) { padId.toLong() } }
        for (k in 0 until 4) {
            out[k][0] = condToken.toLong()
            for (t in 0 until T) out[k][1 + k + t] = codes[k][t].toLong()
            out[k][1 + k + T] = endToken.toLong()
        }
        return out
    }

    /** Fast KV-Cache autoregressive delay-pattern generation strictly in ONNX Runtime (supports 32 intent tokens!). */
    private fun generateCodesKV(
        condToken: Int,
        promptCodes: Array<IntArray>? = null,
        promptCondToken: Int? = null,
        minFrames: Int = 60,
        maxFrames: Int = 115,
        temperature: Float = 0.86f,
        cfgScale: Float = 2.4f,
        seed: Int = Random.nextInt(1, 999999),
    ): Array<IntArray> {
        val rng = Random(seed)
        val useCfg = cfgScale > 1.01f && condToken != uncondId
        val B = if (useCfg) 2 else 1

        val prefillCond: Array<LongArray>
        val prefillUncond: Array<LongArray>?
        if (promptCodes != null && promptCodes[0].isNotEmpty()) {
            val cap = min(promptCodes[0].size, 140)
            val cropped = Array(4) { k -> promptCodes[k].copyOfRange(promptCodes[k].size - cap, promptCodes[k].size) }
            val pbCond = buildDelayedBlock(cropped, promptCondToken ?: uncondId, sepId)
            prefillCond = Array(4) { k -> pbCond[k] + longArrayOf(condToken.toLong()) }
            prefillUncond = if (useCfg) {
                val pbU = buildDelayedBlock(cropped, uncondId, sepId)
                Array(4) { k -> pbU[k] + longArrayOf(uncondId.toLong()) }
            } else null
        } else {
            prefillCond = Array(4) { longArrayOf(condToken.toLong()) }
            prefillUncond = if (useCfg) Array(4) { longArrayOf(uncondId.toLong()) } else null
        }

        val lPre = prefillCond[0].size
        var curTokens = LongArray(B * 4 * lPre)
        for (k in 0 until 4) {
            for (t in 0 until lPre) {
                curTokens[k * lPre + t] = prefillCond[k][t]
                if (useCfg) curTokens[(4 + k) * lPre + t] = prefillUncond!![k][t]
            }
        }
        var curLen = lPre

        var pkData = FloatArray(0)
        var pvData = FloatArray(0)
        var pastLen = 0

        val cbTempMult = floatArrayOf(1.0f, 0.78f, 0.56f, 0.44f)
        val cbTopK = intArrayOf(64, 38, 18, 10)
        val cbCfgDecay = floatArrayOf(1.0f, 0.65f, 0.4225f, 0.2746f)

        val generated = ArrayList<IntArray>(maxFrames + 4)
        var eosStep = -1

        for (step in 0 until maxFrames + 4) {
            val tokTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(curTokens), longArrayOf(B.toLong(), 4, curLen.toLong()))
            val pkShape = longArrayOf(nLayers.toLong(), B.toLong(), nHeads.toLong(), pastLen.toLong(), headDim.toLong())
            val pkTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(pkData), pkShape)
            val pvTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(pvData), pkShape)

            var logits3d: Array<Array<FloatArray>>? = null
            try {
                sessGpt.run(mapOf("tokens" to tokTensor, "past_k" to pkTensor, "past_v" to pvTensor)).use { res ->
                    @Suppress("UNCHECKED_CAST")
                    logits3d = res[0].value as Array<Array<FloatArray>>
                    val nkT = res[1] as OnnxTensor
                    val nvT = res[2] as OnnxTensor
                    val totalLen = nkT.info.shape[3].toInt()
                    val kvSize = nLayers * B * nHeads * totalLen * headDim
                    pkData = FloatArray(kvSize)
                    pvData = FloatArray(kvSize)
                    nkT.floatBuffer.get(pkData)
                    nvT.floatBuffer.get(pvData)
                    pastLen = totalLen
                }
            } finally {
                tokTensor.close()
                pkTensor.close()
                pvTensor.close()
            }

            val lg = logits3d!!
            val nextToks = IntArray(4) { padId }
            for (k in 0 until 4) {
                if (step < k) continue
                if (eosStep >= 0) {
                    nextToks[k] = if (step == eosStep + k) eosId else padId
                    continue
                }
                val vocabLen = lg[0][k].size
                val scores = FloatArray(vocabLen) { -1e9f }
                val effCfg = 1f + (cfgScale - 1f) * cbCfgDecay[k]
                for (v in 0 until codebookSize) {
                    scores[v] = if (useCfg) lg[1][k][v] + effCfg * (lg[0][k][v] - lg[1][k][v]) else lg[0][k][v]
                }
                if (k == 0 && step >= minFrames) {
                    scores[eosId] = if (useCfg) lg[1][0][eosId] + effCfg * (lg[0][0][eosId] - lg[1][0][eosId]) else lg[0][0][eosId]
                }
                // Consecutive anti-stall guard on CB0 / CB1
                if (k <= 1 && generated.size >= 4) {
                    val lastV = generated.last()[k]
                    if (lastV in 0 until codebookSize) {
                        var run = 1
                        var idx = generated.size - 2
                        while (idx >= 0 && generated[idx][k] == lastV) { run++; idx-- }
                        val lim = if (k == 0) 4 else 5
                        if (run >= lim) scores[lastV] -= 1.8f * (run - lim + 1)
                    }
                }
                val temp = max(temperature * cbTempMult[k], 0.08f)
                for (i in scores.indices) if (scores[i] > -1e8f) scores[i] /= temp

                val chosen = sampleTopKTopP(scores, cbTopK[k], 0.88f, rng)
                nextToks[k] = chosen
                if (k == 0 && chosen == eosId) eosStep = step
            }

            generated.add(nextToks)
            if (eosStep >= 0 && step >= eosStep + 3) break

            curLen = 1
            curTokens = LongArray(B * 4)
            for (k in 0 until 4) {
                curTokens[k] = nextToks[k].toLong()
                if (useCfg) curTokens[4 + k] = nextToks[k].toLong()
            }
        }

        val nValid = if (eosStep >= 0) eosStep else max(1, generated.size - 3)
        val out = Array(4) { IntArray(nValid) }
        for (t in 0 until nValid) {
            for (k in 0 until 4) {
                val stepIdx = t + k
                val v = if (stepIdx < generated.size) generated[stepIdx][k] else 0
                out[k][t] = if (v in 0 until codebookSize) v else 0
            }
        }
        return out
    }

    private fun sampleTopKTopP(scores: FloatArray, topK: Int, topP: Float, rng: Random): Int {
        val cands = ArrayList<Pair<Int, Float>>(topK + 1)
        for (i in scores.indices) {
            val s = scores[i]
            if (s <= -1e8f) continue
            if (cands.size < topK) {
                cands.add(Pair(i, s))
                if (cands.size == topK) cands.sortByDescending { it.second }
            } else if (s > cands.last().second) {
                cands[cands.lastIndex] = Pair(i, s)
                cands.sortByDescending { it.second }
            }
        }
        if (cands.isEmpty()) return 0
        cands.sortByDescending { it.second }
        val maxS = cands[0].second
        val probs = FloatArray(cands.size)
        var sum = 0.0
        for (i in cands.indices) {
            val e = exp((cands[i].second - maxS).toDouble())
            probs[i] = e.toFloat()
            sum += e
        }
        var cum = 0f
        var keep = cands.size
        for (i in probs.indices) {
            probs[i] = (probs[i] / sum).toFloat()
            cum += probs[i]
            if (cum >= topP) { keep = i + 1; break }
        }
        var norm = 0f
        for (i in 0 until keep) norm += probs[i]
        var r = rng.nextFloat() * norm
        for (i in 0 until keep) {
            r -= probs[i]
            if (r <= 0f) return cands[i].first
        }
        return cands[0].first
    }

    /** Generate cat vocalization by emotion mood OR fine-grained intent (0..31). */
    fun generateByMood(
        moodId: Int?,
        multiMeow: Boolean = true,
        temperature: Float = 0.86f,
        cfgScale: Float = 2.3f,
    ): MeowGenResult {
        val t0 = System.currentTimeMillis()
        val condTok = if (moodId == null) uncondId else (emoOffset + moodId)
        val isHissMood = moodId == 6
        val minF = if (multiMeow) 140 else 85
        val maxF = if (multiMeow) 235 else 145

        var bestWav = FloatArray(0)
        var bestCodes = Array(4) { IntArray(0) }
        var bestProf: AcousticProfile? = null
        var bestCls: ClassificationResult? = null
        var bestScore = -999f

        for (attempt in 0 until 2) {
            val codes = generateCodesKV(
                condToken = condTok,
                minFrames = minF,
                maxFrames = maxF,
                temperature = temperature - attempt * 0.05f,
                cfgScale = cfgScale + attempt * 0.4f,
            )
            val wav = decodeCodes(codes, denoise = true, isHiss = isHissMood)
            val (_, prof, cls) = classifyAudio(wav)
            val alignHit = if (moodId == null) 1f else cls.probVec[moodId]
            val score = alignHit + (if (prof.snrDb >= 14f) 0.15f else -0.25f)
            if (score > bestScore) {
                bestScore = score; bestWav = wav; bestCodes = codes; bestProf = prof; bestCls = cls
            }
            if (prof.snrDb >= 14f && (moodId == null || cls.probs.take(2).any { it.mood.id == moodId })) break
        }

        return MeowGenResult(
            wav = bestWav,
            codes = bestCodes,
            melGrid = AudioDSP.computeMelGrid(bestWav),
            profile = bestProf!!,
            classification = bestCls!!,
            genMs = System.currentTimeMillis() - t0,
        )
    }

    /**
     * Full Offline Human -> Cat Original-Meaning Translation powered by REAL Qwen3-Embedding-0.6B INT4!
     * Supports long multi-clause dialogues (up to 10 clauses) with sliding context + multi-turn memory,
     * 32-intent original-meaning synthesis, 1024-d semantic Cycle-Consistency Guard, and blind multi-segment back-translation!
     */
    fun translateHumanToCat(
        text: String,
        temperature: Float = 0.86f,
        cfgScale: Float = 2.4f,
    ): MeowGenResult {
        val t0 = System.currentTimeMillis()
        val clauses = splitSemanticClauses(text)
        val hist = getDialogueHistory()
        val dialogueCtx = if (hist.isNotEmpty()) hist.takeLast(2).joinToString(" / ") { "${it.role}:${it.text}" } else ""

        val wavParts = ArrayList<FloatArray>()
        val codeParts = ArrayList<Array<IntArray>>()
        val cycleScores = ArrayList<Float>()
        val semSims = ArrayList<Float>()
        val logs = ArrayList<String>()

        var lastTargetIntent = intents[0]

        for ((ci, clause) in clauses.withIndex()) {
            val prevCl = if (ci > 0) clauses[ci - 1] else ""
            val (targetIntentProbs, _, targetSemVec) = alignClauseSemantics(
                clause = clause,
                prevClause = prevCl,
                dialogueCtx = if (ci == 0) dialogueCtx else "",
            )
            var targetIntentId = 0
            for (i in targetIntentProbs.indices) if (targetIntentProbs[i] > targetIntentProbs[targetIntentId]) targetIntentId = i
            val targetIntent = intents[targetIntentId]
            val targetMoodId = targetIntent.moodId
            lastTargetIntent = targetIntent

            val (baseMinF, baseMaxF, semiBase, gainBase) = intentProsodyControl(targetIntent.key)
            val effUnits = if (clause.contains(' ')) clause.split(' ').size * 2.2f else clause.length.toFloat()
            val lenScale = if (effUnits <= 6f) 0.88f else if (effUnits >= 15f) 1.14f else 1.0f
            val minF = (baseMinF * lenScale).toInt().coerceIn(84, 210)
            val maxF = (baseMaxF * lenScale).toInt().coerceIn(minF + 35, 270)
            val isHissClause = targetIntent.moodKey == "warning"
            val minCleanSnr = if (targetIntent.moodKey in listOf("warning", "angry", "yowl", "affection")) 10f else 16f

            var chosenW = FloatArray(0)
            var chosenC = Array(4) { IntArray(0) }
            var chosenCyc = 0f
            var chosenSem = 0f
            var chosenBackIntent = targetIntent
            var bestQ = -999f

            for (attempt in 0 until 5) {
                val useTok = if (attempt % 2 == 0 || attempt < 3) (intentOffset + targetIntentId) else (emoOffset + targetMoodId)
                val codes = generateCodesKV(
                    condToken = useTok,
                    minFrames = minF,
                    maxFrames = maxF,
                    temperature = (temperature - attempt * 0.025f).coerceAtLeast(0.58f),
                    cfgScale = (cfgScale + attempt * 0.25f).coerceAtMost(4.3f),
                )
                val semiTry = semiBase + if (attempt < 2) 0f else (if (semiBase >= 0f) 0.4f else -0.4f)
                val wav = AudioDSP.shapeProsody(decodeCodes(codes, denoise = true, isHiss = isHissClause), semiTry, gainBase)
                val (_, prof, cls) = classifyAudio(wav)

                var semDot = 0f
                for (d in 0 until embedDim) semDot += targetSemVec[d] * cls.semEmbed[d]
                val semCos = semDot.coerceIn(0f, 1f)

                val top1 = cls.topIntent.id == targetIntentId
                val top2 = cls.topIntents.take(2).any { it.intent.id == targetIntentId }
                val mood1 = cls.topMood.id == targetMoodId
                val intentHit = when {
                    top1 -> 1.0f
                    top2 -> 0.76f
                    mood1 -> 0.50f
                    else -> cls.intentProbVec[targetIntentId]
                }
                val cyc = (0.50f * intentHit + 0.28f * semCos + 0.22f * cls.probVec[targetMoodId]).coerceIn(0f, 1f)
                val snrBonus = if (prof.snrDb >= minCleanSnr) 0.05f else if (prof.snrDb < 6f) -0.18f else -0.04f
                val q = cyc + snrBonus
                if (q > bestQ) {
                    bestQ = q; chosenW = wav; chosenC = codes; chosenCyc = cyc; chosenSem = semCos; chosenBackIntent = cls.topIntent
                }
                if (prof.snrDb >= minCleanSnr && top1 && semCos >= 0.58f && cyc >= 0.78f) break
            }

            cycleScores.add(chosenCyc)
            semSims.add(chosenSem)
            wavParts.add(chosenW)
            codeParts.add(chosenC)
            logs.add(
                "「$clause」→ ${targetIntent.emoji}${targetIntent.zhName} → 盲听还原:${chosenBackIntent.emoji}${chosenBackIntent.zhName} (一致${(chosenCyc * 100).toInt()}% / 语义${(chosenSem * 100).toInt()}%)"
            )
            if (ci < clauses.size - 1) {
                wavParts.add(FloatArray((AudioDSP.SAMPLE_RATE * 0.22f).toInt()))
            }
        }

        val totalSamples = wavParts.sumOf { it.size }
        val fullWav = FloatArray(totalSamples)
        var off = 0
        for (p in wavParts) { p.copyInto(fullWav, off); off += p.size }
        val normWav = AudioDSP.normalizeAudio(fullWav)

        val totalFrames = codeParts.sumOf { it[0].size }
        val fullCodes = Array(4) { IntArray(totalFrames) }
        var fOff = 0
        for (cp in codeParts) {
            val tf = cp[0].size
            for (k in 0 until 4) cp[k].copyInto(fullCodes[k], fOff)
            fOff += tf
        }

        // Blind audio-only multi-segment original-meaning back-translation!
        val backSegments = decodeAudioTimeline(normWav)
        val (_, finalProf, finalCls) = classifyAudio(normWav, includeTimeline = false)
        val finalClsWithSegs = finalCls.copy(segments = backSegments)

        pushMemory("人", text.trim(), lastTargetIntent.zhName, moods[lastTargetIntent.moodId].zhName)

        return MeowGenResult(
            wav = normWav,
            codes = fullCodes,
            melGrid = AudioDSP.computeMelGrid(normWav),
            profile = finalProf,
            classification = finalClsWithSegs,
            genMs = System.currentTimeMillis() - t0,
            cycleConsistencyPct = (cycleScores.average().toFloat() * 100f),
            semanticSimilarityPct = (semSims.average().toFloat() * 100f),
            clausesSummary = logs,
            backSegments = backSegments,
        )
    }

    /** Stateful Multi-Turn Cat <-> AI Dialogue with 32-Intent Original-Meaning Listening & Memory! */
    fun converseWithCat(
        inputWav: FloatArray,
        replyMoodKey: String = "auto",
        temperature: Float = 0.86f,
        cfgScale: Float = 2.3f,
    ): ConverseResult {
        val t0 = System.currentTimeMillis()
        val (inCodes, inProf, inCls) = classifyAudio(inputWav, includeTimeline = true)
        val hist = getDialogueHistory()

        val replyCond = when (replyMoodKey) {
            "free" -> uncondId
            "auto" -> {
                val autoKey = when (inCls.topMood.key) {
                    "food", "isolation" -> "aff_greet"
                    "brushing" -> "groom_chin"
                    "affection" -> "aff_praise"
                    "hunting" -> "hunt_toy"
                    "yowl", "warning" -> "aff_forgive"
                    "angry" -> "warn_boundary"
                    else -> "aff_praise"
                }
                val finalKey = if (hist.isNotEmpty() && hist.last().moodZh in listOf("警戒哈气", "炸毛对线") && inCls.topMood.key !in listOf("warning", "angry")) {
                    "aff_forgive"
                } else autoKey
                val repIt = intents.firstOrNull { it.key == finalKey } ?: intents[12]
                intentOffset + repIt.id
            }
            else -> {
                val mid = moods.firstOrNull { it.key == replyMoodKey }?.id ?: 3
                emoOffset + mid
            }
        }

        val minF = max(60, min(110, (inCodes[0].size * 0.75f).toInt()))
        val maxF = min(165, minF + 65)
        val repCodes = generateCodesKV(
            condToken = replyCond,
            promptCodes = inCodes,
            promptCondToken = intentOffset + inCls.topIntent.id,
            minFrames = minF,
            maxFrames = maxF,
            temperature = temperature,
            cfgScale = cfgScale,
        )
        val repWav = decodeCodes(repCodes, denoise = true)
        val (_, repProf, repCls) = classifyAudio(repWav)
        val reply = MeowGenResult(
            wav = repWav,
            codes = repCodes,
            melGrid = AudioDSP.computeMelGrid(repWav),
            profile = repProf,
            classification = repCls,
            genMs = System.currentTimeMillis() - t0,
        )

        pushMemory("猫", inCls.translation, inCls.topIntent.zhName, inCls.topMood.zhName)
        pushMemory("AI", repCls.translation, repCls.topIntent.zhName, repCls.topMood.zhName)

        return ConverseResult(
            inputWav = inputWav,
            inputProfile = inProf,
            inputClass = inCls,
            inputMel = AudioDSP.computeMelGrid(inputWav),
            reply = reply,
            totalMs = System.currentTimeMillis() - t0,
            memoryTurns = getDialogueHistory().size,
        )
    }
}
