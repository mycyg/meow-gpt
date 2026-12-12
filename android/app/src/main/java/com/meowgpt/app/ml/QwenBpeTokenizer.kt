package com.meowgpt.app.ml

import android.content.Context
import org.json.JSONObject
import java.io.BufferedReader
import java.io.InputStreamReader

/**
 * Pure-Kotlin Byte-Level BPE Tokenizer compatible with Qwen2 / Qwen3 / Qwen3-Embedding-0.6B.
 * Reads standard HuggingFace `qwen3_vocab.json` and `qwen3_merges.txt` from assets, achieving
 * exact token-ID parity with HuggingFace AutoTokenizer without requiring JNI/C++ tokenizers.
 */
class QwenBpeTokenizer(context: Context, assetDir: String = "models") {

    private val encoder: HashMap<String, Int> = HashMap(160000)
    private val bpeRanks: HashMap<Pair<String, String>, Int> = HashMap(160000)
    private val byteEncoder: Array<String> = Array(256) { "" }
    private val cache: HashMap<String, List<Int>> = HashMap(4096)

    // Standard Qwen2/Qwen3 pre-tokenization regex (splits contractions, CJK chars, words, numbers, punctuation)
    private val pat = Regex(
        """(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
    )

    val eosTokenId: Int
    val padTokenId: Int

    init {
        buildByteEncoder()

        // Load vocab.json
        val vocabJson = context.assets.open("$assetDir/qwen3_vocab.json").bufferedReader(Charsets.UTF_8).use { it.readText() }
        val obj = JSONObject(vocabJson)
        val keys = obj.keys()
        while (keys.hasNext()) {
            val k = keys.next()
            encoder[k] = obj.getInt(k)
        }

        // Load merges.txt
        context.assets.open("$assetDir/qwen3_merges.txt").use { ins ->
            BufferedReader(InputStreamReader(ins, Charsets.UTF_8)).use { br ->
                var rank = 0
                var line: String?
                while (br.readLine().also { line = it } != null) {
                    val s = line!!
                    if (s.isEmpty() || s.startsWith("#version")) continue
                    val sp = s.indexOf(' ')
                    if (sp > 0) {
                        bpeRanks[Pair(s.substring(0, sp), s.substring(sp + 1))] = rank++
                    }
                }
            }
        }

        eosTokenId = encoder["<|endoftext|>"] ?: 151643
        padTokenId = eosTokenId
    }

    private fun buildByteEncoder() {
        val bs = ArrayList<Int>(256)
        for (b in '!'.code..'~'.code) bs.add(b)
        for (b in '¡'.code..'¬'.code) bs.add(b)
        for (b in '®'.code..'ÿ'.code) bs.add(b)
        val cs = ArrayList<Int>(bs)
        var n = 0
        for (b in 0 until 256) {
            if (!bs.contains(b)) {
                bs.add(b)
                cs.add(256 + n)
                n++
            }
        }
        for (i in bs.indices) {
            byteEncoder[bs[i]] = cs[i].toChar().toString()
        }
    }

    private fun bpe(token: String): List<String> {
        if (token.length <= 1) return listOf(token)
        var word = ArrayList<String>(token.length)
        for (ch in token) word.add(ch.toString())

        while (word.size > 1) {
            var bestRank = Int.MAX_VALUE
            var bestPair: Pair<String, String>? = null
            for (i in 0 until word.size - 1) {
                val p = Pair(word[i], word[i + 1])
                val r = bpeRanks[p]
                if (r != null && r < bestRank) {
                    bestRank = r
                    bestPair = p
                }
            }
            if (bestPair == null) break

            val first = bestPair.first
            val second = bestPair.second
            val nextWord = ArrayList<String>(word.size)
            var i = 0
            while (i < word.size) {
                if (i < word.size - 1 && word[i] == first && word[i + 1] == second) {
                    nextWord.add(first + second)
                    i += 2
                } else {
                    nextWord.add(word[i])
                    i += 1
                }
            }
            word = nextWord
        }
        return word
    }

    /** Encode arbitrary UTF-8 Chinese/English text into Qwen3 token IDs (appends <|endoftext|> as required by Qwen3-Embedding). */
    fun encodeForEmbedding(text: String, maxLen: Int = 192): Pair<LongArray, LongArray> {
        val ids = ArrayList<Int>(64)
        for (m in pat.findAll(text)) {
            val piece = m.value
            val cached = cache[piece]
            if (cached != null) {
                ids.addAll(cached)
            } else {
                val bytes = piece.toByteArray(Charsets.UTF_8)
                val sb = StringBuilder(bytes.size)
                for (b in bytes) {
                    sb.append(byteEncoder[b.toInt() and 0xFF])
                }
                val bpeTokens = bpe(sb.toString())
                val pieceIds = ArrayList<Int>(bpeTokens.size)
                for (bt in bpeTokens) {
                    val id = encoder[bt]
                    if (id != null) pieceIds.add(id)
                }
                if (cache.size < 8192) cache[piece] = pieceIds
                ids.addAll(pieceIds)
            }
            if (ids.size >= maxLen - 1) break
        }
        if (ids.size > maxLen - 1) {
            while (ids.size > maxLen - 1) ids.removeAt(ids.size - 1)
        }
        ids.add(eosTokenId)

        val n = ids.size
        val inputIds = LongArray(n) { ids[it].toLong() }
        val attnMask = LongArray(n) { 1L }
        return Pair(inputIds, attnMask)
    }
}
