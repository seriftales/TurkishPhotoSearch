package com.example.turkishphotosearch.ml

import android.content.Context
import org.json.JSONObject
import java.io.BufferedReader
import java.io.InputStream
import java.io.InputStreamReader
import java.text.Normalizer

class SiglipTokenizer(
    private val pieceToId: Map<String, Int>,
    private val scores: FloatArray,
    val maxLength: Int = 64,
    val padTokenId: Int = 1,
    val eosTokenId: Int = 1,
    val unkTokenId: Int = 2
) {
    private val maxPieceLength: Int = pieceToId.keys.maxOfOrNull { it.length } ?: 16

    fun encode(text: String): LongArray {
        val normalized = normalize(text)
        val tokens = mutableListOf<Int>()

        if (normalized.isNotEmpty()) {
            tokens.addAll(viterbiEncode(normalized))
        }

        val result = LongArray(maxLength) { padTokenId.toLong() }
        val limit = minOf(tokens.size, maxLength - 1)
        for (i in 0 until limit) {
            result[i] = tokens[i].toLong()
        }
        result[limit] = eosTokenId.toLong()
        return result
    }

    private fun normalize(text: String): String {
        val nfkc = Normalizer.normalize(text, Normalizer.Form.NFKC)
        val lowered = nfkc.lowercase(java.util.Locale("tr", "TR"))
        val noPunct = lowered.replace(Regex("[!\"#\$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~]"), "")
        val collapsed = noPunct.trim().replace(Regex("\\s+"), " ")
        if (collapsed.isEmpty()) return ""
        return "\u2581" + collapsed.replace(" ", "\u2581")
    }

    private fun viterbiEncode(text: String): List<Int> {
        val n = text.length
        val bestScore = FloatArray(n + 1) { Float.NEGATIVE_INFINITY }
        val bestPrev = IntArray(n + 1) { -1 }
        val bestTokenId = IntArray(n + 1) { unkTokenId }
        bestScore[0] = 0f

        for (i in 0 until n) {
            if (bestScore[i] == Float.NEGATIVE_INFINITY) continue

            val maxEnd = minOf(n, i + maxPieceLength)
            var matchedAny = false

            for (end in (i + 1)..maxEnd) {
                val sub = text.substring(i, end)
                val id = pieceToId[sub]
                if (id != null) {
                    matchedAny = true
                    val candidateScore = bestScore[i] + scores[id]
                    if (candidateScore > bestScore[end]) {
                        bestScore[end] = candidateScore
                        bestPrev[end] = i
                        bestTokenId[end] = id
                    }
                }
            }

            if (!matchedAny) {
                val end = i + 1
                val candidateScore = bestScore[i] - 100f
                if (candidateScore > bestScore[end]) {
                    bestScore[end] = candidateScore
                    bestPrev[end] = i
                    bestTokenId[end] = unkTokenId
                }
            }
        }

        val reversed = ArrayList<Int>()
        var cursor = n
        while (cursor > 0) {
            val prev = bestPrev[cursor]
            if (prev < 0) break
            reversed.add(bestTokenId[cursor])
            cursor = prev
        }
        reversed.reverse()
        return reversed
    }

    companion object {
        fun fromAssets(
            context: Context,
            vocabAsset: String = "siglip_vocab.tsv",
            configAsset: String = "siglip_config.json"
        ): SiglipTokenizer {
            val configText = context.assets.open(configAsset).bufferedReader().use { it.readText() }
            val config = JSONObject(configText)
            return fromStreams(
                vocabStream = context.assets.open(vocabAsset),
                maxLength = config.optInt("max_length", 64),
                padTokenId = config.optInt("pad_token_id", 1),
                eosTokenId = config.optInt("eos_token_id", 1),
                unkTokenId = config.optInt("unk_token_id", 2)
            )
        }

        fun fromStreams(
            vocabStream: InputStream,
            maxLength: Int = 64,
            padTokenId: Int = 1,
            eosTokenId: Int = 1,
            unkTokenId: Int = 2
        ): SiglipTokenizer {
            val pieceToId = HashMap<String, Int>(260_000)
            val scoreList = ArrayList<Float>(260_000)

            BufferedReader(InputStreamReader(vocabStream, Charsets.UTF_8)).use { reader ->
                var id = 0
                reader.forEachLine { line ->
                    val tabIdx = line.lastIndexOf('\t')
                    if (tabIdx > 0) {
                        val piece = line.substring(0, tabIdx)
                        val score = line.substring(tabIdx + 1).toFloatOrNull() ?: -100f
                        pieceToId[piece] = id
                        scoreList.add(score)
                    } else {
                        scoreList.add(-100f)
                    }
                    id++
                }
            }

            return SiglipTokenizer(
                pieceToId = pieceToId,
                scores = scoreList.toFloatArray(),
                maxLength = maxLength,
                padTokenId = padTokenId,
                eosTokenId = eosTokenId,
                unkTokenId = unkTokenId
            )
        }
    }
}