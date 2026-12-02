package com.example.turkishphotosearch.ml

data class TokenizedInput(
    val inputIds: LongArray,
    val attentionMask: LongArray
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (javaClass != other?.javaClass) return false
        other as TokenizedInput
        return inputIds.contentEquals(other.inputIds) &&
                attentionMask.contentEquals(other.attentionMask)
    }

    override fun hashCode(): Int {
        var result = inputIds.contentHashCode()
        result = 31 * result + attentionMask.contentHashCode()
        return result
    }
}

class WordPieceTokenizer(
    private val vocab: Map<String, Int>,
    val maxLength: Int = 128,
    private val maxInputCharsPerWord: Int = 200
) {
    private val padTokenId: Long = (vocab["[PAD]"] ?: 0).toLong()
    private val unkTokenId: Long = (vocab["[UNK]"] ?: 100).toLong()
    private val clsTokenId: Long = (vocab["[CLS]"] ?: 101).toLong()
    private val sepTokenId: Long = (vocab["[SEP]"] ?: 102).toLong()

    init {
        require(maxLength >= 2) { "maxLength en az 2 olmalıdır ([CLS] ve [SEP] için)." }
    }

    fun tokenize(text: String): TokenizedInput {
        val basicTokens = basicTokenize(text)
        val wordPieceIds = mutableListOf<Long>()

        for (token in basicTokens) {
            wordPieceIds.addAll(wordPieceTokenize(token))
        }

        val maxContentTokens = maxLength - 2
        val truncated = if (wordPieceIds.size > maxContentTokens) {
            wordPieceIds.subList(0, maxContentTokens)
        } else {
            wordPieceIds
        }

        val inputIds = LongArray(maxLength) { padTokenId }
        val attentionMask = LongArray(maxLength) { 0L }

        var index = 0
        inputIds[index] = clsTokenId
        attentionMask[index] = 1L
        index++

        for (id in truncated) {
            inputIds[index] = id
            attentionMask[index] = 1L
            index++
        }

        inputIds[index] = sepTokenId
        attentionMask[index] = 1L

        return TokenizedInput(inputIds = inputIds, attentionMask = attentionMask)
    }

    private fun basicTokenize(text: String): List<String> {
        val cleaned = cleanText(text)
        val whitespaceTokens = cleaned.trim().split(Regex("\\s+")).filter { it.isNotEmpty() }
        val output = mutableListOf<String>()

        for (token in whitespaceTokens) {
            output.addAll(splitOnPunctuation(token))
        }
        return output
    }

    private fun cleanText(text: String): String {
        val sb = StringBuilder(text.length)
        for (ch in text) {
            if (ch == '\u0000' || ch == '\uFFFD' || isControl(ch)) continue
            if (ch.isWhitespace()) {
                sb.append(' ')
            } else {
                sb.append(ch)
            }
        }
        return sb.toString()
    }

    private fun splitOnPunctuation(token: String): List<String> {
        val result = mutableListOf<String>()
        val current = StringBuilder()

        for (ch in token) {
            if (isPunctuation(ch)) {
                if (current.isNotEmpty()) {
                    result.add(current.toString())
                    current.clear()
                }
                result.add(ch.toString())
            } else {
                current.append(ch)
            }
        }
        if (current.isNotEmpty()) {
            result.add(current.toString())
        }
        return result
    }

    private fun wordPieceTokenize(token: String): List<Long> {
        if (token.length > maxInputCharsPerWord) {
            return listOf(unkTokenId)
        }

        val ids = mutableListOf<Long>()
        var start = 0
        var isBad = false

        while (start < token.length) {
            var end = token.length
            var matchedId: Int? = null

            while (start < end) {
                val piece = token.substring(start, end)
                val candidate = if (start > 0) "##$piece" else piece
                val id = vocab[candidate]
                if (id != null) {
                    matchedId = id
                    break
                }
                end--
            }

            if (matchedId == null) {
                isBad = true
                break
            }

            ids.add(matchedId.toLong())
            start = end
        }

        return if (isBad) listOf(unkTokenId) else ids
    }

    private fun isControl(ch: Char): Boolean {
        if (ch == '\t' || ch == '\n' || ch == '\r') return false
        val type = Character.getType(ch).toByte()
        return type == Character.CONTROL || type == Character.FORMAT
    }

    private fun isPunctuation(ch: Char): Boolean {
        val cp = ch.code
        if (cp in 33..47 || cp in 58..64 || cp in 91..96 || cp in 123..126) {
            return true
        }
        return when (Character.getType(ch).toByte()) {
            Character.DASH_PUNCTUATION,
            Character.START_PUNCTUATION,
            Character.END_PUNCTUATION,
            Character.CONNECTOR_PUNCTUATION,
            Character.OTHER_PUNCTUATION,
            Character.INITIAL_QUOTE_PUNCTUATION,
            Character.FINAL_QUOTE_PUNCTUATION -> true
            else -> false
        }
    }

    companion object {
        fun fromVocabLines(lines: List<String>, maxLength: Int = 128): WordPieceTokenizer {
            val vocabMap = HashMap<String, Int>(lines.size)
            lines.forEachIndexed { index, rawLine ->
                val token = rawLine.trimEnd('\r', '\n')
                if (token.isNotEmpty()) {
                    vocabMap[token] = index
                }
            }
            return WordPieceTokenizer(vocab = vocabMap, maxLength = maxLength)
        }
    }
}