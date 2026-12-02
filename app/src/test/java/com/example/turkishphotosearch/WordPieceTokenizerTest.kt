package com.example.turkishphotosearch

import com.example.turkishphotosearch.ml.WordPieceTokenizer
import org.junit.Assert.assertArrayEquals
import org.junit.Test

class WordPieceTokenizerTest {

    private val sampleVocab = mapOf(
        "[PAD]" to 0,
        "[UNK]" to 100,
        "[CLS]" to 101,
        "[SEP]" to 102,
        "İstanbul" to 500,
        "'" to 501,
        "da" to 502,
        "güneş" to 600,
        "##li" to 601,
        "sahil" to 602,
        "##de" to 603,
        "köpek" to 700
    )

    @Test
    fun turkceKarakterEkVeNoktalamaDogruParcalanmali() {
        val tokenizer = WordPieceTokenizer(vocab = sampleVocab, maxLength = 12)

        val result = tokenizer.tokenize("İstanbul'da güneşli sahilde köpek")

        assertArrayEquals(
            longArrayOf(101, 500, 501, 502, 600, 601, 602, 603, 700, 102, 0, 0),
            result.inputIds
        )
        assertArrayEquals(
            longArrayOf(1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0),
            result.attentionMask
        )
    }

    @Test
    fun buyukKucukHarfDuyarliligiKorunmaliVeBilinmeyenKelimeUnkOlmali() {
        val tokenizer = WordPieceTokenizer(vocab = sampleVocab, maxLength = 5)

        val result = tokenizer.tokenize("istanbul")

        assertArrayEquals(longArrayOf(101, 100, 102, 0, 0), result.inputIds)
        assertArrayEquals(longArrayOf(1, 1, 1, 0, 0), result.attentionMask)
    }

    @Test
    fun uzunMetinMaxLengthSinirindaKirpilmali() {
        val tokenizer = WordPieceTokenizer(vocab = sampleVocab, maxLength = 4)

        val result = tokenizer.tokenize("köpek köpek köpek köpek")

        assertArrayEquals(longArrayOf(101, 700, 700, 102), result.inputIds)
        assertArrayEquals(longArrayOf(1, 1, 1, 1), result.attentionMask)
    }

    @Test
    fun bosMetinSadeceClsVeSepUretmeli() {
        val tokenizer = WordPieceTokenizer(vocab = sampleVocab, maxLength = 4)

        val result = tokenizer.tokenize("   ")

        assertArrayEquals(longArrayOf(101, 102, 0, 0), result.inputIds)
        assertArrayEquals(longArrayOf(1, 1, 0, 0), result.attentionMask)
    }
}