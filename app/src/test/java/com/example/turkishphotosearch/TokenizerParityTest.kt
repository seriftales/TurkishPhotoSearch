package com.example.turkishphotosearch

import com.example.turkishphotosearch.ml.WordPieceTokenizer
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class TokenizerParityTest {

    private fun resolveProjectFile(relativeFromApp: String): File {
        val direct = File(relativeFromApp)
        if (direct.exists()) return direct
        val fromRoot = File("app/$relativeFromApp")
        if (fromRoot.exists()) return fromRoot
        error("Dosya bulunamadi: $relativeFromApp (Once tools/export_models.py calistirilmali)")
    }

    @Test
    fun kotlinTokenizerGercekVocabIleHuggingFaceCiktisiylaBirebirEslesmeli() {
        val vocabFile = resolveProjectFile("src/main/assets/vocab.txt")
        val goldenFile = resolveProjectFile("src/test/resources/tokenizer_golden.tsv")

        val vocabLines = vocabFile.readLines(Charsets.UTF_8)
        assertTrue("vocab.txt cok kucuk gorunuyor: ${vocabLines.size}", vocabLines.size > 100_000)

        val tokenizer = WordPieceTokenizer.fromVocabLines(vocabLines, maxLength = 128)
        val goldenLines = goldenFile.readLines(Charsets.UTF_8).filter { it.isNotBlank() }
        assertTrue("Altin test dosyasi bos olamaz", goldenLines.size >= 10)

        for ((index, line) in goldenLines.withIndex()) {
            val parts = line.split("\t")
            val query = parts[0]
            val expectedIds = parts[1].split(",").map { it.toLong() }.toLongArray()
            val expectedMask = parts[2].split(",").map { it.toLong() }.toLongArray()

            val actual = tokenizer.tokenize(query)

            assertArrayEquals(
                "input_ids uyusmadi! Satir #${index + 1} Sorgu: \"$query\"",
                expectedIds,
                actual.inputIds
            )
            assertArrayEquals(
                "attention_mask uyusmadi! Satir #${index + 1} Sorgu: \"$query\"",
                expectedMask,
                actual.attentionMask
            )
        }
    }
}