package com.example.turkishphotosearch.ml

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class SiglipTokenizerTest {

    @Test
    fun `turkish golden queries match python sentencepiece output`() {
        val vocabFile = File("src/main/assets/siglip_vocab.tsv")
        val goldenFile = File("src/test/resources/siglip_tokenizer_golden.tsv")
        val configFile = File("src/main/assets/siglip_config.json")

        assertTrue("siglip_vocab.tsv bulunamadi", vocabFile.exists())
        assertTrue("siglip_tokenizer_golden.tsv bulunamadi", goldenFile.exists())
        assertTrue("siglip_config.json bulunamadi", configFile.exists())

        val configText = configFile.readText(Charsets.UTF_8)
        fun extractInt(key: String, default: Int): Int {
            val match = Regex("\"$key\"\\s*:\\s*(\\d+)").find(configText)
            return match?.groupValues?.get(1)?.toIntOrNull() ?: default
        }

        val tokenizer = vocabFile.inputStream().use { stream ->
            SiglipTokenizer.fromStreams(
                vocabStream = stream,
                maxLength = extractInt("max_length", 64),
                padTokenId = extractInt("pad_token_id", 1),
                eosTokenId = extractInt("eos_token_id", 1),
                unkTokenId = extractInt("unk_token_id", 2)
            )
        }

        val lines = goldenFile.readLines(Charsets.UTF_8).filter { it.isNotBlank() }
        assertTrue("Golden dosya bos", lines.isNotEmpty())

        for (line in lines) {
            val parts = line.split("\t")
            val query = parts[0]
            val expectedIds = parts[1].split(",").map { it.toLong() }.toLongArray()
            val actualIds = tokenizer.encode(query)

            assertArrayEquals("Uyusmazlik -> '$query'", expectedIds, actualIds)
        }
    }
}