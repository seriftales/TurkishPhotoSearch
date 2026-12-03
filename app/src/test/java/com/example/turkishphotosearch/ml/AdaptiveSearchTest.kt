package com.example.turkishphotosearch.ml

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.sqrt

class AdaptiveSearchTest {

    private val engine = SemanticSearchEngine()
    private val query = floatArrayOf(1f, 0f)

    // Sorgu [1, 0] ile tam olarak 'score' kosinus benzerligi veren 2B birim vektor
    private fun vectorWithScore(id: Long, score: Float): IndexedVector {
        val y = sqrt((1.0 - score * score).coerceAtLeast(0.0)).toFloat()
        return IndexedVector(mediaStoreId = id, embedding = floatArrayOf(score, y))
    }

    @Test
    fun gucluZirvedeAlakasizKuyruguKesmeli() {
        val photos = mutableListOf<IndexedVector>()
        // 3 guclu eslesme (kedi ornegi)
        photos.add(vectorWithScore(1L, 0.275f))
        photos.add(vectorWithScore(2L, 0.270f))
        photos.add(vectorWithScore(3L, 0.262f))
        // 30 arka plan gurultusu (0.19 - 0.235 arasi)
        for (i in 0 until 30) {
            val bgScore = 0.190f + (i / 29f) * 0.045f
            photos.add(vectorWithScore(100L + i, bgScore))
        }

        val result = engine.searchAdaptive(query, photos)

        assertEquals(3, result.matches.size)
        assertEquals(listOf(1L, 2L, 3L), result.matches.map { it.mediaStoreId })
        assertTrue(result.diagnostics.effectiveThreshold >= 0.254f)
    }

    @Test
    fun tumSkorlarTabanAltindaysaSifirSonucDonmeli() {
        val photos = (1L..25L).map { id -> vectorWithScore(id, 0.15f + (id * 0.002f)) }

        val result = engine.searchAdaptive(query, photos)

        assertTrue(result.matches.isEmpty())
    }

    @Test
    fun kucukGalerideIstatistikBarajiDevreyeGirmemeli() {
        val photos = listOf(
            vectorWithScore(1L, 0.260f),
            vectorWithScore(2L, 0.245f),
            vectorWithScore(3L, 0.225f)
        )

        val result = engine.searchAdaptive(query, photos)

        // n=3 < 20 oldugu icin yalnizca max(0.22, 0.26 - 0.02 = 0.24) uygulanir
        assertEquals(listOf(1L, 2L), result.matches.map { it.mediaStoreId })
    }

    @Test
    fun tumFotograflarOzdesSkordaysaSifiraBolmeVeyaCokmeOlmamali() {
        val photos = (1L..25L).map { id -> vectorWithScore(id, 0.250f) }

        val result = engine.searchAdaptive(query, photos)

        assertEquals(25, result.matches.size)
        assertEquals(0f, result.diagnostics.madSigma, 1e-5f)
    }
}