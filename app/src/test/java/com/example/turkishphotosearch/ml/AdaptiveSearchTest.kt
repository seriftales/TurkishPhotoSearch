package com.example.turkishphotosearch.ml

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.sqrt

class AdaptiveSearchTest {

    private val engine = SemanticSearchEngine()
    private val query = floatArrayOf(1f, 0f)

    // Sorgu [1, 0] ile tam olarak 'cosine' benzerligi veren 2B birim vektor
    private fun vectorWithCosine(id: Long, cosine: Float): IndexedVector {
        val y = sqrt((1.0 - cosine * cosine).coerceAtLeast(0.0)).toFloat()
        return IndexedVector(mediaStoreId = id, embedding = floatArrayOf(cosine, y))
    }

    @Test
    fun gucluZirvedeAlakasizKuyruguKesmeli() {
        val photos = mutableListOf<IndexedVector>()
        // 3 guclu eslesme (Sigmoid ~0.61, ~0.47, ~0.34)
        photos.add(vectorWithCosine(1L, 0.120f))
        photos.add(vectorWithCosine(2L, 0.115f))
        photos.add(vectorWithCosine(3L, 0.110f))
        // 30 arka plan gurultusu (Sigmoid < 0.0007)
        for (i in 0 until 30) {
            val bgCosine = 0.020f + (i / 29f) * 0.030f
            photos.add(vectorWithCosine(100L + i, bgCosine))
        }

        val result = engine.searchAdaptive(query, photos)

        assertEquals(3, result.matches.size)
        assertEquals(listOf(1L, 2L, 3L), result.matches.map { it.mediaStoreId })
        assertTrue(result.diagnostics.effectiveThreshold >= 0.15f)
    }

    @Test
    fun tumSkorlarTabanAltindaysaSifirSonucDonmeli() {
        // Maksimum Sigmoid ~0.0002 (< 0.0015 hardMinScore)
        val photos = (1L..25L).map { id -> vectorWithCosine(id, 0.010f + (id * 0.001f)) }

        val result = engine.searchAdaptive(query, photos)

        assertTrue(result.matches.isEmpty())
    }

    @Test
    fun kucukGalerideIstatistikBarajiDevreyeGirmemeli() {
        val photos = listOf(
            vectorWithCosine(1L, 0.120f), // Sigmoid ~0.607
            vectorWithCosine(2L, 0.110f), // Sigmoid ~0.337
            vectorWithCosine(3L, 0.090f)  // Sigmoid ~0.052
        )

        val result = engine.searchAdaptive(query, photos)

        assertEquals(listOf(1L, 2L), result.matches.map { it.mediaStoreId })
    }

    @Test
    fun tumFotograflarOzdesSkordaysaSifiraBolmeVeyaCokmeOlmamali() {
        val photos = (1L..25L).map { id -> vectorWithCosine(id, 0.100f) }

        val result = engine.searchAdaptive(query, photos)

        assertEquals(25, result.matches.size)
        assertEquals(0f, result.diagnostics.madSigma, 1e-5f)
    }
}