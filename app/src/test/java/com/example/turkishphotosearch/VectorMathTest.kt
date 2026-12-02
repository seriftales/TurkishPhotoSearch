package com.example.turkishphotosearch

import com.example.turkishphotosearch.ml.IndexedVector
import com.example.turkishphotosearch.ml.SemanticSearchEngine
import com.example.turkishphotosearch.ml.VectorMath
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test

class VectorMathTest {

    @Test
    fun ayniVektorlerIcinBenzerlikBirOlmali() {
        val v1 = floatArrayOf(1f, 2f, 3f)
        val v2 = floatArrayOf(1f, 2f, 3f)

        val score = VectorMath.cosineSimilarity(v1, v2)
        assertEquals(1.0f, score, 0.0001f)
    }

    @Test
    fun alakasizDikVektorlerIcinBenzerlikSifirOlmali() {
        val v1 = floatArrayOf(1f, 0f, 0f)
        val v2 = floatArrayOf(0f, 1f, 0f)

        val score = VectorMath.cosineSimilarity(v1, v2)
        assertEquals(0.0f, score, 0.0001f)
    }

    @Test
    fun floatVeByteDonusumuVeriKaybetmemeli() {
        val original = floatArrayOf(0.123f, -0.456f, 0.789f, 0.0f)

        val bytes = VectorMath.floatArrayToByteArray(original)
        val restored = VectorMath.byteArrayToFloatArray(bytes)

        assertEquals(original.size * 4, bytes.size)
        assertArrayEquals(original, restored, 0.00001f)
    }

    @Test
    fun aramaMotoruEnYakinFotografiEnUsteKoymali() {
        val engine = SemanticSearchEngine()
        val query = floatArrayOf(1f, 0f, 0f)

        val photos = listOf(
            IndexedVector(mediaStoreId = 10L, embedding = floatArrayOf(0f, 1f, 0f)),
            IndexedVector(mediaStoreId = 20L, embedding = floatArrayOf(0.9f, 0.1f, 0f)),
            IndexedVector(mediaStoreId = 30L, embedding = floatArrayOf(0.6f, 0.8f, 0f))
        )

        val results = engine.search(queryEmbedding = query, indexedPhotos = photos, minScore = 0.2f)

        assertEquals(2, results.size)
        assertEquals(20L, results[0].mediaStoreId)
        assertEquals(30L, results[1].mediaStoreId)
    }
}