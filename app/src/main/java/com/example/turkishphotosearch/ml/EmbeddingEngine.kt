package com.example.turkishphotosearch.ml

import android.graphics.Bitmap

interface EmbeddingEngine {

    val embeddingDimension: Int

    suspend fun encodeImage(bitmap: Bitmap): FloatArray

    suspend fun encodeText(turkishQuery: String): FloatArray
}