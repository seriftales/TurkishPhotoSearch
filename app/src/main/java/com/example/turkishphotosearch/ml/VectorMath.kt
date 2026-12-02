package com.example.turkishphotosearch.ml

import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.sqrt

// 'object' Kotlin'de tek bir kopya (Singleton) yardımcı sınıf demektir.
// Nesne üretmeden doğrudan VectorMath.cosineSimilarity(...) diye çağırabiliriz.
object VectorMath {

    // Bir vektörün uzunluğunu 1'e ölçekler (L2 normalizasyonu).
    fun l2Normalize(vector: FloatArray): FloatArray {
        var sumSquares = 0.0
        for (value in vector) {
            sumSquares += value * value
        }
        val norm = sqrt(sumSquares).toFloat()

        // Tüm elemanları 0 olan bir vektörde sıfıra bölme (NaN) hatasını önler.
        if (norm == 0f) return FloatArray(vector.size)

        return FloatArray(vector.size) { i -> vector[i] / norm }
    }

    // İki vektör arasındaki Kosinüs Benzerliğini (-1.0 ile +1.0 arası) hesaplar.
    // 1.0 = birebir aynı anlam, 0.0 = tamamen alakasız.
    fun cosineSimilarity(a: FloatArray, b: FloatArray): Float {
        require(a.size == b.size) {
            "Vektör boyutları eşit olmalıdır: ${a.size} != ${b.size}"
        }

        var dotProduct = 0.0
        var normA = 0.0
        var normB = 0.0

        for (i in a.indices) {
            dotProduct += a[i] * b[i]
            normA += a[i] * a[i]
            normB += b[i] * b[i]
        }

        val denominator = sqrt(normA) * sqrt(normB)
        if (denominator == 0.0) return 0f

        return (dotProduct / denominator).toFloat()
    }

    // FloatArray'i Room veritabanında hızlı saklamak için ByteArray'e çevirir.
    // Her Float 4 bayt yer kaplar.
    fun floatArrayToByteArray(floats: FloatArray): ByteArray {
        val buffer = ByteBuffer
            .allocate(floats.size * 4)
            .order(ByteOrder.LITTLE_ENDIAN)
        for (value in floats) {
            buffer.putFloat(value)
        }
        return buffer.array()
    }

    // Veritabanından okunan ByteArray'i tekrar FloatArray'e çevirir.
    fun byteArrayToFloatArray(bytes: ByteArray): FloatArray {
        require(bytes.size % 4 == 0) {
            "Geçersiz ByteArray uzunluğu: ${bytes.size} (4'ün katı olmalı)"
        }
        val buffer = ByteBuffer
            .wrap(bytes)
            .order(ByteOrder.LITTLE_ENDIAN)
        val count = bytes.size / 4
        return FloatArray(count) { buffer.float }
    }
}