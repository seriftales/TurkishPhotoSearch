package com.example.turkishphotosearch

import android.graphics.Bitmap
import android.graphics.Color
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.example.turkishphotosearch.ml.OnnxEmbeddingEngine
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import kotlin.math.abs
import kotlin.math.sqrt
import kotlin.system.measureTimeMillis

@RunWith(AndroidJUnit4::class)
class OnnxEngineInstrumentedTest {

    private fun dot(a: FloatArray, b: FloatArray): Float {
        var s = 0f
        for (i in a.indices) s += a[i] * b[i]
        return s
    }

    private fun l2Norm(v: FloatArray): Float {
        var s = 0.0
        for (x in v) s += x * x
        return sqrt(s).toFloat()
    }

    @Test
    fun textVeVisionModelleriCihazdaCalismaliVeAnlamsalTutarlilikGöstermeli() = runBlocking {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val engine = OnnxEmbeddingEngine(context)

        try {
            // 1) Ilk cagri (model kopyalama + oturum acma dahil cold-start)
            lateinit var vDogBeach: FloatArray
            val coldTextMs = measureTimeMillis {
                vDogBeach = engine.encodeText("sahilde koşan köpek")
            }

            // 2) Sicak metin cikarimlari (warm inference)
            lateinit var vDogSea: FloatArray
            lateinit var vKeyboard: FloatArray
            val warmTextMs = measureTimeMillis {
                vDogSea = engine.encodeText("deniz kenarında köpek")
                vKeyboard = engine.encodeText("bilgisayar klavyesi ve fare")
            }

            assertEquals(512, vDogBeach.size)
            assertTrue("L2 norm 1 olmali", abs(l2Norm(vDogBeach) - 1f) < 1e-3f)

            val simRelated = dot(vDogBeach, vDogSea)
            val simUnrelated = dot(vDogBeach, vKeyboard)
            Log.i(
                TAG,
                "TEXT cold=${coldTextMs}ms | warm(2 sorgu)=${warmTextMs}ms | " +
                        "sim(kopek-sahil vs kopek-deniz)=%.4f | sim(kopek vs klavye)=%.4f".format(
                            simRelated,
                            simUnrelated
                        )
            )
            assertTrue(
                "Yakin Turkce sorgular uzak sorgudan daha yuksek skor vermeli! related=$simRelated unrelated=$simUnrelated",
                simRelated > simUnrelated + 0.10f
            )

            // 3) Vision modeline gecis (Text oturumu otomatik kapanir, Vision acilir)
            val sampleBitmap = Bitmap.createBitmap(320, 200, Bitmap.Config.ARGB_8888).apply {
                eraseColor(Color.rgb(30, 144, 255))
            }
            lateinit var vImage: FloatArray
            val coldVisionMs = measureTimeMillis {
                vImage = engine.encodeBitmap(sampleBitmap)
            }
            val warmVisionMs = measureTimeMillis {
                engine.encodeBitmap(sampleBitmap)
            }
            sampleBitmap.recycle()

            assertEquals(512, vImage.size)
            assertTrue("Gorsel L2 norm 1 olmali", abs(l2Norm(vImage) - 1f) < 1e-3f)
            Log.i(TAG, "VISION cold=${coldVisionMs}ms | warm=${warmVisionMs}ms")

            // 4) Vision -> Text geri donus swap kontrolu (cokme olmamali)
            val swapBackVec = engine.encodeText("mavi gökyüzü")
            assertEquals(512, swapBackVec.size)
        } finally {
            engine.closeAllSessions()
        }
    }
    @Test
    fun visionThreadKiyaslamasi2vs4() = runBlocking {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val dummyBitmap = Bitmap.createBitmap(224, 224, Bitmap.Config.ARGB_8888)
        val runs = 10

        try {
            for (threads in listOf(2, 4)) {
                val engine = OnnxEmbeddingEngine(context, intraOpThreads = threads)
                try {
                    // 1 isinma turu (session acilis suresini olcum disi birak)
                    engine.encodeImage(dummyBitmap)

                    val totalMs = measureTimeMillis {
                        repeat(runs) {
                            engine.encodeImage(dummyBitmap)
                        }
                    }
                    Log.i(
                        "OnnxThreadBench",
                        "VISION threads=$threads | ${runs} kosu toplam=${totalMs}ms | ortalama=${totalMs / runs}ms/foto"
                    )
                } finally {
                    engine.closeAllSessions()
                }
            }
        } finally {
            dummyBitmap.recycle()
        }
    }

    companion object {
        private const val TAG = "OnnxSmokeTest"
    }
}

