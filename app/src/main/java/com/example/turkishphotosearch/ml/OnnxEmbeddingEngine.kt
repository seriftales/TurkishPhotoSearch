package com.example.turkishphotosearch.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.nio.FloatBuffer
import java.nio.LongBuffer
import kotlin.math.sqrt


class OnnxEmbeddingEngine(
    context: Context,
    private val intraOpThreads: Int = 2,
) {
    private val appContext = context.applicationContext
    private val modelStorage = AssetModelStorage(appContext)
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val sessionMutex = Mutex()

    @Volatile
    private var tokenizer: WordPieceTokenizer? = null
    private var textSession: OrtSession? = null
    private var visionSession: OrtSession? = null

    suspend fun encodeText(query: String): FloatArray = withContext(Dispatchers.Default) {
        sessionMutex.withLock {
            val tok = getOrLoadTokenizer()
            val encoded = tok.tokenize(query)
            val session = getOrOpenTextSessionLocked()

            val shape = longArrayOf(1L, MAX_SEQ_LENGTH.toLong())
            OnnxTensor.createTensor(env, LongBuffer.wrap(encoded.inputIds), shape).use { idsTensor ->
                OnnxTensor.createTensor(env, LongBuffer.wrap(encoded.attentionMask), shape).use { maskTensor ->
                    val inputs = mapOf(
                        "input_ids" to idsTensor,
                        "attention_mask" to maskTensor,
                    )
                    session.run(inputs).use { result ->
                        val raw = result[0].value as Array<FloatArray>
                        l2Normalize(raw[0])
                    }
                }
            }
        }
    }

    suspend fun encodeImage(uri: Uri): FloatArray = withContext(Dispatchers.Default) {
        val pixels = BitmapImageLoader.load224x224ArgbPixels(appContext, uri)
        encodeArgbPixels(pixels)
    }

    suspend fun encodeBitmap(bitmap: Bitmap): FloatArray = withContext(Dispatchers.Default) {
        val pixels = BitmapImageLoader.bitmapTo224x224Argb(bitmap)
        encodeArgbPixels(pixels)
    }

    private suspend fun encodeArgbPixels(pixels: IntArray): FloatArray = sessionMutex.withLock {
        // NOT: Faz 4A'daki ClipImagePreprocessor metod adin farkliysa burayi kendi metod adinla eslestir
        val tensorData: FloatArray = ClipImagePreprocessor.argbPixelsToNchwTensor(pixels)
        val session = getOrOpenVisionSessionLocked()

        val shape = longArrayOf(1L, 3L, 224L, 224L)
        OnnxTensor.createTensor(env, FloatBuffer.wrap(tensorData), shape).use { pixelTensor ->
            session.run(mapOf("pixel_values" to pixelTensor)).use { result ->
                val raw = result[0].value as Array<FloatArray>
                l2Normalize(raw[0])
            }
        }
    }

    suspend fun closeAllSessions() = withContext(Dispatchers.IO) {
        sessionMutex.withLock {
            closeTextSessionLocked()
            closeVisionSessionLocked()
        }
    }

    private fun getOrLoadTokenizer(): WordPieceTokenizer {
        tokenizer?.let { return it }
        val lines = appContext.assets.open(VOCAB_ASSET).bufferedReader(Charsets.UTF_8).use { it.readLines() }
        return WordPieceTokenizer.fromVocabLines(lines, maxLength = MAX_SEQ_LENGTH).also {
            tokenizer = it
        }
    }

    private fun getOrOpenTextSessionLocked(): OrtSession {
        textSession?.let { return it }
        // RAM disiplini: Text acilmadan once Vision kapatilir
        closeVisionSessionLocked()
        val modelFile = modelStorage.ensureModelFile(TEXT_MODEL_ASSET)
        return createSession(modelFile.absolutePath).also { textSession = it }
    }

    private fun getOrOpenVisionSessionLocked(): OrtSession {
        visionSession?.let { return it }
        // RAM disiplini: Vision acilmadan once Text kapatilir
        closeTextSessionLocked()
        val modelFile = modelStorage.ensureModelFile(VISION_MODEL_ASSET)
        return createSession(modelFile.absolutePath).also { visionSession = it }
    }

    private fun createSession(modelPath: String): OrtSession {
        val options = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(intraOpThreads)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.BASIC_OPT)
        }
        return options.use { env.createSession(modelPath, it) }
    }

    private fun closeTextSessionLocked() {
        textSession?.close()
        textSession = null
    }

    private fun closeVisionSessionLocked() {
        visionSession?.close()
        visionSession = null
    }

    private fun l2Normalize(vector: FloatArray): FloatArray {
        require(vector.size == EMBEDDING_DIM) { "Beklenmeyen vektor boyutu: ${vector.size}" }
        var sumSq = 0.0
        for (v in vector) {
            require(!v.isNaN() && !v.isInfinite()) { "Model gecersiz (NaN/Inf) cikti uretti!" }
            sumSq += v * v
        }
        val norm = sqrt(sumSq).toFloat()
        require(norm > 0f) { "Sifir normlu vektor uretildi!" }
        return FloatArray(vector.size) { i -> vector[i] / norm }
    }

    companion object {
        const val EMBEDDING_DIM = 512
        const val MAX_SEQ_LENGTH = 128
        const val VOCAB_ASSET = "vocab.txt"
        const val TEXT_MODEL_ASSET = "text_int8.onnx"
        const val VISION_MODEL_ASSET = "vision_int8.onnx"
    }
}