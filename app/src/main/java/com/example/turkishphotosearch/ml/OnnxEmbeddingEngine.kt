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
) : EmbeddingEngine {

    override val embeddingDimension: Int = EMBEDDING_DIM

    private val appContext = context.applicationContext
    private val modelStorage = AssetModelStorage(appContext)
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val sessionMutex = Mutex()

    @Volatile
    private var tokenizer: WordPieceTokenizer? = null
    private var textSession: OrtSession? = null
    private var visionSession: OrtSession? = null

    override suspend fun encodeText(turkishQuery: String): FloatArray = withContext(Dispatchers.Default) {
        sessionMutex.withLock {
            val tok = getOrLoadTokenizer()
            val encoded = tok.tokenize(turkishQuery)
            val session = getOrOpenTextSessionLocked()

            val shape = longArrayOf(1L, MAX_SEQ_LENGTH.toLong())
            OnnxTensor.createTensor(env, LongBuffer.wrap(encoded.inputIds), shape).use { idsTensor ->
                OnnxTensor.createTensor(env, LongBuffer.wrap(encoded.attentionMask), shape).use { maskTensor ->
                    val inputs = mapOf(
                        "input_ids" to idsTensor,
                        "attention_mask" to maskTensor,
                    )
                    session.run(inputs).use { result ->
                        l2NormalizeStrict(extractFirstVector(result[0].value))
                    }
                }
            }
        }
    }

    override suspend fun encodeImage(bitmap: Bitmap): FloatArray = withContext(Dispatchers.Default) {
        val pixels = BitmapImageLoader.bitmapTo224x224Argb(bitmap)
        encodeArgbPixels(pixels)
    }

    suspend fun encodeBitmap(bitmap: Bitmap): FloatArray = encodeImage(bitmap)

    suspend fun encodeImage(uri: Uri): FloatArray = withContext(Dispatchers.Default) {
        val pixels = BitmapImageLoader.load224x224ArgbPixels(appContext, uri)
        encodeArgbPixels(pixels)
    }

    private suspend fun encodeArgbPixels(pixels: IntArray): FloatArray = sessionMutex.withLock {
        val tensorData: FloatArray = ClipImagePreprocessor.argbPixelsToNchwTensor(pixels)
        val session = getOrOpenVisionSessionLocked()

        val shape = longArrayOf(1L, 3L, 224L, 224L)
        OnnxTensor.createTensor(env, FloatBuffer.wrap(tensorData), shape).use { pixelTensor ->
            session.run(mapOf("pixel_values" to pixelTensor)).use { result ->
                l2NormalizeStrict(extractFirstVector(result[0].value))
            }
        }
    }


    suspend fun releaseVisionSession() = withContext(Dispatchers.IO) {
        sessionMutex.withLock {
            closeVisionSessionLocked()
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
        val lines = appContext.assets.open( VOCAB_ASSET).bufferedReader(Charsets.UTF_8).use { it.readLines() }
        return WordPieceTokenizer.fromVocabLines(lines, maxLength = MAX_SEQ_LENGTH).also {
            tokenizer = it
        }
    }

    private fun getOrOpenTextSessionLocked(): OrtSession {
        textSession?.let { return it }
        closeVisionSessionLocked()
        val modelFile = modelStorage.ensureModelFile(TEXT_MODEL_ASSET)
        return createSession(modelFile.absolutePath).also { textSession = it }
    }

    private fun getOrOpenVisionSessionLocked(): OrtSession {
        visionSession?.let { return it }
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
    private fun extractFirstVector(value: Any?): FloatArray {
        val batch = value as? Array<*>
            ?: error("ONNX ciktisi beklenen 2B dizi degil: ${value?.javaClass?.simpleName}")
        return batch.firstOrNull() as? FloatArray
            ?: error("ONNX cikti satiri FloatArray degil")
    }

    private fun l2NormalizeStrict(vector: FloatArray): FloatArray {
        require(vector.size == EMBEDDING_DIM) { "Beklenmeyen vektor boyutu: ${vector.size}" }
        var sumSq = 0.0
        for (v in vector) {
            require(!v.isNaN() && !v.isInfinite()) { "Model gecersiz (NaN/Inf) cikti uretti!" }
            sumSq += v * v
        }
        val norm = sqrt(sumSq).toFloat()
        require(norm > 0f) { "Sifir normlu vektor uretildi!" }
        return VectorMath.l2Normalize(vector)
    }

    companion object {
        const val EMBEDDING_DIM = 512
        const val MAX_SEQ_LENGTH = 128
        const val MODEL_VERSION = "clip-vit-b32-multilingual-v1-int8"
        const val VOCAB_ASSET = "vocab.txt"
        const val TEXT_MODEL_ASSET = "text_int8.onnx"
        const val VISION_MODEL_ASSET = "vision_int8.onnx"

        @Volatile
        private var INSTANCE: OnnxEmbeddingEngine? = null

        fun getInstance(context: Context): OnnxEmbeddingEngine {
            return INSTANCE ?: synchronized(this) {
                INSTANCE ?: OnnxEmbeddingEngine(context.applicationContext).also { INSTANCE = it }
            }
        }
    }
}