package com.example.turkishphotosearch.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Build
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
    private var tokenizer: SiglipTokenizer? = null
    private var textSession: OrtSession? = null
    private var visionSession: OrtSession? = null

    override suspend fun encodeText(turkishQuery: String): FloatArray = withContext(Dispatchers.Default) {
        sessionMutex.withLock {
            val tok = getOrLoadTokenizer()
            val inputIds = tok.encode(turkishQuery)
            val session = getOrOpenTextSessionLocked()

            val shape = longArrayOf(1L, MAX_SEQ_LENGTH.toLong())
            OnnxTensor.createTensor(env, LongBuffer.wrap(inputIds), shape).use { idsTensor ->
                session.run(mapOf("input_ids" to idsTensor)).use { result ->
                    l2NormalizeStrict(extractFirstVector(result[0].value))
                }
            }
        }
    }

    override suspend fun encodeImage(bitmap: Bitmap): FloatArray = withContext(Dispatchers.Default) {
        val tensorData = bitmapToSiglipNchwTensor(bitmap)
        encodeVisionTensor(tensorData)
    }

    suspend fun encodeBitmap(bitmap: Bitmap): FloatArray = encodeImage(bitmap)

    suspend fun encodeImage(uri: Uri): FloatArray = withContext(Dispatchers.Default) {
        val bitmap = decodeUriToBitmap(uri)
        try {
            val tensorData = bitmapToSiglipNchwTensor(bitmap)
            encodeVisionTensor(tensorData)
        } finally {
            bitmap.recycle()
        }
    }

    private suspend fun encodeVisionTensor(tensorData: FloatArray): FloatArray = sessionMutex.withLock {
        val session = getOrOpenVisionSessionLocked()
        val shape = longArrayOf(1L, 3L, IMAGE_SIZE.toLong(), IMAGE_SIZE.toLong())
        OnnxTensor.createTensor(env, FloatBuffer.wrap(tensorData), shape).use { pixelTensor ->
            session.run(mapOf("pixel_values" to pixelTensor)).use { result ->
                l2NormalizeStrict(extractFirstVector(result[0].value))
            }
        }
    }

    private fun decodeUriToBitmap(uri: Uri): Bitmap {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            val source = ImageDecoder.createSource(appContext.contentResolver, uri)
            ImageDecoder.decodeBitmap(source) { decoder, _, _ ->
                decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                decoder.setTargetSize(IMAGE_SIZE, IMAGE_SIZE)
            }
        } else {
            appContext.contentResolver.openInputStream(uri)?.use { stream ->
                BitmapFactory.decodeStream(stream)
            } ?: error("Gorsel acilamadi: $uri")
        }
    }

    private fun bitmapToSiglipNchwTensor(source: Bitmap): FloatArray {
        val scaled = if (source.width == IMAGE_SIZE && source.height == IMAGE_SIZE) {
            source
        } else {
            Bitmap.createScaledBitmap(source, IMAGE_SIZE, IMAGE_SIZE, true)
        }

        val argbBitmap = if (scaled.config == Bitmap.Config.ARGB_8888) {
            scaled
        } else {
            scaled.copy(Bitmap.Config.ARGB_8888, false)
        }

        val pixelCount = IMAGE_SIZE * IMAGE_SIZE
        val pixels = IntArray(pixelCount)
        argbBitmap.getPixels(pixels, 0, IMAGE_SIZE, 0, 0, IMAGE_SIZE, IMAGE_SIZE)

        if (argbBitmap !== scaled) argbBitmap.recycle()
        if (scaled !== source) scaled.recycle()

        // SigLIP normalizasyonu: RGB kanallari [0, 255] -> [-1.0, 1.0] (NCHW duzeni)
        val nchw = FloatArray(3 * pixelCount)
        val gOffset = pixelCount
        val bOffset = 2 * pixelCount

        for (i in 0 until pixelCount) {
            val px = pixels[i]
            val r = (px shr 16) and 0xFF
            val g = (px shr 8) and 0xFF
            val b = px and 0xFF

            nchw[i] = (r / 127.5f) - 1.0f
            nchw[gOffset + i] = (g / 127.5f) - 1.0f
            nchw[bOffset + i] = (b / 127.5f) - 1.0f
        }
        return nchw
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

    private fun getOrLoadTokenizer(): SiglipTokenizer {
        tokenizer?.let { return it }
        return SiglipTokenizer.fromAssets(
            context = appContext,
            vocabAsset = VOCAB_ASSET,
            configAsset = CONFIG_ASSET
        ).also { tokenizer = it }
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
        const val EMBEDDING_DIM = 768
        const val MAX_SEQ_LENGTH = 64
        const val IMAGE_SIZE = 256
        const val MODEL_VERSION = "siglip-base-patch16-256-multilingual-int8"
        const val VOCAB_ASSET = "siglip_vocab.tsv"
        const val CONFIG_ASSET = "siglip_config.json"
        const val TEXT_MODEL_ASSET = "siglip_text_int8.onnx"
        const val VISION_MODEL_ASSET = "siglip_vision_int8.onnx"

        @Volatile
        private var INSTANCE: OnnxEmbeddingEngine? = null

        fun getInstance(context: Context): OnnxEmbeddingEngine {
            return INSTANCE ?: synchronized(this) {
                INSTANCE ?: OnnxEmbeddingEngine(context.applicationContext).also { INSTANCE = it }
            }
        }
    }
}