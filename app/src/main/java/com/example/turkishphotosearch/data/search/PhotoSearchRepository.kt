package com.example.turkishphotosearch.data.search

import android.content.Context
import android.content.pm.ApplicationInfo
import android.os.SystemClock
import android.util.Log
import com.example.turkishphotosearch.data.local.AppDatabase
import com.example.turkishphotosearch.ml.AdaptiveFilterConfig
import com.example.turkishphotosearch.ml.IndexedVector
import com.example.turkishphotosearch.ml.OnnxEmbeddingEngine
import com.example.turkishphotosearch.ml.SearchMatch
import com.example.turkishphotosearch.ml.SemanticSearchEngine
import com.example.turkishphotosearch.ml.VectorMath
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.util.Locale

data class SearchExecutionResult(
    val matches: List<SearchMatch>,
    val searchedPhotoCount: Int,
    val elapsedMs: Long
)

class PhotoSearchRepository(context: Context) {

    private val appContext = context.applicationContext
    private val dao = AppDatabase.getInstance(appContext).photoIndexDao()
    private val embeddingEngine = OnnxEmbeddingEngine.getInstance(appContext)
    private val searchEngine = SemanticSearchEngine()

    private val cacheMutex = Mutex()
    private var cachedVectors: List<IndexedVector>? = null
    private var cachedCount: Int = -1

    suspend fun search(
        query: String,
        allowedMediaStoreIds: Set<Long>? = null,
        filterConfig: AdaptiveFilterConfig = DEFAULT_FILTER_CONFIG
    ): SearchExecutionResult {
        val startMs = SystemClock.elapsedRealtime()
        val allVectors = loadVectorsCached()
        val targetVectors = if (allowedMediaStoreIds != null) {
            allVectors.filter { it.mediaStoreId in allowedMediaStoreIds }
        } else {
            allVectors
        }

        if (targetVectors.isEmpty()) {
            return SearchExecutionResult(
                matches = emptyList(),
                searchedPhotoCount = 0,
                elapsedMs = SystemClock.elapsedRealtime() - startMs
            )
        }

        val queryEmbedding = embeddingEngine.encodeText(query)
        val detailed = withContext(Dispatchers.Default) {
            searchEngine.searchAdaptive(
                queryEmbedding = queryEmbedding,
                indexedPhotos = targetVectors,
                config = filterConfig
            )
        }

        val isDebuggable = (appContext.applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE) != 0
        if (isDebuggable) {
            val d = detailed.diagnostics
            val top5Text = d.top5Scores.joinToString(",") {
                String.format(Locale.US, "%.4f", it)
            }
            Log.i(
                TAG,
                String.format(
                    Locale.US,
                    "q='%s' | n=%d | thr=%.4f | passed=%d | med=%.4f madS=%.4f max=%.4f | rz1=%.2f | top5=[%s]",
                    query,
                    d.totalEvaluated,
                    d.effectiveThreshold,
                    detailed.matches.size,
                    d.median,
                    d.madSigma,
                    d.max,
                    d.top1RobustZ,
                    top5Text
                )
            )
        }

        return SearchExecutionResult(
            matches = detailed.matches,
            searchedPhotoCount = targetVectors.size,
            elapsedMs = SystemClock.elapsedRealtime() - startMs
        )
    }

    suspend fun invalidateCache() {
        cacheMutex.withLock {
            cachedVectors = null
            cachedCount = -1
        }
    }

    private suspend fun loadVectorsCached(): List<IndexedVector> = cacheMutex.withLock {
        val currentCount = withContext(Dispatchers.IO) { dao.getIndexedCount() }
        val existing = cachedVectors
        if (existing != null && cachedCount == currentCount) {
            return existing
        }

        val reloaded = withContext(Dispatchers.IO) {
            dao.getAllIndexed().map { entity ->
                IndexedVector(
                    mediaStoreId = entity.mediaStoreId,
                    embedding = VectorMath.byteArrayToFloatArray(entity.embedding)
                )
            }
        }
        cachedVectors = reloaded
        cachedCount = currentCount
        reloaded
    }

    companion object {
        private const val TAG = "SearchCalibration"
        val DEFAULT_FILTER_CONFIG = AdaptiveFilterConfig()
    }
}