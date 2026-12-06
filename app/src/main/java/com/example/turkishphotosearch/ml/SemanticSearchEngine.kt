package com.example.turkishphotosearch.ml

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.sqrt

class IndexedVector(
    val mediaStoreId: Long,
    val embedding: FloatArray
)

data class SearchMatch(
    val mediaStoreId: Long,
    val score: Float
)

data class AdaptiveFilterConfig(
    val hardMinScore: Float = 0.0015f,
    val madMultiplier: Float = 2.0f,
    val minRatioOfTop: Float = 0.25f,
    val minSampleSizeForStats: Int = 20,
    val topK: Int = 30
)

data class SearchDiagnostics(
    val totalEvaluated: Int,
    val effectiveThreshold: Float,
    val min: Float,
    val median: Float,
    val mean: Float,
    val std: Float,
    val madSigma: Float,
    val max: Float,
    val top1ZScore: Float,
    val top1RobustZ: Float,
    val top5Scores: List<Float>
)

data class SearchDetailedResult(
    val matches: List<SearchMatch>,
    val diagnostics: SearchDiagnostics
)

class SemanticSearchEngine {

    fun search(
        queryEmbedding: FloatArray,
        indexedPhotos: List<IndexedVector>,
        minScore: Float = 0.05f,
        topK: Int = 50
    ): List<SearchMatch> {
        return searchDetailed(
            queryEmbedding = queryEmbedding,
            indexedPhotos = indexedPhotos,
            minScore = minScore,
            topK = topK
        ).matches
    }

    fun searchDetailed(
        queryEmbedding: FloatArray,
        indexedPhotos: List<IndexedVector>,
        minScore: Float = 0.05f,
        topK: Int = 50
    ): SearchDetailedResult {
        if (indexedPhotos.isEmpty()) {
            return SearchDetailedResult(
                matches = emptyList(),
                diagnostics = emptyDiagnostics(minScore)
            )
        }

        val allMatches = rankAll(queryEmbedding, indexedPhotos)
        val diagnostics = computeDiagnostics(allMatches, effectiveThreshold = minScore)
        val filtered = allMatches
            .filter { it.score >= minScore }
            .take(topK)

        return SearchDetailedResult(
            matches = filtered,
            diagnostics = diagnostics
        )
    }

    fun searchAdaptive(
        queryEmbedding: FloatArray,
        indexedPhotos: List<IndexedVector>,
        config: AdaptiveFilterConfig = AdaptiveFilterConfig()
    ): SearchDetailedResult {
        if (indexedPhotos.isEmpty()) {
            return SearchDetailedResult(
                matches = emptyList(),
                diagnostics = emptyDiagnostics(config.hardMinScore)
            )
        }

        val allMatches = rankAll(queryEmbedding, indexedPhotos)
        val prelim = computeDiagnostics(allMatches, effectiveThreshold = config.hardMinScore)

        val ratioThreshold = prelim.max * config.minRatioOfTop
        val statThreshold = if (prelim.totalEvaluated >= config.minSampleSizeForStats) {
            prelim.median + config.madMultiplier * prelim.madSigma
        } else {
            Float.NEGATIVE_INFINITY
        }

        val effectiveThreshold = maxOf(
            config.hardMinScore,
            ratioThreshold,
            statThreshold
        )

        val filtered = allMatches
            .filter { it.score >= effectiveThreshold }
            .take(config.topK)

        return SearchDetailedResult(
            matches = filtered,
            diagnostics = prelim.copy(effectiveThreshold = effectiveThreshold)
        )
    }
    private fun rankAll(
        queryEmbedding: FloatArray,
        indexedPhotos: List<IndexedVector>
    ): List<SearchMatch> {
        return indexedPhotos.map { photo ->
            val cosine = VectorMath.cosineSimilarity(
                queryEmbedding,
                photo.embedding
            )
            val sigmoidScore = toSiglipProbability(cosine)
            SearchMatch(
                mediaStoreId = photo.mediaStoreId,
                score = sigmoidScore
            )
        }.sortedByDescending { it.score }
    }

    private fun toSiglipProbability(cosineSimilarity: Float): Float {
        val logit = cosineSimilarity * SIGLIP_LOGIT_SCALE_EXP + SIGLIP_LOGIT_BIAS
        return (1.0 / (1.0 + exp(-logit.toDouble()))).toFloat()
    }

    private fun computeDiagnostics(
        sortedDesc: List<SearchMatch>,
        effectiveThreshold: Float
    ): SearchDiagnostics {
        val n = sortedDesc.size
        val scoresAsc = FloatArray(n) { i -> sortedDesc[n - 1 - i].score }

        val min = scoresAsc.first()
        val max = scoresAsc.last()
        val median = medianOfSorted(scoresAsc)

        var sum = 0.0
        for (s in scoresAsc) sum += s
        val mean = (sum / n).toFloat()

        var varianceSum = 0.0
        for (s in scoresAsc) {
            val diff = s - mean
            varianceSum += diff * diff
        }
        val std = sqrt(varianceSum / n).toFloat()

        val absDevs = FloatArray(n) { i -> abs(scoresAsc[i] - median) }
        absDevs.sort()
        val mad = medianOfSorted(absDevs)
        val madSigma = mad * 1.4826f

        val top1Z = if (std > EPSILON) (max - mean) / std else 0f
        val top1RobustZ = if (madSigma > EPSILON) (max - median) / madSigma else 0f

        return SearchDiagnostics(
            totalEvaluated = n,
            effectiveThreshold = effectiveThreshold,
            min = min,
            median = median,
            mean = mean,
            std = std,
            madSigma = madSigma,
            max = max,
            top1ZScore = top1Z,
            top1RobustZ = top1RobustZ,
            top5Scores = sortedDesc.take(5).map { it.score }
        )
    }

    private fun emptyDiagnostics(threshold: Float) = SearchDiagnostics(
        totalEvaluated = 0,
        effectiveThreshold = threshold,
        min = 0f,
        median = 0f,
        mean = 0f,
        std = 0f,
        madSigma = 0f,
        max = 0f,
        top1ZScore = 0f,
        top1RobustZ = 0f,
        top5Scores = emptyList()
    )

    private fun medianOfSorted(sorted: FloatArray): Float {
        val mid = sorted.size / 2
        return if (sorted.size % 2 == 1) {
            sorted[mid]
        } else {
            (sorted[mid - 1] + sorted[mid]) / 2f
        }
    }

    companion object {
        private const val EPSILON = 1e-6f
        private const val SIGLIP_LOGIT_SCALE_EXP = 110.9960f
        private const val SIGLIP_LOGIT_BIAS = -12.8853f
    }
}