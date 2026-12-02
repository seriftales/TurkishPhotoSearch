package com.example.turkishphotosearch.ml

class IndexedVector(
    val mediaStoreId: Long,
    val embedding: FloatArray
)

data class SearchMatch(
    val mediaStoreId: Long,
    val score: Float
)


class SemanticSearchEngine {

    fun search(
        queryEmbedding: FloatArray,
        indexedPhotos: List<IndexedVector>,
        minScore: Float = 0.20f,
        topK: Int = 50
    ): List<SearchMatch> {
        return indexedPhotos
            .map { photo ->
                val similarity = VectorMath.cosineSimilarity(
                    queryEmbedding,
                    photo.embedding
                )
                SearchMatch(
                    mediaStoreId = photo.mediaStoreId,
                    score = similarity
                )
            }
            .filter { it.score >= minScore }
            .sortedByDescending { it.score }
            .take(topK)
    }
}