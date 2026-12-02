package com.example.turkishphotosearch.data.local

data class GalleryPhotoSnapshot(
    val mediaStoreId: Long,
    val dateModified: Long
)

data class IndexSyncPlan(
    val toIndexIds: List<Long>,
    val toDeleteIds: List<Long>
)

class IndexSyncPlanner {

    fun createPlan(
        galleryPhotos: List<GalleryPhotoSnapshot>,
        indexedPhotos: List<IndexedPhotoMetadata>,
        currentModelVersion: String
    ): IndexSyncPlan {
        val indexedById = indexedPhotos.associateBy { it.mediaStoreId }
        val galleryIds = galleryPhotos.map { it.mediaStoreId }.toHashSet()

        val toIndexIds = mutableListOf<Long>()

        for (photo in galleryPhotos) {
            val existing = indexedById[photo.mediaStoreId]
            val needsIndexing = existing == null ||
                    existing.dateModified != photo.dateModified ||
                    existing.modelVersion != currentModelVersion

            if (needsIndexing) {
                toIndexIds.add(photo.mediaStoreId)
            }
        }

        val toDeleteIds = indexedPhotos
            .filter { it.mediaStoreId !in galleryIds }
            .map { it.mediaStoreId }

        return IndexSyncPlan(
            toIndexIds = toIndexIds,
            toDeleteIds = toDeleteIds
        )
    }
}