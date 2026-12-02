package com.example.turkishphotosearch

import com.example.turkishphotosearch.data.local.GalleryPhotoSnapshot
import com.example.turkishphotosearch.data.local.IndexSyncPlanner
import com.example.turkishphotosearch.data.local.IndexedPhotoMetadata
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class IndexSyncPlannerTest {

    private val planner = IndexSyncPlanner()
    private val modelV1 = "mclip-v1"

    @Test
    fun veritabaniBossaTumFotograflarIndekslenmeli() {
        val gallery = listOf(
            GalleryPhotoSnapshot(mediaStoreId = 1L, dateModified = 100L),
            GalleryPhotoSnapshot(mediaStoreId = 2L, dateModified = 200L)
        )

        val plan = planner.createPlan(
            galleryPhotos = gallery,
            indexedPhotos = emptyList(),
            currentModelVersion = modelV1
        )

        assertEquals(listOf(1L, 2L), plan.toIndexIds)
        assertTrue(plan.toDeleteIds.isEmpty())
    }

    @Test
    fun yeniDuzenlenenVeSilinenFotograflarDogruAyrilmali() {
        val gallery = listOf(
            GalleryPhotoSnapshot(mediaStoreId = 1L, dateModified = 100L), // Değişmedi -> dokunma
            GalleryPhotoSnapshot(mediaStoreId = 2L, dateModified = 999L), // Düzenlendi -> yeniden indeksle
            GalleryPhotoSnapshot(mediaStoreId = 3L, dateModified = 300L)  // Yeni -> indeksle
        )

        val indexed = listOf(
            IndexedPhotoMetadata(mediaStoreId = 1L, dateModified = 100L, modelVersion = modelV1),
            IndexedPhotoMetadata(mediaStoreId = 2L, dateModified = 200L, modelVersion = modelV1),
            IndexedPhotoMetadata(mediaStoreId = 4L, dateModified = 400L, modelVersion = modelV1) // Silinmiş
        )

        val plan = planner.createPlan(
            galleryPhotos = gallery,
            indexedPhotos = indexed,
            currentModelVersion = modelV1
        )

        assertEquals(listOf(2L, 3L), plan.toIndexIds)
        assertEquals(listOf(4L), plan.toDeleteIds)
    }

    @Test
    fun modelSurumuDegistigindeTumFotograflarYenidenIndekslenmeli() {
        val gallery = listOf(
            GalleryPhotoSnapshot(mediaStoreId = 1L, dateModified = 100L),
            GalleryPhotoSnapshot(mediaStoreId = 2L, dateModified = 200L)
        )

        val indexed = listOf(
            IndexedPhotoMetadata(mediaStoreId = 1L, dateModified = 100L, modelVersion = "mclip-v1"),
            IndexedPhotoMetadata(mediaStoreId = 2L, dateModified = 200L, modelVersion = "mclip-v1")
        )

        val plan = planner.createPlan(
            galleryPhotos = gallery,
            indexedPhotos = indexed,
            currentModelVersion = "siglip-v2"
        )

        assertEquals(listOf(1L, 2L), plan.toIndexIds)
        assertTrue(plan.toDeleteIds.isEmpty())
    }
}