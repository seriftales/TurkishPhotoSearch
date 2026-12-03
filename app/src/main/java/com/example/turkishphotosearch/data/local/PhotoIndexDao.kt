package com.example.turkishphotosearch.data.local

import androidx.room.Dao
import androidx.room.Query
import androidx.room.Transaction
import androidx.room.Upsert
import kotlinx.coroutines.flow.Flow

data class IndexedPhotoMetadata(
    val mediaStoreId: Long,
    val dateModified: Long,
    val modelVersion: String
)

@Dao
interface PhotoIndexDao {

    @Upsert
    suspend fun upsert(entity: PhotoIndexEntity)

    @Upsert
    suspend fun upsertAll(entities: List<PhotoIndexEntity>)

    @Query("SELECT * FROM photo_index")
    suspend fun getAllIndexed(): List<PhotoIndexEntity>

    @Query("SELECT mediaStoreId, dateModified, modelVersion FROM photo_index")
    suspend fun getSyncMetadata(): List<IndexedPhotoMetadata>

    @Query("SELECT COUNT(*) FROM photo_index")
    suspend fun getIndexedCount(): Int

    @Query("SELECT COUNT(*) FROM photo_index")
    fun observeIndexedCount(): Flow<Int>

    @Query("SELECT mediaStoreId FROM photo_index")
    fun observeIndexedIds(): Flow<List<Long>>

    @Query("DELETE FROM photo_index WHERE mediaStoreId IN (:ids)")
    suspend fun deleteByIds(ids: List<Long>)

    @Transaction
    suspend fun deleteByIdsChunked(ids: List<Long>, chunkSize: Int = 500) {
        if (ids.isEmpty()) return
        ids.chunked(chunkSize).forEach { chunk ->
            deleteByIds(chunk)
        }
    }
}