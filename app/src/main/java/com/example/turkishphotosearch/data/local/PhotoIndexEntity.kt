package com.example.turkishphotosearch.data.local

import androidx.room.ColumnInfo
import androidx.room.Entity
import androidx.room.PrimaryKey

@Entity(tableName = "photo_index")
data class PhotoIndexEntity(
    @PrimaryKey
    val mediaStoreId: Long,
    val dateModified: Long,
    @ColumnInfo(typeAffinity = ColumnInfo.BLOB)
    val embedding: ByteArray,
    val modelVersion: String,
    val indexedAt: Long
) {

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (javaClass != other?.javaClass) return false

        other as PhotoIndexEntity

        if (mediaStoreId != other.mediaStoreId) return false
        if (dateModified != other.dateModified) return false
        if (!embedding.contentEquals(other.embedding)) return false
        if (modelVersion != other.modelVersion) return false
        if (indexedAt != other.indexedAt) return false

        return true
    }

    override fun hashCode(): Int {
        var result = mediaStoreId.hashCode()
        result = 31 * result + dateModified.hashCode()
        result = 31 * result + embedding.contentHashCode()
        result = 31 * result + modelVersion.hashCode()
        result = 31 * result + indexedAt.hashCode()
        return result
    }
}