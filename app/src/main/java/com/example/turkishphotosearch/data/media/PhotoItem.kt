package com.example.turkishphotosearch.data.media

import android.net.Uri

data class PhotoItem(
    val id: Long,
    val uri: Uri,
    val displayName: String,
    val dateAdded: Long,
    val dateModified: Long,
    val bucketId: Long = ALL_BUCKETS_ID,
    val bucketName: String = "Diğer"
) {
    companion object {
        const val ALL_BUCKETS_ID = -1L
    }
}

data class PhotoFolder(
    val bucketId: Long,
    val name: String,
    val photoCount: Int
)