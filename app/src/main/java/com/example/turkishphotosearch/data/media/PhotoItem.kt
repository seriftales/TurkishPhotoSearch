package com.example.turkishphotosearch.data.media

import android.net.Uri

data class PhotoItem(
    val id: Long,
    val uri: Uri,
    val displayName: String,
    val dateAdded: Long,
    val dateModified: Long = 0L
)