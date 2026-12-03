package com.example.turkishphotosearch.work

import android.content.Context
import androidx.work.ExistingWorkPolicy
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.WorkInfo
import androidx.work.WorkManager
import androidx.work.workDataOf
import kotlinx.coroutines.flow.Flow
import java.util.UUID

object IndexScheduler {

    const val UNIQUE_WORK_NAME = "turkish_photo_index_sync"

    fun enqueueSync(
        context: Context,
        maxPhotos: Int = PhotoIndexWorker.UNLIMITED,
    ): UUID {
        val request = OneTimeWorkRequestBuilder<PhotoIndexWorker>()
            .setInputData(workDataOf(PhotoIndexWorker.KEY_MAX_PHOTOS to maxPhotos))
            .build()

        WorkManager.getInstance(context.applicationContext)
            .enqueueUniqueWork(
                UNIQUE_WORK_NAME,
                ExistingWorkPolicy.KEEP,
                request
            )
        return request.id
    }

    fun observeSyncWork(context: Context): Flow<List<WorkInfo>> {
        return WorkManager.getInstance(context.applicationContext)
            .getWorkInfosForUniqueWorkFlow(UNIQUE_WORK_NAME)
    }

    fun cancelSync(context: Context) {
        WorkManager.getInstance(context.applicationContext)
            .cancelUniqueWork(UNIQUE_WORK_NAME)
    }
}