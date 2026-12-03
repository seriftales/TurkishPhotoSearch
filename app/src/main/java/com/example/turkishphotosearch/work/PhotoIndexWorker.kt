package com.example.turkishphotosearch.work

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.os.Build
import android.os.SystemClock
import android.util.Log
import androidx.core.content.ContextCompat
import androidx.work.CoroutineWorker
import androidx.work.WorkerParameters
import androidx.work.workDataOf
import com.example.turkishphotosearch.data.local.AppDatabase
import com.example.turkishphotosearch.data.local.GalleryPhotoSnapshot
import com.example.turkishphotosearch.data.local.IndexSyncPlanner
import com.example.turkishphotosearch.data.local.PhotoIndexDao
import com.example.turkishphotosearch.data.local.PhotoIndexEntity
import com.example.turkishphotosearch.data.media.MediaStoreRepository
import com.example.turkishphotosearch.data.media.PhotoItem
import com.example.turkishphotosearch.ml.OnnxEmbeddingEngine
import com.example.turkishphotosearch.ml.VectorMath
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.withContext

class PhotoIndexWorker(
    appContext: Context,
    workerParams: WorkerParameters,
) : CoroutineWorker(appContext, workerParams) {

    override suspend fun doWork(): Result {
        if (!hasGalleryPermission(applicationContext)) {
            Log.w(TAG, "Galeri izni yok; mevcut indeksi korumak icin is durduruldu.")
            return Result.failure(workDataOf(KEY_ERROR to "MISSING_PERMISSION"))
        }

        val maxPhotos = inputData.getInt(KEY_MAX_PHOTOS, UNLIMITED)
        val targetBucketId = inputData.getLong(KEY_BUCKET_ID, PhotoItem.ALL_BUCKETS_ID)

        val dao = AppDatabase.getInstance(applicationContext).photoIndexDao()
        val mediaRepo = MediaStoreRepository(applicationContext)
        val planner = IndexSyncPlanner()
        val engine = OnnxEmbeddingEngine.getInstance(applicationContext)

        val pendingBatch = ArrayList<PhotoIndexEntity>(BATCH_SIZE)
        val startMs = SystemClock.elapsedRealtime()
        var processed = 0
        var failed = 0

        return try {
            val galleryPhotos = mediaRepo.getAllPhotos()
            val photosById = galleryPhotos.associateBy { it.id }

            val snapshots = galleryPhotos.map {
                GalleryPhotoSnapshot(mediaStoreId = it.id, dateModified = it.dateModified)
            }
            val existingMetadata = dao.getSyncMetadata()

            val plan = planner.createPlan(
                galleryPhotos = snapshots,
                indexedPhotos = existingMetadata,
                currentModelVersion = OnnxEmbeddingEngine.MODEL_VERSION
            )

            if (plan.toDeleteIds.isNotEmpty()) {
                dao.deleteByIdsChunked(plan.toDeleteIds)
                Log.i(TAG, "Silinen ${plan.toDeleteIds.size} kayit indeksten temizlendi.")
            }

            val bucketFilteredIds = if (targetBucketId == PhotoItem.ALL_BUCKETS_ID) {
                plan.toIndexIds
            } else {
                plan.toIndexIds.filter { id -> photosById[id]?.bucketId == targetBucketId }
            }

            val targetIds = if (maxPhotos > 0) {
                bucketFilteredIds.take(maxPhotos)
            } else {
                bucketFilteredIds
            }
            val totalToIndex = targetIds.size

            if (totalToIndex == 0) {
                Log.i(TAG, "Secili kapsam tamamen guncel (bucketId=$targetBucketId).")
                return Result.success(
                    workDataOf(
                        KEY_PROCESSED to 0,
                        KEY_TOTAL to 0,
                        KEY_FAILED to 0,
                        KEY_DELETED to plan.toDeleteIds.size
                    )
                )
            }

            setProgress(
                workDataOf(
                    KEY_PROCESSED to 0,
                    KEY_TOTAL to totalToIndex,
                    KEY_FAILED to 0
                )
            )

            for (photoId in targetIds) {
                val elapsedMs = SystemClock.elapsedRealtime() - startMs
                if (isStopped || elapsedMs >= SOFT_TIME_BUDGET_MS) {
                    flushBatch(dao, pendingBatch)
                    Log.i(
                        TAG,
                        "Sure/durum siniri nedeniyle ara verildi ($processed/$totalToIndex); sonraki calismada devam edilecek."
                    )
                    return Result.retry()
                }

                val photo = photosById[photoId] ?: continue
                try {
                    val vector = engine.encodeImage(photo.uri)
                    pendingBatch.add(
                        PhotoIndexEntity(
                            mediaStoreId = photo.id,
                            dateModified = photo.dateModified,
                            embedding = VectorMath.floatArrayToByteArray(vector),
                            modelVersion = OnnxEmbeddingEngine.MODEL_VERSION,
                            indexedAt = System.currentTimeMillis()
                        )
                    )
                    processed++
                } catch (ce: CancellationException) {
                    throw ce
                } catch (e: Exception) {
                    failed++
                    Log.w(TAG, "Fotograf atlandi (id=${photo.id}, ad=${photo.displayName}): ${e.message}")
                }

                if (pendingBatch.size >= BATCH_SIZE) {
                    flushBatch(dao, pendingBatch)
                    setProgress(
                        workDataOf(
                            KEY_PROCESSED to processed,
                            KEY_TOTAL to totalToIndex,
                            KEY_FAILED to failed
                        )
                    )
                }
            }

            flushBatch(dao, pendingBatch)
            setProgress(
                workDataOf(
                    KEY_PROCESSED to processed,
                    KEY_TOTAL to totalToIndex,
                    KEY_FAILED to failed
                )
            )

            val totalMs = SystemClock.elapsedRealtime() - startMs
            Log.i(
                TAG,
                "Indeksleme tamamlandi (bucketId=$targetBucketId): islenen=$processed/$totalToIndex | hatali=$failed | sure=${totalMs}ms"
            )

            Result.success(
                workDataOf(
                    KEY_PROCESSED to processed,
                    KEY_TOTAL to totalToIndex,
                    KEY_FAILED to failed,
                    KEY_DELETED to plan.toDeleteIds.size
                )
            )
        } catch (ce: CancellationException) {
            withContext(NonCancellable) {
                flushBatch(dao, pendingBatch)
            }
            throw ce
        } finally {
            withContext(NonCancellable) {
                engine.releaseVisionSession()
            }
        }
    }

    private suspend fun flushBatch(
        dao: PhotoIndexDao,
        batch: MutableList<PhotoIndexEntity>,
    ) {
        if (batch.isEmpty()) return
        dao.upsertAll(batch.toList())
        batch.clear()
    }

    private fun hasGalleryPermission(context: Context): Boolean {
        return when {
            Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE -> {
                isGranted(context, Manifest.permission.READ_MEDIA_IMAGES) ||
                        isGranted(context, Manifest.permission.READ_MEDIA_VISUAL_USER_SELECTED)
            }
            Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU -> {
                isGranted(context, Manifest.permission.READ_MEDIA_IMAGES)
            }
            else -> {
                isGranted(context, Manifest.permission.READ_EXTERNAL_STORAGE)
            }
        }
    }

    private fun isGranted(context: Context, permission: String): Boolean {
        return ContextCompat.checkSelfPermission(context, permission) == PackageManager.PERMISSION_GRANTED
    }

    companion object {
        private const val TAG = "PhotoIndexWorker"
        private const val BATCH_SIZE = 10
        private const val SOFT_TIME_BUDGET_MS = 8 * 60 * 1000L
        const val UNLIMITED = -1

        const val KEY_MAX_PHOTOS = "max_photos"
        const val KEY_BUCKET_ID = "bucket_id"
        const val KEY_PROCESSED = "processed"
        const val KEY_TOTAL = "total"
        const val KEY_FAILED = "failed"
        const val KEY_DELETED = "deleted"
        const val KEY_ERROR = "error"
    }
}