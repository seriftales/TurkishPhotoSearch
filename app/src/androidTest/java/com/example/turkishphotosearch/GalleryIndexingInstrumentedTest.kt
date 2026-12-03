package com.example.turkishphotosearch

import android.Manifest
import android.content.pm.PackageManager
import android.os.Build
import android.util.Log
import androidx.core.content.ContextCompat
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.WorkInfo
import androidx.work.WorkManager
import androidx.work.workDataOf
import com.example.turkishphotosearch.data.local.AppDatabase
import com.example.turkishphotosearch.data.media.MediaStoreRepository
import com.example.turkishphotosearch.ml.OnnxEmbeddingEngine
import com.example.turkishphotosearch.ml.VectorMath
import com.example.turkishphotosearch.work.PhotoIndexWorker
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import kotlin.system.measureTimeMillis

@RunWith(AndroidJUnit4::class)
class GalleryIndexingInstrumentedTest {

    @Test
    fun gercekGaleriIlk20FotografiIndeksleVeTurkceAramaYap() = runBlocking {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val context = instrumentation.targetContext

        // 1) Test kendi galeri iznini kurulum sonrasi programatik olarak alir
        val requiredPermission = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            Manifest.permission.READ_MEDIA_IMAGES
        } else {
            Manifest.permission.READ_EXTERNAL_STORAGE
        }

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            instrumentation.uiAutomation.grantRuntimePermission(
                context.packageName,
                requiredPermission
            )
        }

        val isGranted = ContextCompat.checkSelfPermission(
            context,
            requiredPermission
        ) == PackageManager.PERMISSION_GRANTED

        assertTrue(
            "Izin alinamadi ($requiredPermission). AndroidManifest.xml icinde tanimli oldugundan emin ol!",
            isGranted
        )

        val mediaRepo = MediaStoreRepository(context)
        val dao = AppDatabase.getInstance(context).photoIndexDao()
        val engine = OnnxEmbeddingEngine.getInstance(context)

        val galleryPhotos = mediaRepo.getAllPhotos()
        assertTrue(
            "Izin acik ($requiredPermission) ancak MediaStore 0 fotograf dondurdu!",
            galleryPhotos.isNotEmpty()
        )
        val photosById = galleryPhotos.associateBy { it.id }

        // 2) Gercek WorkManager uzerinden en yeni en fazla 20 fotografi indeksle
        val request = OneTimeWorkRequestBuilder<PhotoIndexWorker>()
            .setInputData(workDataOf(PhotoIndexWorker.KEY_MAX_PHOTOS to 20))
            .build()

        val workManager = WorkManager.getInstance(context)
        lateinit var finalInfo: WorkInfo
        val indexElapsedMs = measureTimeMillis {
            workManager.enqueue(request)
            finalInfo = withTimeout(120_000L) {
                workManager.getWorkInfoByIdFlow(request.id)
                    .first { it != null && it.state.isFinished }!!
            }
        }

        assertEquals(
            "Worker basarisiz oldu: error=${finalInfo.outputData.getString(PhotoIndexWorker.KEY_ERROR)}",
            WorkInfo.State.SUCCEEDED,
            finalInfo.state
        )

        val indexedEntities = dao.getAllIndexed()
        assertTrue("Room veritabaninda indekslenmis kayit olmali", indexedEntities.isNotEmpty())
        Log.i(
            TAG,
            "WORK TAMAM | sure=${indexElapsedMs}ms | buKosudaIslenen=${finalInfo.outputData.getInt(PhotoIndexWorker.KEY_PROCESSED, -1)} | " +
                    "toplamRoomKaydi=${indexedEntities.size} | galeriToplami=${galleryPhotos.size}"
        )

        // 3) Gercek metin <-> fotograf eslesmesini ve skor araligini olc
        val sampleQueries = listOf(
            "insan yüzü ve portre",
            "ekran görüntüsü yazı metin",
            "doğa manzara gökyüzü"
        )

        try {
            for (query in sampleQueries) {
                lateinit var queryVector: FloatArray
                val queryMs = measureTimeMillis {
                    queryVector = engine.encodeText(query)
                }

                val ranked = indexedEntities.map { entity ->
                    val photoVector = VectorMath.byteArrayToFloatArray(entity.embedding)
                    val score = VectorMath.cosineSimilarity(queryVector, photoVector)
                    val name = photosById[entity.mediaStoreId]?.displayName ?: "id=${entity.mediaStoreId}"
                    name to score
                }.sortedByDescending { it.second }

                val top3 = ranked.take(3).joinToString(" | ") { (name, score) ->
                    "$name (%.4f)".format(score)
                }
                val minScore = ranked.last().second
                val maxScore = ranked.first().second

                Log.i(
                    TAG,
                    "SORGU='$query' (${queryMs}ms) | aralik=[%.4f .. %.4f] | TOP3: $top3".format(
                        minScore,
                        maxScore
                    )
                )
            }
        } finally {
            engine.closeAllSessions()
        }
    }

    companion object {
        private const val TAG = "GallerySearchTest"
    }
}