package com.example.turkishphotosearch.ui

import android.content.Context
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import androidx.work.WorkInfo
import com.example.turkishphotosearch.data.local.AppDatabase
import com.example.turkishphotosearch.data.media.MediaStoreRepository
import com.example.turkishphotosearch.data.media.PhotoFolder
import com.example.turkishphotosearch.data.media.PhotoItem
import com.example.turkishphotosearch.data.search.PhotoSearchRepository
import com.example.turkishphotosearch.work.IndexScheduler
import com.example.turkishphotosearch.work.PhotoIndexWorker
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

data class DisplayPhoto(
    val photo: PhotoItem,
    val score: Float? = null
)

data class GalleryUiState(
    val query: String = "",
    val activeSearchQuery: String? = null,
    val isSearching: Boolean = false,
    val isLoadingGallery: Boolean = false,
    val isIndexing: Boolean = false,
    val folders: List<PhotoFolder> = emptyList(),
    val selectedBucketId: Long = PhotoItem.ALL_BUCKETS_ID,
    val selectedFolderName: String = "Tüm Galeri",
    val totalGalleryPhotos: Int = 0,
    val indexedPhotoCount: Int = 0,
    val lastSearchDurationMs: Long? = null,
    val displayedPhotos: List<DisplayPhoto> = emptyList(),
    val statusMessage: String? = null,
    val errorMessage: String? = null
) {
    val isInSearchMode: Boolean get() = activeSearchQuery != null
    val indexingProgress: Float
        get() = if (totalGalleryPhotos <= 0) 0f
        else (indexedPhotoCount.toFloat() / totalGalleryPhotos.toFloat()).coerceIn(0f, 1f)
}

class GalleryViewModel(context: Context) : ViewModel() {

    private val appContext = context.applicationContext
    private val prefs = appContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
    private val mediaRepo = MediaStoreRepository(appContext)
    private val dao = AppDatabase.getInstance(appContext).photoIndexDao()
    private val searchRepo = PhotoSearchRepository(appContext)

    private val _uiState = MutableStateFlow(
        GalleryUiState(
            selectedBucketId = prefs.getLong(KEY_SELECTED_BUCKET, PhotoItem.ALL_BUCKETS_ID)
        )
    )
    val uiState: StateFlow<GalleryUiState> = _uiState.asStateFlow()

    private var allPhotos: List<PhotoItem> = emptyList()
    private var photosById: Map<Long, PhotoItem> = emptyMap()
    private var indexedIdSet: Set<Long> = emptySet()
    private var searchJob: Job? = null

    init {
        observeIndexedIds()
        observeIndexingWork()
    }

    fun loadGallery() {
        viewModelScope.launch {
            _uiState.update { it.copy(isLoadingGallery = true, errorMessage = null) }
            try {
                val loaded = mediaRepo.getAllPhotos()
                allPhotos = loaded
                photosById = loaded.associateBy { it.id }

                val folderList = buildFolderList(loaded)
                val savedBucket = _uiState.value.selectedBucketId
                val validBucket = if (folderList.any { it.bucketId == savedBucket }) {
                    savedBucket
                } else {
                    prefs.edit().putLong(KEY_SELECTED_BUCKET, PhotoItem.ALL_BUCKETS_ID).apply()
                    PhotoItem.ALL_BUCKETS_ID
                }

                val selectedFolder = folderList.firstOrNull { it.bucketId == validBucket }
                val scopedPhotos = filterPhotosByBucket(loaded, validBucket)
                val scopedIndexed = scopedPhotos.count { it.id in indexedIdSet }

                _uiState.update { state ->
                    state.copy(
                        isLoadingGallery = false,
                        folders = folderList,
                        selectedBucketId = validBucket,
                        selectedFolderName = selectedFolder?.name ?: "Tüm Galeri",
                        totalGalleryPhotos = scopedPhotos.size,
                        indexedPhotoCount = scopedIndexed,
                        displayedPhotos = if (state.isInSearchMode) {
                            state.displayedPhotos
                        } else {
                            scopedPhotos.map { DisplayPhoto(photo = it) }
                        }
                    )
                }
            } catch (e: Exception) {
                _uiState.update {
                    it.copy(
                        isLoadingGallery = false,
                        errorMessage = "Galeri okunamadı: ${e.message}"
                    )
                }
            }
        }
    }

    fun selectFolder(bucketId: Long) {
        if (bucketId == _uiState.value.selectedBucketId) return

        prefs.edit().putLong(KEY_SELECTED_BUCKET, bucketId).apply()
        searchJob?.cancel()

        if (_uiState.value.isIndexing) {
            IndexScheduler.cancelSync(appContext)
        }

        val scopedPhotos = filterPhotosByBucket(allPhotos, bucketId)
        val scopedIndexed = scopedPhotos.count { it.id in indexedIdSet }
        val folderName = _uiState.value.folders
            .firstOrNull { it.bucketId == bucketId }
            ?.name ?: "Tüm Galeri"

        _uiState.update { state ->
            state.copy(
                selectedBucketId = bucketId,
                selectedFolderName = folderName,
                query = "",
                activeSearchQuery = null,
                isSearching = false,
                lastSearchDurationMs = null,
                totalGalleryPhotos = scopedPhotos.size,
                indexedPhotoCount = scopedIndexed,
                displayedPhotos = scopedPhotos.map { DisplayPhoto(photo = it) },
                statusMessage = null,
                errorMessage = null
            )
        }
    }

    fun onQueryChange(newQuery: String) {
        _uiState.update { it.copy(query = newQuery, errorMessage = null) }
        if (newQuery.isBlank() && _uiState.value.isInSearchMode) {
            clearSearch()
        }
    }

    fun submitSearch() {
        val stateSnapshot = _uiState.value
        val trimmed = stateSnapshot.query.trim()
        if (trimmed.isEmpty()) {
            clearSearch()
            return
        }

        if (stateSnapshot.indexedPhotoCount == 0) {
            _uiState.update {
                it.copy(
                    statusMessage = "\"${stateSnapshot.selectedFolderName}\" içinde henüz indekslenmiş fotoğraf yok. Önce 'Başlat' ile indeksle."
                )
            }
            return
        }

        val pausedIndexing = stateSnapshot.isIndexing
        if (pausedIndexing) {
            IndexScheduler.cancelSync(appContext)
        }

        val selectedBucket = stateSnapshot.selectedBucketId
        val allowedIds: Set<Long>? = if (selectedBucket == PhotoItem.ALL_BUCKETS_ID) {
            null
        } else {
            filterPhotosByBucket(allPhotos, selectedBucket).map { it.id }.toHashSet()
        }

        searchJob?.cancel()
        searchJob = viewModelScope.launch {
            _uiState.update {
                it.copy(
                    isSearching = true,
                    activeSearchQuery = trimmed,
                    errorMessage = null,
                    statusMessage = if (pausedIndexing) {
                        "Arama için indeksleme duraklatıldı; işin bitince Devam Et'e basabilirsin."
                    } else {
                        null
                    }
                )
            }

            try {
                val result = searchRepo.search(
                    query = trimmed,
                    allowedMediaStoreIds = allowedIds
                )
                val matchedItems = result.matches.mapNotNull { match ->
                    photosById[match.mediaStoreId]?.let { photo ->
                        DisplayPhoto(photo = photo, score = match.score)
                    }
                }

                _uiState.update {
                    it.copy(
                        isSearching = false,
                        lastSearchDurationMs = result.elapsedMs,
                        displayedPhotos = matchedItems
                    )
                }
            } catch (ce: CancellationException) {
                throw ce
            } catch (e: Exception) {
                _uiState.update {
                    it.copy(
                        isSearching = false,
                        errorMessage = "Arama sırasında hata oluştu: ${e.message}"
                    )
                }
            }
        }
    }

    fun clearSearch() {
        searchJob?.cancel()
        val scopedPhotos = filterPhotosByBucket(allPhotos, _uiState.value.selectedBucketId)
        _uiState.update {
            it.copy(
                query = "",
                activeSearchQuery = null,
                isSearching = false,
                lastSearchDurationMs = null,
                errorMessage = null,
                statusMessage = null,
                displayedPhotos = scopedPhotos.map { photo -> DisplayPhoto(photo = photo) }
            )
        }
    }

    fun startIndexing() {
        _uiState.update { it.copy(errorMessage = null, statusMessage = null) }
        IndexScheduler.enqueueSync(
            context = appContext,
            bucketId = _uiState.value.selectedBucketId
        )
    }

    fun stopIndexing() {
        IndexScheduler.cancelSync(appContext)
        _uiState.update {
            it.copy(statusMessage = "İndeksleme durduruldu. Kaldığın yerden devam edebilirsin.")
        }
    }

    private fun observeIndexedIds() {
        viewModelScope.launch {
            dao.observeIndexedIds().collect { ids ->
                indexedIdSet = ids.toHashSet()
                val scopedPhotos = filterPhotosByBucket(allPhotos, _uiState.value.selectedBucketId)
                val scopedIndexed = scopedPhotos.count { it.id in indexedIdSet }
                _uiState.update { it.copy(indexedPhotoCount = scopedIndexed) }
            }
        }
    }

    private fun observeIndexingWork() {
        viewModelScope.launch {
            IndexScheduler.observeSyncWork(appContext).collect { workInfos ->
                val latest = workInfos.firstOrNull()
                val active = workInfos.any {
                    it.state == WorkInfo.State.RUNNING || it.state == WorkInfo.State.ENQUEUED
                }

                val workerError = if (latest?.state == WorkInfo.State.FAILED) {
                    latest.outputData.getString(PhotoIndexWorker.KEY_ERROR)
                } else {
                    null
                }

                if (latest?.state == WorkInfo.State.SUCCEEDED) {
                    searchRepo.invalidateCache()
                }

                _uiState.update { state ->
                    state.copy(
                        isIndexing = active,
                        errorMessage = if (workerError == "MISSING_PERMISSION") {
                            "İndeksleme için galeri izni gerekli."
                        } else {
                            state.errorMessage
                        }
                    )
                }
            }
        }
    }

    private fun buildFolderList(photos: List<PhotoItem>): List<PhotoFolder> {
        val grouped = photos
            .groupBy { it.bucketId }
            .map { (bucketId, items) ->
                PhotoFolder(
                    bucketId = bucketId,
                    name = items.first().bucketName,
                    photoCount = items.size
                )
            }
            .sortedBy { it.name.lowercase() }

        return listOf(
            PhotoFolder(
                bucketId = PhotoItem.ALL_BUCKETS_ID,
                name = "Tüm Galeri",
                photoCount = photos.size
            )
        ) + grouped
    }

    private fun filterPhotosByBucket(photos: List<PhotoItem>, bucketId: Long): List<PhotoItem> {
        return if (bucketId == PhotoItem.ALL_BUCKETS_ID) {
            photos
        } else {
            photos.filter { it.bucketId == bucketId }
        }
    }

    companion object {
        private const val PREFS_NAME = "tps_prefs"
        private const val KEY_SELECTED_BUCKET = "selected_bucket_id"

        fun factory(context: Context): ViewModelProvider.Factory =
            object : ViewModelProvider.Factory {
                @Suppress("UNCHECKED_CAST")
                override fun <T : ViewModel> create(modelClass: Class<T>): T {
                    return GalleryViewModel(context.applicationContext) as T
                }
            }
    }
}