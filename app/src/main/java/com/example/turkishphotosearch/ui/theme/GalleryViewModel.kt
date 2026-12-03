package com.example.turkishphotosearch.ui

import android.content.Context
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import androidx.work.WorkInfo
import com.example.turkishphotosearch.data.local.AppDatabase
import com.example.turkishphotosearch.data.media.MediaStoreRepository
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
    private val mediaRepo = MediaStoreRepository(appContext)
    private val dao = AppDatabase.getInstance(appContext).photoIndexDao()
    private val searchRepo = PhotoSearchRepository(appContext)

    private val _uiState = MutableStateFlow(GalleryUiState())
    val uiState: StateFlow<GalleryUiState> = _uiState.asStateFlow()

    private var allPhotos: List<PhotoItem> = emptyList()
    private var photosById: Map<Long, PhotoItem> = emptyMap()
    private var searchJob: Job? = null

    init {
        observeIndexedCount()
        observeIndexingWork()
    }

    fun loadGallery() {
        viewModelScope.launch {
            _uiState.update { it.copy(isLoadingGallery = true, errorMessage = null) }
            try {
                val loaded = mediaRepo.getAllPhotos()
                allPhotos = loaded
                photosById = loaded.associateBy { it.id }

                _uiState.update { state ->
                    state.copy(
                        isLoadingGallery = false,
                        totalGalleryPhotos = loaded.size,
                        displayedPhotos = if (state.isInSearchMode) {
                            state.displayedPhotos
                        } else {
                            loaded.map { DisplayPhoto(photo = it) }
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

    fun onQueryChange(newQuery: String) {
        _uiState.update { it.copy(query = newQuery, errorMessage = null) }
        if (newQuery.isBlank() && _uiState.value.isInSearchMode) {
            clearSearch()
        }
    }

    fun submitSearch() {
        val trimmed = _uiState.value.query.trim()
        if (trimmed.isEmpty()) {
            clearSearch()
            return
        }

        if (_uiState.value.indexedPhotoCount == 0) {
            _uiState.update {
                it.copy(
                    statusMessage = "Henüz indekslenmiş fotoğraf yok. Önce 'Başlat' ile indeksleme yap."
                )
            }
            return
        }

        val pausedIndexing = _uiState.value.isIndexing
        if (pausedIndexing) {
            IndexScheduler.cancelSync(appContext)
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
                val result = searchRepo.search(trimmed)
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
        _uiState.update {
            it.copy(
                query = "",
                activeSearchQuery = null,
                isSearching = false,
                lastSearchDurationMs = null,
                errorMessage = null,
                statusMessage = null,
                displayedPhotos = allPhotos.map { photo -> DisplayPhoto(photo = photo) }
            )
        }
    }

    fun startIndexing() {
        _uiState.update { it.copy(errorMessage = null, statusMessage = null) }
        IndexScheduler.enqueueSync(appContext)
    }

    fun stopIndexing() {
        IndexScheduler.cancelSync(appContext)
        _uiState.update {
            it.copy(statusMessage = "İndeksleme durduruldu. Kaldığın yerden devam edebilirsin.")
        }
    }

    private fun observeIndexedCount() {
        viewModelScope.launch {
            dao.observeIndexedCount().collect { count ->
                _uiState.update { it.copy(indexedPhotoCount = count) }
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

    companion object {
        fun factory(context: Context): ViewModelProvider.Factory =
            object : ViewModelProvider.Factory {
                @Suppress("UNCHECKED_CAST")
                override fun <T : ViewModel> create(modelClass: Class<T>): T {
                    return GalleryViewModel(context.applicationContext) as T
                }
            }
    }
}