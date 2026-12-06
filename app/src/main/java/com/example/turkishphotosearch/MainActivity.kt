package com.example.turkishphotosearch

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeOut
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.itemsIndexed
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ArrowDropDown
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.Clear
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Search
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalSoftwareKeyboardController
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import androidx.core.content.ContextCompat
import androidx.core.splashscreen.SplashScreen.Companion.installSplashScreen
import androidx.lifecycle.ViewModelProvider
import coil.compose.AsyncImage
import coil.request.ImageRequest
import com.example.turkishphotosearch.data.media.PhotoFolder
import com.example.turkishphotosearch.ui.DisplayPhoto
import com.example.turkishphotosearch.ui.GalleryUiState
import com.example.turkishphotosearch.ui.GalleryViewModel
import com.example.turkishphotosearch.ui.theme.TurkishPhotoSearchTheme
import kotlinx.coroutines.delay
import java.util.Locale

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        installSplashScreen()
        super.onCreate(savedInstanceState)
        val viewModel = ViewModelProvider(
            this,
            GalleryViewModel.factory(applicationContext)
        )[GalleryViewModel::class.java]

        setContent {
            TurkishPhotoSearchTheme {
                var showBrandSplash by remember { mutableStateOf(true) }

                LaunchedEffect(Unit) {
                    delay(850)
                    showBrandSplash = false
                }

                Box(modifier = Modifier.fillMaxSize()) {
                    GallerySearchScreen(viewModel = viewModel)

                    AnimatedVisibility(
                        visible = showBrandSplash,
                        exit = fadeOut(animationSpec = tween(durationMillis = 350))
                    ) {
                        SplashOverlay()
                    }
                }
            }
        }
    }
}

@Composable
private fun GallerySearchScreen(viewModel: GalleryViewModel) {
    val context = LocalContext.current
    val keyboardController = LocalSoftwareKeyboardController.current
    val uiState by viewModel.uiState.collectAsState()
    var selectedPhoto by remember { mutableStateOf<DisplayPhoto?>(null) }

    val permissionsToRequest = remember { galleryPermissionsForApiLevel() }
    var hasPermission by remember { mutableStateOf(hasGalleryAccess(context)) }

    val permissionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestMultiplePermissions()
    ) {
        hasPermission = hasGalleryAccess(context)
    }

    LaunchedEffect(hasPermission) {
        if (hasPermission) {
            viewModel.loadGallery()
        }
    }

    Scaffold(modifier = Modifier.fillMaxSize()) { innerPadding ->
        Column(
            modifier = Modifier
                .padding(innerPadding)
                .fillMaxSize()
                .padding(12.dp)
        ) {
            // 1) Turkce Arama Cubugu + Ara Butonu
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically
            ) {
                OutlinedTextField(
                    value = uiState.query,
                    onValueChange = viewModel::onQueryChange,
                    label = { Text("Fotoğraflarda ara") },
                    singleLine = true,
                    leadingIcon = { Icon(Icons.Default.Search, contentDescription = null) },
                    trailingIcon = {
                        if (uiState.query.isNotEmpty()) {
                            IconButton(onClick = { viewModel.clearSearch() }) {
                                Icon(Icons.Default.Clear, contentDescription = "Temizle")
                            }
                        }
                    },
                    keyboardOptions = KeyboardOptions(imeAction = ImeAction.Search),
                    keyboardActions = KeyboardActions(
                        onSearch = {
                            keyboardController?.hide()
                            viewModel.submitSearch()
                        }
                    ),
                    modifier = Modifier.weight(1f)
                )

                Spacer(modifier = Modifier.width(8.dp))

                Button(
                    onClick = {
                        keyboardController?.hide()
                        viewModel.submitSearch()
                    },
                    enabled = hasPermission && !uiState.isSearching && uiState.query.isNotBlank()
                ) {
                    Text("Ara")
                }
            }

            Spacer(modifier = Modifier.height(8.dp))

            if (!hasPermission) {
                Box(
                    modifier = Modifier.fillMaxSize(),
                    contentAlignment = Alignment.Center
                ) {
                    Column(horizontalAlignment = Alignment.CenterHorizontally) {
                        Text("Fotoğraflarını çevrimdışı aramak için galeri izni gerekli.")
                        Spacer(modifier = Modifier.height(12.dp))
                        Button(onClick = { permissionLauncher.launch(permissionsToRequest) }) {
                            Text("Galeri İzni Ver")
                        }
                    }
                }
            } else {
                // 2) Klasor Secici
                if (uiState.folders.isNotEmpty()) {
                    FolderSelectorRow(
                        folders = uiState.folders,
                        selectedBucketId = uiState.selectedBucketId,
                        selectedFolderName = uiState.selectedFolderName,
                        totalInFolder = uiState.totalGalleryPhotos,
                        onSelectFolder = viewModel::selectFolder
                    )
                    Spacer(modifier = Modifier.height(8.dp))
                }

                // 3) Canli Indeksleme Durum Karti
                IndexingStatusCard(
                    uiState = uiState,
                    onStart = viewModel::startIndexing,
                    onStop = viewModel::stopIndexing
                )

                uiState.statusMessage?.let { msg ->
                    Spacer(modifier = Modifier.height(6.dp))
                    Text(
                        text = msg,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.primary
                    )
                }
                uiState.errorMessage?.let { err ->
                    Spacer(modifier = Modifier.height(6.dp))
                    Text(
                        text = err,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.error
                    )
                }

                Spacer(modifier = Modifier.height(8.dp))

                // 4) Ozet Baslik Satiri
                ResultHeaderRow(uiState = uiState, onClearSearch = viewModel::clearSearch)

                Spacer(modifier = Modifier.height(8.dp))

                // 5) Icerik Alani
                when {
                    uiState.isSearching -> {
                        Box(
                            modifier = Modifier.fillMaxSize(),
                            contentAlignment = Alignment.Center
                        ) {
                            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                                CircularProgressIndicator()
                                Spacer(modifier = Modifier.height(10.dp))
                                Text(
                                    text = "Anlamsal arama yapılıyor...",
                                    style = MaterialTheme.typography.bodyMedium
                                )
                            }
                        }
                    }

                    uiState.isLoadingGallery -> {
                        Box(
                            modifier = Modifier.fillMaxSize(),
                            contentAlignment = Alignment.Center
                        ) {
                            CircularProgressIndicator()
                        }
                    }

                    uiState.displayedPhotos.isEmpty() -> {
                        Box(
                            modifier = Modifier.fillMaxSize(),
                            contentAlignment = Alignment.Center
                        ) {
                            Text(
                                text = if (uiState.isInSearchMode) {
                                    "\"${uiState.activeSearchQuery}\" için eşleşen fotoğraf bulunamadı."
                                } else {
                                    "Bu klasörde fotoğraf bulunamadı."
                                },
                                style = MaterialTheme.typography.bodyMedium
                            )
                        }
                    }

                    else -> {
                        LazyVerticalGrid(
                            columns = GridCells.Fixed(3),
                            horizontalArrangement = Arrangement.spacedBy(4.dp),
                            verticalArrangement = Arrangement.spacedBy(4.dp),
                            modifier = Modifier.fillMaxSize()
                        ) {
                            itemsIndexed(
                                items = uiState.displayedPhotos,
                                key = { _, item -> item.photo.id },
                                contentType = { _, _ -> "gallery_photo" }
                            ) { index, item ->
                                PhotoGridTile(
                                    item = item,
                                    rank = if (uiState.isInSearchMode) index + 1 else null,
                                    context = context,
                                    onClick = { selectedPhoto = item }
                                )
                            }
                        }
                    }
                }
            }
        }
    }

    selectedPhoto?.let { photo ->
        FullScreenPhotoDialog(
            item = photo,
            context = context,
            onDismiss = { selectedPhoto = null }
        )
    }
}

@Composable
private fun FolderSelectorRow(
    folders: List<PhotoFolder>,
    selectedBucketId: Long,
    selectedFolderName: String,
    totalInFolder: Int,
    onSelectFolder: (Long) -> Unit
) {
    var expanded by remember { mutableStateOf(false) }

    Box(modifier = Modifier.fillMaxWidth()) {
        OutlinedButton(
            onClick = { expanded = true },
            modifier = Modifier.fillMaxWidth()
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Text(
                    text = "Klasör: $selectedFolderName ($totalInFolder)",
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.weight(1f)
                )
                Icon(
                    imageVector = Icons.Default.ArrowDropDown,
                    contentDescription = "Klasör seç"
                )
            }
        }

        DropdownMenu(
            expanded = expanded,
            onDismissRequest = { expanded = false },
            modifier = Modifier.fillMaxWidth(0.9f)
        ) {
            folders.forEach { folder ->
                val isSelected = folder.bucketId == selectedBucketId
                DropdownMenuItem(
                    text = {
                        Text(
                            text = "${folder.name} (${folder.photoCount})",
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                    },
                    trailingIcon = {
                        if (isSelected) {
                            Icon(
                                imageVector = Icons.Default.Check,
                                contentDescription = "Seçili"
                            )
                        }
                    },
                    onClick = {
                        expanded = false
                        onSelectFolder(folder.bucketId)
                    }
                )
            }
        }
    }
}

@Composable
private fun IndexingStatusCard(
    uiState: GalleryUiState,
    onStart: () -> Unit,
    onStop: () -> Unit
) {
    val isComplete = uiState.totalGalleryPhotos > 0 &&
            uiState.indexedPhotoCount >= uiState.totalGalleryPhotos

    Card(
        modifier = Modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(
            containerColor = MaterialTheme.colorScheme.surfaceVariant
        )
    ) {
        Column(modifier = Modifier.padding(10.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = when {
                            uiState.isIndexing -> "${uiState.selectedFolderName} indeksleniyor..."
                            isComplete -> "${uiState.selectedFolderName} tamamen indekslendi"
                            else -> "İndeksleme hazır"
                        },
                        style = MaterialTheme.typography.labelLarge,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                    Text(
                        text = "${uiState.indexedPhotoCount} / ${uiState.totalGalleryPhotos} fotoğraf aranabilir",
                        style = MaterialTheme.typography.bodySmall
                    )
                }

                Spacer(modifier = Modifier.width(8.dp))

                if (uiState.isIndexing) {
                    OutlinedButton(onClick = onStop) {
                        Text("Durdur")
                    }
                } else if (!isComplete && uiState.totalGalleryPhotos > 0) {
                    Button(onClick = onStart) {
                        Text(if (uiState.indexedPhotoCount > 0) "Devam Et" else "Başlat")
                    }
                }
            }

            if (uiState.totalGalleryPhotos > 0 && (!isComplete || uiState.isIndexing)) {
                Spacer(modifier = Modifier.height(6.dp))
                LinearProgressIndicator(
                    progress = { uiState.indexingProgress },
                    modifier = Modifier.fillMaxWidth()
                )
            }
        }
    }
}

@Composable
private fun ResultHeaderRow(
    uiState: GalleryUiState,
    onClearSearch: () -> Unit
) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        val summary = if (uiState.isInSearchMode) {
            val msPart = uiState.lastSearchDurationMs?.let { " (${it} ms)" } ?: ""
            "\"${uiState.activeSearchQuery}\": ${uiState.displayedPhotos.size} sonuç$msPart"
        } else {
            "${uiState.selectedFolderName}: ${uiState.totalGalleryPhotos} fotoğraf"
        }

        Text(
            text = summary,
            style = MaterialTheme.typography.labelLarge,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier.weight(1f)
        )

        if (uiState.isInSearchMode) {
            Spacer(modifier = Modifier.width(8.dp))
            Text(
                text = "Klasöre dön",
                style = MaterialTheme.typography.labelMedium,
                color = MaterialTheme.colorScheme.primary,
                modifier = Modifier.clickable(onClick = onClearSearch)
            )
        }
    }
}

@Composable
private fun PhotoGridTile(
    item: DisplayPhoto,
    rank: Int?,
    context: Context,
    onClick: () -> Unit
) {
    val imageRequest = remember(item.photo.uri) {
        ImageRequest.Builder(context)
            .data(item.photo.uri)
            .size(300)
            .allowRgb565(true)
            .crossfade(false)
            .build()
    }

    Box(
        modifier = Modifier
            .fillMaxWidth()
            .aspectRatio(1f)
            .clickable(onClick = onClick)
    ) {
        AsyncImage(
            model = imageRequest,
            contentDescription = item.photo.displayName,
            contentScale = ContentScale.Crop,
            modifier = Modifier.fillMaxSize()
        )

        rank?.let { r ->
            Text(
                text = "#$r",
                color = Color(0xFF34D399),
                fontSize = 12.sp,
                fontWeight = FontWeight.Bold,
                modifier = Modifier
                    .align(Alignment.BottomEnd)
                    .padding(6.dp)
                    .background(
                        color = Color(0xCC140E24),
                        shape = RoundedCornerShape(6.dp)
                    )
                    .padding(horizontal = 6.dp, vertical = 2.dp)
            )
        }
    }
}

@Composable
private fun FullScreenPhotoDialog(
    item: DisplayPhoto,
    context: Context,
    onDismiss: () -> Unit
) {
    val fullRequest = remember(item.photo.uri) {
        ImageRequest.Builder(context)
            .data(item.photo.uri)
            .size(1600)
            .crossfade(true)
            .build()
    }

    Dialog(
        onDismissRequest = onDismiss,
        properties = DialogProperties(usePlatformDefaultWidth = false)
    ) {
        Surface(
            modifier = Modifier.fillMaxSize(),
            color = Color.Black
        ) {
            Box(modifier = Modifier.fillMaxSize()) {
                AsyncImage(
                    model = fullRequest,
                    contentDescription = item.photo.displayName,
                    contentScale = ContentScale.Fit,
                    modifier = Modifier.fillMaxSize()
                )

                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .align(Alignment.TopCenter)
                        .background(Color.Black.copy(alpha = 0.55f))
                        .padding(horizontal = 12.dp, vertical = 8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = item.photo.displayName,
                            color = Color.White,
                            style = MaterialTheme.typography.bodyMedium,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                        item.score?.let { score ->
                            Text(
                                text = "Benzerlik skoru: ${String.format(Locale.US, "%.4f", score)}",
                                color = Color(0xFF34D399),
                                style = MaterialTheme.typography.bodySmall
                            )
                        }
                    }

                    IconButton(onClick = onDismiss) {
                        Icon(
                            imageVector = Icons.Default.Close,
                            contentDescription = "Kapat",
                            tint = Color.White,
                            modifier = Modifier.size(24.dp)
                        )
                    }
                }
            }
        }
    }
}

private fun galleryPermissionsForApiLevel(): Array<String> = when {
    Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE -> arrayOf(
        Manifest.permission.READ_MEDIA_IMAGES,
        Manifest.permission.READ_MEDIA_VISUAL_USER_SELECTED
    )
    Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU -> arrayOf(
        Manifest.permission.READ_MEDIA_IMAGES
    )
    else -> arrayOf(Manifest.permission.READ_EXTERNAL_STORAGE)
}

private fun hasGalleryAccess(context: Context): Boolean {
    fun granted(permission: String): Boolean =
        ContextCompat.checkSelfPermission(context, permission) == PackageManager.PERMISSION_GRANTED

    return when {
        Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE ->
            granted(Manifest.permission.READ_MEDIA_IMAGES) ||
                    granted(Manifest.permission.READ_MEDIA_VISUAL_USER_SELECTED)
        Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU ->
            granted(Manifest.permission.READ_MEDIA_IMAGES)
        else ->
            granted(Manifest.permission.READ_EXTERNAL_STORAGE)
    }
}

@Composable
private fun SplashOverlay() {
    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(Color(0xFF140E24)),
        contentAlignment = Alignment.Center
    ) {
        Column(horizontalAlignment = Alignment.CenterHorizontally) {
            Image(
                painter = painterResource(id = R.drawable.ic_tps_splash),
                contentDescription = "TPS Logo",
                modifier = Modifier.size(128.dp)
            )
            Spacer(modifier = Modifier.height(16.dp))
            Text(
                text = "Turkish Photo Search",
                color = Color(0xFF34D399),
                fontSize = 22.sp,
                fontWeight = FontWeight.SemiBold,
                letterSpacing = 0.5.sp
            )
        }
    }
}