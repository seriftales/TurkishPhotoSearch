package com.example.turkishphotosearch.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable

private val TpsColorScheme = darkColorScheme(
    primary = TpsEmeraldPrimary,
    onPrimary = TpsOnEmerald,
    primaryContainer = TpsEmeraldContainer,
    onPrimaryContainer = TpsOnEmeraldContainer,
    secondary = TpsPurpleAccent,
    onSecondary = TpsDeepPurpleBg,
    secondaryContainer = TpsPurpleContainer,
    onSecondaryContainer = TpsTextPrimary,
    tertiary = TpsPurpleOutline,
    onTertiary = TpsTextPrimary,
    background = TpsDeepPurpleBg,
    onBackground = TpsTextPrimary,
    surface = TpsPurpleSurface,
    onSurface = TpsTextPrimary,
    surfaceVariant = TpsPurpleCard,
    onSurfaceVariant = TpsTextSecondary,
    outline = TpsPurpleOutline,
    outlineVariant = TpsPurpleCard,
    error = TpsErrorRed,
    onError = TpsOnError
)

@Composable
fun TurkishPhotoSearchTheme(
    content: @Composable () -> Unit
) {
    MaterialTheme(
        colorScheme = TpsColorScheme,
        typography = Typography,
        content = content
    )
}