package com.example.ui.theme

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

private val DarkColorScheme = darkColorScheme(
    primary = CyanPulse,
    onPrimary = Color(0xFF002533),
    primaryContainer = CyanMuted,
    onPrimaryContainer = TextPrimaryDark,
    secondary = EmeraldBio,
    onSecondary = Color(0xFF00281B),
    secondaryContainer = EmeraldDark,
    onSecondaryContainer = TextPrimaryDark,
    tertiary = AmberBench,
    onTertiary = Color(0xFF2B1B00),
    tertiaryContainer = AmberDark,
    onTertiaryContainer = TextPrimaryDark,
    error = CoralAlert,
    onError = Color(0xFF33080B),
    errorContainer = CoralDark,
    onErrorContainer = TextPrimaryDark,
    background = AbyssBg,
    onBackground = TextPrimaryDark,
    surface = AbyssSurface,
    onSurface = TextPrimaryDark,
    surfaceVariant = AbyssSurfaceVariant,
    onSurfaceVariant = TextSecondaryDark,
    outline = AbyssOutline
)

private val LightColorScheme = lightColorScheme(
    primary = OceanPrimary,
    onPrimary = Color.White,
    primaryContainer = Color(0xFFCDEEFB),
    onPrimaryContainer = Color(0xFF001F2A),
    secondary = OceanSecondary,
    onSecondary = Color.White,
    secondaryContainer = Color(0xFFC4F5DF),
    onSecondaryContainer = Color(0xFF002114),
    tertiary = OceanTertiary,
    onTertiary = Color.White,
    tertiaryContainer = Color(0xFFFFE1C2),
    onTertiaryContainer = Color(0xFF331800),
    error = OceanError,
    onError = Color.White,
    errorContainer = Color(0xFFFFDAD6),
    onErrorContainer = Color(0xFF410002),
    background = LabBg,
    onBackground = TextPrimaryLight,
    surface = LabSurface,
    onSurface = TextPrimaryLight,
    surfaceVariant = LabSurfaceVariant,
    onSurfaceVariant = TextSecondaryLight,
    outline = LabOutline
)

@Composable
fun FishSegBenchTheme(
    darkTheme: Boolean = isSystemInDarkTheme(),
    content: @Composable () -> Unit
) {
    val colorScheme = if (darkTheme) DarkColorScheme else LightColorScheme
    MaterialTheme(
        colorScheme = colorScheme,
        typography = Typography,
        content = content
    )
}
