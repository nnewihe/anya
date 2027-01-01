// Theme.kt -- the app's look in one place (Theme.swift's twin). The colours are
// the iOS app's: black background, iOS system blue for actions, red for
// recording, green for done, orange for attention, yellow for the court -- set
// in cards, capsule buttons and translucent panels over the camera.
package com.build2launch.anyatennis.screens

import android.graphics.BitmapFactory
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.collectIsPressedAsState
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.SportsTennis
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.scale
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Dp
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.input.VisualTransformation
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.build2launch.anyatennis.R
import com.build2launch.anyatennis.storage.MatchStore
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

object Theme {
    val background = Color.Black
    val card = Color(0xFF1C1C1C)                       // white 0.11, as on iOS
    val cardRaised = Color(0xFF262626)
    val stroke = Color.White.copy(alpha = 0.08f)
    val field = Color.White.copy(alpha = 0.07f)
    val accent = Color(0xFF0A84FF)                     // iOS system blue (dark)
    val record = Color(0xFFFF453A)                     // iOS system red (dark)
    val done = Color(0xFF30D158)
    val warning = Color(0xFFFF9F0A)
    val court = Color(0xFFFFD60A)
    val secondary = Color(0x99EBEBF5)                  // iOS secondary label (dark)
    val tertiary = Color(0x4DEBEBF5)

    val radius = 22.dp
    val smallRadius = 14.dp
    val cardShape = RoundedCornerShape(radius)

    /** Heavy type for headings and numbers (iOS uses SF Rounded; Android has no system rounded face). */
    fun display(size: Int, weight: FontWeight = FontWeight.Bold) = TextStyle(fontSize = size.sp, fontWeight = weight, lineHeight = (size * 1.15).sp)

    val colors = darkColorScheme(
        primary = accent, onPrimary = Color.White, background = background, onBackground = Color.White,
        surface = card, onSurface = Color.White, onSurfaceVariant = secondary, error = record,
    )
}

/** iOS: "1 point", "3 points". */
fun points(count: Int) = if (count == 1) "1 point" else "$count points"

// ── surfaces ──────────────────────────────────────────────────────────────

/** A dark rounded card. */
fun Modifier.card(padding: Dp = 18.dp, fill: Color = Theme.card): Modifier =
    clip(Theme.cardShape).background(fill).border(1.dp, Theme.stroke, Theme.cardShape).padding(padding)

/** A translucent panel for controls over the camera picture (iOS's glass). */
fun Modifier.glass(shape: Shape): Modifier =
    background(Color(0xFF161616).copy(alpha = 0.72f), shape).border(1.dp, Color.White.copy(alpha = 0.12f), shape)

/** Small caps label above a section. */
@Composable
fun SectionLabel(text: String) {
    Text(text.uppercase(), fontSize = 12.sp, fontWeight = FontWeight.SemiBold, letterSpacing = 1.6.sp, color = Theme.secondary)
}

// ── buttons ───────────────────────────────────────────────────────────────

@Composable
private fun pressScale(source: MutableInteractionSource): Float {
    val pressed by source.collectIsPressedAsState()
    return if (pressed) 0.97f else 1f
}

/** Filled capsule: the one main action on a screen. */
@Composable
fun PrimaryButton(text: String, onClick: () -> Unit, modifier: Modifier = Modifier, icon: ImageVector? = null,
                  tint: Color = Theme.accent, large: Boolean = false, enabled: Boolean = true) {
    val source = remember { MutableInteractionSource() }
    Row(
        modifier.scale(pressScale(source)).clip(CircleShape).background(tint.copy(alpha = if (enabled) 1f else 0.35f))
            .clickable(source, null, enabled = enabled, onClick = onClick)
            .padding(if (large) PaddingValues(horizontal = 26.dp, vertical = 15.dp) else PaddingValues(horizontal = 18.dp, vertical = 11.dp)),
        verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        if (icon != null) Icon(icon, null, tint = Color.White, modifier = Modifier.size(if (large) 22.dp else 18.dp))
        Text(text, color = Color.White, fontWeight = FontWeight.SemiBold, fontSize = if (large) 19.sp else 16.sp)
    }
}

/** Quiet capsule: the other actions. */
@Composable
fun SecondaryButton(text: String?, onClick: () -> Unit, modifier: Modifier = Modifier, icon: ImageVector? = null,
                    tint: Color = Color.White, enabled: Boolean = true, description: String? = text) {
    val source = remember { MutableInteractionSource() }
    val pressed by source.collectIsPressedAsState()
    Row(
        modifier.clip(CircleShape).background(Color.White.copy(alpha = if (pressed) 0.16f else 0.09f))
            .clickable(source, null, enabled = enabled, onClick = onClick)
            .padding(horizontal = 16.dp, vertical = 10.dp),
        verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        val color = tint.copy(alpha = if (enabled) 1f else 0.4f)
        if (icon != null) Icon(icon, description, tint = color, modifier = Modifier.size(18.dp))
        if (text != null) Text(text, color = color, fontWeight = FontWeight.Medium, fontSize = 16.sp)
    }
}

/** A full-width row in an action list (Save, Share, Delete…). */
@Composable
fun ActionRow(text: String, icon: ImageVector, onClick: () -> Unit, tint: Color = Theme.accent, enabled: Boolean = true) {
    val source = remember { MutableInteractionSource() }
    val pressed by source.collectIsPressedAsState()
    val shape = RoundedCornerShape(Theme.smallRadius)
    Row(
        Modifier.fillMaxWidth().clip(shape).background(Color.White.copy(alpha = if (pressed) 0.12f else 0.05f))
            .clickable(source, null, enabled = enabled, onClick = onClick)
            .padding(horizontal = 14.dp, vertical = 12.dp),
        verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        val color = tint.copy(alpha = if (enabled) 1f else 0.4f)
        Icon(icon, null, tint = color, modifier = Modifier.size(20.dp))
        Text(text, color = color, fontWeight = FontWeight.Medium, fontSize = 16.sp)
    }
}

/** A round icon button, for Back / Close over any background. */
@Composable
fun CircleIconButton(icon: ImageVector, description: String, enabled: Boolean = true, onClick: () -> Unit) {
    Box(
        Modifier.size(40.dp).clip(CircleShape).glass(CircleShape).clickable(enabled = enabled, onClick = onClick),
        contentAlignment = Alignment.Center,
    ) {
        Icon(icon, description, tint = Color.White.copy(alpha = if (enabled) 1f else 0.4f), modifier = Modifier.size(20.dp))
    }
}

// ── small pieces ──────────────────────────────────────────────────────────

/** A number with a label: "3 points", "0:00:37 reel". */
@Composable
fun StatChip(value: String, label: String, icon: ImageVector, tint: Color = Theme.accent) {
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
        Box(Modifier.size(30.dp).background(tint.copy(alpha = 0.15f), CircleShape), contentAlignment = Alignment.Center) {
            Icon(icon, null, tint = tint, modifier = Modifier.size(16.dp))
        }
        Column {
            Text(value, style = Theme.display(17, FontWeight.SemiBold))
            Text(label, fontSize = 12.sp, color = Theme.secondary)
        }
    }
}

/** A match's calibration frame (the court as the camera saw it), or a placeholder. */
@Composable
fun MatchThumbnail(matchID: String, modifier: Modifier = Modifier) {
    val image by produceState<ImageBitmap?>(null, matchID) {
        value = withContext(Dispatchers.IO) {
            runCatching { BitmapFactory.decodeFile(MatchStore.file("calibration.png", matchID).path)?.asImageBitmap() }.getOrNull()
        }
    }
    Box(modifier.background(Brush.verticalGradient(listOf(Color(0xFF2E2E2E), Color(0xFF171717)))), contentAlignment = Alignment.Center) {
        val bitmap = image
        if (bitmap != null) {
            Image(bitmap, null, contentScale = ContentScale.Crop, modifier = Modifier.matchParentSize())
        } else {
            Icon(Icons.Filled.SportsTennis, null, tint = Theme.tertiary, modifier = Modifier.size(30.dp))
        }
    }
}

/** The app mark and name. */
@Composable
fun Wordmark(size: Dp = 34.dp) {
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
        Image(painterResource(R.drawable.logo), null, modifier = Modifier.size(size).clip(RoundedCornerShape(size * 0.24f)))
        val type = (size.value * 0.5f).sp
        Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            Text("ANYA", fontSize = type, fontWeight = FontWeight.Black, letterSpacing = 2.sp)
            Text("TENNIS", fontSize = type, fontWeight = FontWeight.Medium, letterSpacing = 2.sp, color = Theme.secondary)
        }
    }
}

/** A pulsing dot, for "recording now". */
@Composable
fun PulsingDot(color: Color = Theme.record) {
    val alpha by rememberInfiniteTransition(label = "pulse").animateFloat(
        0.35f, 1f, infiniteRepeatable(tween(800), RepeatMode.Reverse), label = "alpha")
    Box(Modifier.size(10.dp).background(color.copy(alpha = alpha), CircleShape))
}

/** A big status symbol in a tinted circle. */
@Composable
fun Badge(icon: ImageVector, tint: Color, size: Dp = 92.dp) {
    Box(Modifier.size(size).background(tint.copy(alpha = 0.16f), CircleShape), contentAlignment = Alignment.Center) {
        Icon(icon, null, tint = tint, modifier = Modifier.size(size * 0.45f))
    }
}

/** A filled rounded field with a placeholder, for dark cards (FilledFieldStyle). */
@Composable
fun FilledField(value: String, onChange: (String) -> Unit, placeholder: String, modifier: Modifier = Modifier,
                singleLine: Boolean = true, minLines: Int = 1, maxLines: Int = 1,
                password: Boolean = false, keyboardType: KeyboardType = KeyboardType.Text) {
    BasicTextField(
        value, onChange, modifier = modifier,
        visualTransformation = if (password) PasswordVisualTransformation() else VisualTransformation.None,
        keyboardOptions = KeyboardOptions(keyboardType = if (password) KeyboardType.Password else keyboardType),
        singleLine = singleLine, minLines = minLines, maxLines = if (singleLine) 1 else maxLines,
        textStyle = TextStyle(color = Color.White, fontSize = 16.sp),
        cursorBrush = SolidColor(Theme.accent),
        decorationBox = { inner ->
            Box(Modifier.fillMaxWidth().background(Theme.field, RoundedCornerShape(12.dp)).padding(horizontal = 12.dp, vertical = 11.dp)) {
                if (value.isEmpty()) Text(placeholder, color = Theme.tertiary, fontSize = 16.sp)
                inner()
            }
        },
    )
}

@Composable
fun AppTheme(content: @Composable () -> Unit) = MaterialTheme(colorScheme = Theme.colors, content = content)
