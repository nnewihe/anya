// CourtTapScreen.kt -- after Stop (CourtTapView.swift's twin): tap the four
// corners of the SINGLES court on a frame of the recording -- near-left,
// near-right, far-right, far-left -- and drag a corner to fine-tune it. Done
// here rather than before recording because, once the phone is up on a tripod
// or the fence, its screen is out of reach.
//
// The frame comes from the middle of the match by default; the scrubber picks
// another (one where nobody stands on a corner). The chosen frame becomes the
// camera track's reference, so the court follows the camera if it was nudged.
package com.build2launch.anyatennis.screens

import androidx.compose.animation.core.animateDpAsState
import androidx.compose.animation.core.spring
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.Movie
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Fill
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.build2launch.anya2.engine.Point2
import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.style.TextAlign
import com.build2launch.anya2.perception.BgrImage
import com.build2launch.anyatennis.app.AppModel
import com.build2launch.anyatennis.storage.MatchManifest
import com.build2launch.anyatennis.storage.RecordedFrames
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

private val NAMES = listOf("near-left", "near-right", "far-right", "far-left")

@Composable
fun CourtTapScreen(model: AppModel) {
    val manifest = model.current?.manifest
    val segments = remember(manifest?.segments) { manifest?.let { RecordedFrames.segments(it) }.orEmpty() }
    val corners = remember { mutableStateListOf<Offset>() }   // analysis px
    var size by remember { mutableStateOf(IntSize(1, 1)) }
    var dragging by remember { mutableStateOf(-1) }
    var working by remember { mutableStateOf(false) }
    var segmentIndex by remember { mutableIntStateOf(maxOf(0, segments.size / 2)) }
    var scrub by remember { mutableFloatStateOf(segmentIndex.toFloat()) }
    var frame by remember { mutableStateOf<Pair<Int, BgrImage>?>(null) }
    var picture by remember { mutableStateOf<ImageBitmap?>(null) }
    val mapping = PreviewMapping(size)
    val labels = rememberTextMeasurer()
    val density = LocalDensity.current

    LaunchedEffect(segmentIndex, manifest?.id) {
        val m = manifest ?: return@LaunchedEffect
        val segment = segments.getOrNull(segmentIndex) ?: return@LaunchedEffect
        val loaded = withContext(Dispatchers.IO) { runCatching { RecordedFrames.firstFrame(m, segment) }.getOrNull() }
        if (loaded != null) {
            frame = loaded
            picture = withContext(Dispatchers.Default) { RecordedFrames.bitmap(loaded.second).asImageBitmap() }
        }
    }

    Box(Modifier.fillMaxSize().background(Color.Black).onSizeChanged { size = it }) {
        // The recorded frame, fitted as the corners are mapped (PreviewMapping).
        val topLeft = mapping.toView(0.0, 0.0)
        val bottomRight = mapping.toView(960.0, 540.0)
        with(density) {
            val image = picture
            if (image != null) {
                Image(image, null, contentScale = ContentScale.FillBounds,
                    modifier = Modifier.offset(topLeft.x.toDp(), topLeft.y.toDp())
                        .size((bottomRight.x - topLeft.x).toDp(), (bottomRight.y - topLeft.y).toDp()))
            } else {
                CircularProgressIndicator(color = Color.White, modifier = Modifier.align(Alignment.Center))
            }
        }
        Canvas(
            Modifier.fillMaxSize()
                .pointerInput(size) {
                    detectTapGestures { tap -> if (corners.size < 4) corners += mapping.toAnalysis(tap) }
                }
                .pointerInput(size) {
                    detectDragGestures(
                        onDragStart = { start ->
                            dragging = corners.indexOfFirst { (mapping.toView(it.x.toDouble(), it.y.toDouble()) - start).getDistance() < 48f }
                        },
                        onDragEnd = { dragging = -1 },
                        onDrag = { change, _ ->
                            if (dragging >= 0) corners[dragging] = mapping.toAnalysis(change.position)
                        },
                    )
                },
        ) {
            if (corners.isEmpty()) return@Canvas
            val points = corners.map { mapping.toView(it.x.toDouble(), it.y.toDouble()) }
            val path = Path().apply {
                moveTo(points[0].x, points[0].y)
                points.drop(1).forEach { lineTo(it.x, it.y) }
                if (points.size == 4) close()
            }
            if (points.size == 4) drawPath(path, Theme.court.copy(alpha = 0.12f), style = Fill)
            drawPath(path, Theme.court, style = Stroke(width = 2.dp.toPx()))
            val r = 10.dp.toPx()
            points.forEachIndexed { i, p ->
                drawCircle(Color.Black.copy(alpha = 0.35f), r, p)
                drawCircle(Theme.court, r, p, style = Stroke(width = 2.5.dp.toPx()))
                drawCircle(Theme.court, 3.dp.toPx(), p)
                val label = labels.measure(NAMES[i], TextStyle(color = Theme.court, fontSize = 12.sp, fontWeight = FontWeight.SemiBold))
                drawText(label, topLeft = Offset(p.x - label.size.width / 2f, p.y - 22.dp.toPx() - label.size.height / 2f))
            }
        }
        Column(Modifier.fillMaxSize().safeDrawingPadding().padding(16.dp)) {
            Row(verticalAlignment = Alignment.Top, modifier = Modifier.fillMaxWidth()) {
                CircleIconButton(Icons.AutoMirrored.Filled.ArrowBack, "Back") { model.showMatches() }
                Spacer(Modifier.weight(1f))
                CircleIconButton(Icons.Filled.Refresh, "Start over", onClick = { corners.clear() }, enabled = corners.isNotEmpty())
            }
            Spacer(Modifier.weight(1f))
            // Low on the screen: the far corners are near the top of a typical frame.
            Column(
                Modifier.align(Alignment.CenterHorizontally).padding(bottom = 12.dp)
                    .glass(RoundedCornerShape(18.dp)).padding(horizontal = 18.dp, vertical = 10.dp),
                horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Text(
                    if (corners.size < 4) "Tap the ${NAMES[corners.size]} corner of the singles court"
                    else "Drag a corner to adjust, then make the reel",
                    fontWeight = FontWeight.SemiBold, fontSize = 17.sp,
                )
                Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    for (i in 0 until 4) {
                        val width by animateDpAsState(if (i == corners.size) 22.dp else 12.dp, spring(), label = "pill")
                        Box(Modifier.width(width).height(6.dp)
                            .background(if (i < corners.size) Theme.court else Color.White.copy(alpha = 0.25f), CircleShape))
                    }
                }
                if (manifest?.state == MatchManifest.State.needsCourt) manifest.lastError?.let {
                    Text(it, color = Theme.warning, fontSize = 13.sp, textAlign = TextAlign.Center, modifier = Modifier.widthIn(max = 420.dp))
                }
            }
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(16.dp)) {
                if (segments.size > 1 && manifest != null) {
                    Row(Modifier.widthIn(max = 460.dp).weight(1f, fill = false).glass(CircleShape).padding(horizontal = 16.dp, vertical = 4.dp),
                        verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                        Slider(
                            value = scrub, onValueChange = { scrub = it },
                            onValueChangeFinished = { segmentIndex = scrub.toInt().coerceIn(0, segments.size - 1) },
                            valueRange = 0f..(segments.size - 1).toFloat(), steps = maxOf(0, segments.size - 2),
                            colors = SliderDefaults.colors(thumbColor = Color.White, activeTrackColor = Theme.court),
                            modifier = Modifier.weight(1f),
                        )
                        Text(timeOf(manifest, segments.getOrNull(scrub.toInt().coerceIn(0, segments.size - 1))),
                            fontSize = 15.sp, fontWeight = FontWeight.Medium)
                    }
                }
                Spacer(Modifier.weight(1f))
                PrimaryButton(
                    "Make the reel",
                    onClick = {
                        val chosen = frame ?: return@PrimaryButton
                        working = true
                        model.setCourt(corners.map { Point2(it.x.toDouble(), it.y.toDouble()) }, chosen.second, chosen.first)
                            .invokeOnCompletion { working = false }
                    },
                    icon = Icons.Filled.Movie, large = true,
                    enabled = corners.size == 4 && frame != null && !working,
                    modifier = Modifier.shadow(12.dp, CircleShape),
                )
            }
        }
    }
}

/** Where `segment` starts in the match, as m:ss (h:mm:ss past an hour). */
private fun timeOf(manifest: MatchManifest, segment: MatchManifest.Segment?): String {
    val seconds = ((segment?.firstSourceFrame ?: 0) / manifest.sourceFPS).toInt()
    return if (seconds >= 3600) "%d:%02d:%02d".format(seconds / 3600, seconds / 60 % 60, seconds % 60)
    else "%d:%02d".format(seconds / 60, seconds % 60)
}
