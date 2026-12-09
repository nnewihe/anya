// RecordScreen.kt -- while recording (RecordView.swift's twin): the camera picture
// (with the court on it when it was tapped before recording), and what live analysis is doing -- how far behind
// the camera it is, whether it sees the players, and anything that needs
// attention (heat, storage). PausedScreen: after the camera was taken or a
// writer failed.
package com.build2launch.anyatennis.screens

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.RadioButtonChecked
import androidx.compose.material.icons.filled.GraphicEq
import androidx.compose.material.icons.filled.Pause
import androidx.compose.material.icons.filled.SportsTennis
import androidx.compose.material.icons.filled.Storage
import androidx.compose.material.icons.filled.Thermostat
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.build2launch.anyatennis.app.AppModel
import com.build2launch.anyatennis.capture.CaptureResolution
import com.build2launch.anyatennis.storage.MatchStore
import kotlinx.coroutines.delay

@Composable
fun RecordScreen(model: AppModel) {
    var size by remember { mutableStateOf(IntSize(1, 1)) }
    var confirmStop by remember { mutableStateOf(false) }
    var tick by remember { mutableLongStateOf(0L) }
    LaunchedEffect(Unit) { while (true) { delay(1000); tick += 1 } }
    val controller = model.current
    val mapping = PreviewMapping(size)

    Box(Modifier.fillMaxSize().background(Color.Black).onSizeChanged { size = it }) {
        CameraPreview(model.pipeline)
        // Court tapped before recording: it over the preview, so a moved camera is obvious.
        val corners = controller?.manifest?.takeIf { it.isLiveCourt }?.courtCorners.orEmpty()
        Canvas(Modifier.fillMaxSize()) {
            if (corners.size != 4) return@Canvas
            val points = corners.map { mapping.toView(it.x, it.y) }
            drawPath(Path().apply { moveTo(points[0].x, points[0].y); points.drop(1).forEach { lineTo(it.x, it.y) }; close() },
                Theme.court.copy(alpha = 0.6f), style = Stroke(width = 1.5.dp.toPx()))
        }
        Row(Modifier.fillMaxSize().safeDrawingPadding().padding(16.dp)) {
            Column(Modifier.fillMaxHeight()) {
                tick.let { _ -> StatusBar(model) }
                Spacer(Modifier.weight(1f))
            }
            Spacer(Modifier.weight(1f))
            Box(Modifier.fillMaxHeight(), contentAlignment = Alignment.Center) { StopButton { confirmStop = true } }
        }
    }
    if (confirmStop) {
        val hasCourt = controller?.manifest?.hasCourt == true
        AlertDialog(
            onDismissRequest = { confirmStop = false },
            title = { Text(if (hasCourt) "Stop recording and make the reel?" else "Stop recording?") },
            confirmButton = {
                TextButton(onClick = { confirmStop = false; model.stop() }) {
                    Text(if (hasCourt) "Stop and make the reel" else "Stop and tap the court", color = Theme.record)
                }
            },
            dismissButton = { TextButton(onClick = { confirmStop = false }) { Text("Keep recording") } },
            containerColor = Theme.cardRaised,
        )
    }
}

@Composable
private fun StatusBar(model: AppModel) {
    val controller = model.current
    val status = controller?.analysisStatus
    val recorded = controller?.secondsRecorded ?: 0.0
    val behind = maxOf(0.0, recorded - (status?.secondsAnalysed ?: 0.0))
    val freeGB = MatchStore.freeBytes() / 1e9
    // Warn with an hour's recording left, at the size being recorded.
    val hourGB = controller?.manifest?.let { CaptureResolution.forSource(it.sourceWidth, it.sourceHeight).gigabytesPerHour } ?: 15
    Row(horizontalArrangement = Arrangement.spacedBy(14.dp), verticalAlignment = Alignment.CenterVertically) {
        Row(Modifier.background(Theme.record.copy(alpha = 0.85f), CircleShape).padding(horizontal = 14.dp, vertical = 9.dp),
            verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            PulsingDot(Color.White)
            Text(clock(recorded), style = Theme.display(20, FontWeight.SemiBold))
        }
        Row(Modifier.glass(CircleShape).padding(horizontal = 14.dp, vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(14.dp)) {
            StatusLabel(Icons.Filled.GraphicEq, "analysis ${behind.toInt()} s behind")
            val far = status?.farPlayers
            StatusLabel(Icons.Filled.SportsTennis,
                if (far != null) "near ${status.nearPlayers} · far $far" else "near players ${status?.nearPlayers ?: 0}")
            if (status?.pausedForHeat == true) StatusLabel(Icons.Filled.Thermostat, "phone hot: analysis paused", Theme.warning)
            if (freeGB < hourGB) StatusLabel(Icons.Filled.Storage, "${freeGB.toInt()} GB left", Theme.warning)
        }
    }
}

@Composable
private fun StatusLabel(icon: ImageVector, text: String, tint: Color = Color.White) {
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        Icon(icon, null, tint = tint, modifier = Modifier.size(16.dp))
        Text(text, color = tint, fontSize = 15.sp, fontWeight = FontWeight.Medium)
    }
}

/** The camera app's shutter, as Stop. */
@Composable
private fun StopButton(onClick: () -> Unit) {
    Box(Modifier.size(84.dp).clip(CircleShape).clickable(onClick = onClick).semantics { contentDescription = "Stop" },
        contentAlignment = Alignment.Center) {
        Box(Modifier.size(76.dp).border(4.dp, Color.White, CircleShape))
        Box(Modifier.size(32.dp).background(Theme.record, RoundedCornerShape(8.dp)))
    }
}

@Composable
fun PausedScreen(model: AppModel) {
    Box(Modifier.fillMaxSize().padding(16.dp), contentAlignment = Alignment.Center) {
        Column(Modifier.card(32.dp), horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(18.dp)) {
            Badge(Icons.Filled.Pause, Theme.warning, 88.dp)
            Text("Recording paused", style = Theme.display(28, FontWeight.Black))
            // The reason, when Android gave one (the camera taken by another app, a writer failing).
            model.current?.error?.let { Text(it, textAlign = TextAlign.Center, modifier = Modifier.widthIn(max = 500.dp)) }
            Text("Everything up to the interruption is saved. Check the camera still points at the court, then carry on.",
                textAlign = TextAlign.Center, color = Theme.secondary, modifier = Modifier.widthIn(max = 500.dp))
            Row(horizontalArrangement = Arrangement.spacedBy(16.dp), verticalAlignment = Alignment.CenterVertically) {
                PrimaryButton("Resume recording", { model.current?.manifest?.let { model.resume(it) } },
                    icon = Icons.Outlined.RadioButtonChecked, tint = Theme.record, large = true)
                SecondaryButton(if (model.current?.manifest?.hasCourt == true) "Stop and make the reel" else "Stop and tap the court",
                    { model.current?.manifest?.let { model.finish(it) } })
            }
        }
    }
}

fun clock(seconds: Double): String {
    val s = seconds.toInt()
    return "%d:%02d:%02d".format(s / 3600, s / 60 % 60, s % 60)
}
