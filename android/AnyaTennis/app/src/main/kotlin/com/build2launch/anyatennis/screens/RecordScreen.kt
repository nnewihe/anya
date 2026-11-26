// RecordScreen.kt -- while recording: the camera picture with the tapped court on
// it, and what live analysis is doing -- how far behind the camera it is,
// whether it sees the players, and anything that needs attention (heat,
// storage). PausedScreen: after the camera was taken or a writer failed.
package com.build2launch.anyatennis.screens

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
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
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import com.build2launch.anyatennis.app.AppModel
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
        val corners = controller?.manifest?.courtCorners.orEmpty()
        Canvas(Modifier.fillMaxSize()) {
            if (corners.size != 4) return@Canvas
            val points = corners.map { mapping.toView(it.x, it.y) }
            drawPath(Path().apply { moveTo(points[0].x, points[0].y); points.drop(1).forEach { lineTo(it.x, it.y) }; close() },
                Color.Yellow.copy(alpha = 0.6f), style = Stroke(width = 3f))
        }
        Column(Modifier.fillMaxSize().padding(16.dp)) {
            tick.let { _ ->
                val status = controller?.analysisStatus
                val recorded = controller?.secondsRecorded ?: 0.0
                val behind = maxOf(0.0, recorded - (status?.secondsAnalysed ?: 0.0))
                val freeGB = MatchStore.freeBytes() / 1e9
                Row(horizontalArrangement = Arrangement.spacedBy(16.dp),
                    modifier = Modifier.background(Color.Black.copy(alpha = 0.6f), RoundedCornerShape(50)).padding(12.dp)) {
                    Text("● ${clock(recorded)}", color = Color(0xFFFF5252))
                    Text("analysis ${behind.toInt()} s behind")
                    Text("near ${status?.nearPlayers ?: 0} · far ${status?.farPlayers ?: 0}")
                    if (status?.pausedForHeat == true) Text("phone hot: analysis paused", color = Color(0xFFFFA726))
                    if (freeGB < 15) Text("${freeGB.toInt()} GB left", color = Color(0xFFFFA726))
                }
            }
            Spacer(Modifier.weight(1f))
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.End) {
                Button(onClick = { confirmStop = true }, colors = ButtonDefaults.buttonColors(containerColor = Color(0xFFD32F2F))) {
                    Icon(Icons.Filled.Stop, contentDescription = null)
                    Text("  Stop", fontWeight = FontWeight.Bold)
                }
            }
        }
    }
    if (confirmStop) {
        AlertDialog(
            onDismissRequest = { confirmStop = false },
            title = { Text("Stop recording and make the reel?") },
            confirmButton = { TextButton(onClick = { confirmStop = false; model.stop() }) { Text("Stop and make the reel") } },
            dismissButton = { TextButton(onClick = { confirmStop = false }) { Text("Keep recording") } },
        )
    }
}

@Composable
fun PausedScreen(model: AppModel) {
    Column(Modifier.fillMaxSize().padding(24.dp), horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(20.dp, Alignment.CenterVertically)) {
        Text("Recording paused", style = MaterialTheme.typography.headlineMedium, fontWeight = FontWeight.Bold)
        Text(model.current?.error ?: "Everything up to the interruption is saved.",
            textAlign = TextAlign.Center, modifier = Modifier.widthIn(max = 520.dp))
        Text("Check the camera still points at the court, then carry on.", textAlign = TextAlign.Center,
            color = MaterialTheme.colorScheme.onSurfaceVariant)
        Row(horizontalArrangement = Arrangement.spacedBy(16.dp)) {
            Button(onClick = { model.current?.manifest?.let { model.resume(it) } }) { Text("Resume recording") }
            OutlinedButton(onClick = { model.current?.manifest?.let { model.finish(it) } }) { Text("Finish the match") }
        }
    }
}

fun clock(seconds: Double): String {
    val s = seconds.toInt()
    return "%d:%02d:%02d".format(s / 3600, s / 60 % 60, s % 60)
}
