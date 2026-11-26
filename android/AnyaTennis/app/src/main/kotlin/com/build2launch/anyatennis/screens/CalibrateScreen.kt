// CalibrateScreen.kt -- before recording: aim the camera, then tap the four
// corners of the SINGLES court in order -- near-left, near-right, far-right,
// far-left. Drag a corner to fine-tune it. The tapped corners define the court
// for the whole match (court metres = homography of these four points).
package com.build2launch.anyatennis.screens

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.FiberManualRecord
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import com.build2launch.anya2.engine.Point2
import com.build2launch.anyatennis.app.AppModel

private val NAMES = listOf("near-left", "near-right", "far-right", "far-left")

@Composable
fun CalibrateScreen(model: AppModel) {
    val corners = remember { mutableStateListOf<Offset>() }   // analysis px
    var size by remember { mutableStateOf(IntSize(1, 1)) }
    var dragging by remember { mutableStateOf(-1) }
    var working by remember { mutableStateOf(false) }
    val mapping = PreviewMapping(size)

    Box(Modifier.fillMaxSize().background(Color.Black).onSizeChanged { size = it }) {
        CameraPreview(model.pipeline)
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
            drawPath(path, Color.Yellow, style = Stroke(width = 4f))
            points.forEach { drawCircle(Color.Yellow, radius = 18f, center = it, style = Stroke(width = 4f)) }
        }
        Column(Modifier.fillMaxSize().padding(16.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
                OutlinedButton(onClick = { model.home() }) { Text("Cancel") }
                Spacer(Modifier.weight(1f))
                Text(
                    if (corners.size < 4) "Tap the ${NAMES[corners.size]} corner of the singles court"
                    else "Drag a corner to adjust, then start recording",
                    fontWeight = FontWeight.SemiBold,
                    modifier = Modifier.background(Color.Black.copy(alpha = 0.6f), RoundedCornerShape(50)).padding(12.dp),
                )
                Spacer(Modifier.weight(1f))
                OutlinedButton(onClick = { corners.clear() }, enabled = corners.isNotEmpty()) { Text("Clear") }
            }
            Spacer(Modifier.weight(1f))
            Button(
                onClick = {
                    working = true
                    model.calibrated(corners.map { Point2(it.x.toDouble(), it.y.toDouble()) }).invokeOnCompletion { working = false }
                },
                enabled = corners.size == 4 && !working,
                colors = ButtonDefaults.buttonColors(containerColor = Color(0xFFD32F2F)),
                modifier = Modifier.align(Alignment.CenterHorizontally),
            ) {
                Icon(Icons.Filled.FiberManualRecord, contentDescription = null)
                Text("  Start recording", fontWeight = FontWeight.Bold)
            }
        }
    }
}
