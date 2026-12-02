// CalibrateScreen.kt -- court before recording (CalibrateView.swift's twin):
// after framing (SetupScreen), tap the four corners of the SINGLES court on the
// live preview in order -- near-left, near-right, far-right, far-left. Drag a
// corner to fine-tune it. The tapped corners define the court for the whole
// match (court metres = homography of these four points), and the preview
// frame at Start recording becomes the camera track's reference, so the whole
// analysis runs while the match is played.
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
import androidx.compose.material.icons.filled.FiberManualRecord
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
import com.build2launch.anyatennis.app.AppModel

private val NAMES = listOf("near-left", "near-right", "far-right", "far-left")

@Composable
fun CalibrateScreen(model: AppModel) {
    val corners = remember { mutableStateListOf<Offset>() }   // analysis px
    var size by remember { mutableStateOf(IntSize(1, 1)) }
    var dragging by remember { mutableStateOf(-1) }
    var working by remember { mutableStateOf(false) }
    val mapping = PreviewMapping(size)
    val labels = rememberTextMeasurer()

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
                CircleIconButton(Icons.AutoMirrored.Filled.ArrowBack, "Back") { model.backToSetup() }
                Spacer(Modifier.weight(1f))
                Column(
                    Modifier.glass(RoundedCornerShape(18.dp)).padding(horizontal = 18.dp, vertical = 10.dp),
                    horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Text(
                        if (corners.size < 4) "Tap the ${NAMES[corners.size]} corner of the singles court"
                        else "Drag a corner to adjust, then start recording",
                        fontWeight = FontWeight.SemiBold, fontSize = 17.sp,
                    )
                    Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        for (i in 0 until 4) {
                            val width by animateDpAsState(if (i == corners.size) 22.dp else 12.dp, spring(), label = "pill")
                            Box(Modifier.width(width).height(6.dp)
                                .background(if (i < corners.size) Theme.court else Color.White.copy(alpha = 0.25f), CircleShape))
                        }
                    }
                }
                Spacer(Modifier.weight(1f))
                CircleIconButton(Icons.Filled.Refresh, "Start over", onClick = { corners.clear() }, enabled = corners.isNotEmpty())
            }
            Spacer(Modifier.weight(1f))
            PrimaryButton(
                "Start recording",
                onClick = {
                    working = true
                    model.startMatch(corners.map { Point2(it.x.toDouble(), it.y.toDouble()) }).invokeOnCompletion { working = false }
                },
                icon = Icons.Filled.FiberManualRecord, tint = Theme.record, large = true,
                enabled = corners.size == 4 && !working,
                modifier = Modifier.align(Alignment.CenterHorizontally).shadow(12.dp, CircleShape),
            )
        }
    }
}
