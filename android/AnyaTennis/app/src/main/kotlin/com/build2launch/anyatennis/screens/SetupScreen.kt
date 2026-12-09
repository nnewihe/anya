// SetupScreen.kt -- before recording (SetupView.swift's twin): aim the camera so
// the whole court is in the picture. Then, by the Settings court timing:
//   before   Next: tap the corners on the live preview (CalibrateScreen)
//   after    Start recording; the corners are tapped after Stop, on a frame of
//            the recording, when the phone is back in reach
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
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowForward
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.outlined.RadioButtonChecked
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.build2launch.anyatennis.app.AppModel
import com.build2launch.anyatennis.app.CourtTiming

@Composable
fun SetupScreen(model: AppModel) {
    var working by remember { mutableStateOf(false) }
    val courtFirst = model.settings.courtTiming == CourtTiming.BEFORE
    Box(Modifier.fillMaxSize().background(Color.Black)) {
        CameraPreview(model.pipeline)
        // Faint rule-of-thirds lines, to level the camera against the baseline.
        Canvas(Modifier.fillMaxSize()) {
            for (i in 1..2) {
                val x = size.width * i / 3f
                val y = size.height * i / 3f
                drawLine(Color.White.copy(alpha = 0.22f), Offset(x, 0f), Offset(x, size.height), 1.dp.toPx())
                drawLine(Color.White.copy(alpha = 0.22f), Offset(0f, y), Offset(size.width, y), 1.dp.toPx())
            }
        }
        Column(Modifier.fillMaxSize().safeDrawingPadding().padding(16.dp)) {
            Row(verticalAlignment = Alignment.Top, modifier = Modifier.fillMaxWidth()) {
                CircleIconButton(Icons.Filled.Close, "Cancel") { model.showHome() }
                Spacer(Modifier.weight(1f))
                Column(
                    Modifier.widthIn(max = 460.dp).glass(RoundedCornerShape(18.dp)).padding(horizontal = 18.dp, vertical = 10.dp),
                    horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(4.dp),
                ) {
                    Text("Get the whole court in the picture", fontWeight = FontWeight.SemiBold, fontSize = 17.sp)
                    Text(if (courtFirst) "Both baselines and all four singles corners. You'll tap the corners next."
                         else "Both baselines and all four singles corners. You'll tap the corners after the match.",
                        color = Theme.secondary, fontSize = 15.sp, textAlign = TextAlign.Center)
                }
                Spacer(Modifier.weight(1f))
                Spacer(Modifier.size(40.dp))
            }
            Spacer(Modifier.weight(1f))
            if (courtFirst) {
                PrimaryButton(
                    "Next: mark the court",
                    onClick = { model.showCalibrate() },
                    icon = Icons.AutoMirrored.Filled.ArrowForward, large = true,
                    modifier = Modifier.align(Alignment.CenterHorizontally).shadow(12.dp, CircleShape),
                )
            } else {
                PrimaryButton(
                    "Start recording",
                    onClick = { working = true; model.startMatch().invokeOnCompletion { working = false } },
                    icon = Icons.Outlined.RadioButtonChecked, tint = Theme.record, large = true, enabled = !working,
                    modifier = Modifier.align(Alignment.CenterHorizontally).shadow(12.dp, CircleShape),
                )
            }
        }
    }
}
