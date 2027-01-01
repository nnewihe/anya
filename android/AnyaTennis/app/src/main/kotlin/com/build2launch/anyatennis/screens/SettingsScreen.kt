// SettingsScreen.kt -- the account, then two choices (SettingsView.swift's twin), laid out as
// My matches is: a back button and title, then a labelled section per setting,
// each option a card with what it means. Changes apply to new matches only.
package com.build2launch.anyatennis.screens

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ArrowBackIosNew
import androidx.compose.material.icons.filled.Check
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.build2launch.anyatennis.app.AppModel
import com.build2launch.anyatennis.app.CourtTiming
import com.build2launch.anyatennis.capture.CaptureResolution

@Composable
fun SettingsScreen(model: AppModel) {
    val settings = model.settings
    val supported = model.supportedResolutions
    Column(
        Modifier.fillMaxSize().safeDrawingPadding().verticalScroll(rememberScrollState()).padding(horizontal = 24.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Column(Modifier.widthIn(max = 640.dp).fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Row(Modifier.padding(top = 16.dp, bottom = 10.dp), verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(14.dp)) {
                CircleIconButton(Icons.Filled.ArrowBackIosNew, "Back") { model.showHome() }
                Text("Settings", style = Theme.display(30, FontWeight.Black))
            }

            if (model.auth.available) {
                AccountSection(model)
                Spacer(Modifier.height(12.dp))
            }

            SectionLabel("Court")
            Text("Mark the court", fontSize = 20.sp, fontWeight = FontWeight.Bold)
            Option("Before recording",
                "Tap the court corners before you start. The match is analysed while you play, so the reel is ready " +
                    "seconds after Stop. Uses more battery and heat while recording.",
                selected = settings.courtTiming == CourtTiming.BEFORE) { settings.courtTiming = CourtTiming.BEFORE }
            Option("After recording",
                "Start recording straight away. You tap the court corners after Stop, then the analysis finishes.",
                selected = settings.courtTiming == CourtTiming.AFTER) { settings.courtTiming = CourtTiming.AFTER }

            Spacer(Modifier.height(12.dp))
            SectionLabel("Video")
            Text("Recording quality", fontSize = 20.sp, fontWeight = FontWeight.Bold)
            // The camera's own answer decides; with no answer (no camera found) both stay open.
            fun canRecord(resolution: CaptureResolution) = supported.isEmpty() || resolution in supported
            // What new matches will actually use (the saved choice, or the fallback).
            val effective = CaptureResolution.pick(settings.resolution, supported) ?: settings.resolution
            Option("4K", "Best for spotting the far player. About 11–15 GB an hour.",
                selected = effective == CaptureResolution.UHD_4K, enabled = canRecord(CaptureResolution.UHD_4K)) {
                settings.resolution = CaptureResolution.UHD_4K
            }
            Option("1080p", "About a quarter of the storage. The far player is harder to track.",
                selected = effective == CaptureResolution.FHD_1080, enabled = canRecord(CaptureResolution.FHD_1080)) {
                settings.resolution = CaptureResolution.FHD_1080
            }

            Text("Changes apply to new matches. A match keeps the settings it was started with.",
                color = Theme.tertiary, fontSize = 13.sp, modifier = Modifier.padding(top = 8.dp, bottom = 24.dp))
        }
    }
}

/** One choice: a card with a title, what it means, and a check when chosen. */
@Composable
private fun Option(title: String, detail: String, selected: Boolean, enabled: Boolean = true, onSelect: () -> Unit) {
    Row(
        Modifier.fillMaxWidth().clip(Theme.cardShape)
            .selectable(selected = selected, enabled = enabled, role = Role.RadioButton, onClick = onSelect)
            .background(if (selected) Theme.accent.copy(alpha = 0.12f) else Theme.card)
            .border(1.dp, if (selected) Theme.accent.copy(alpha = 0.6f) else Theme.stroke, Theme.cardShape)
            .padding(16.dp),
        verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        val alpha = if (enabled) 1f else 0.4f
        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Text(title, fontWeight = FontWeight.SemiBold, fontSize = 17.sp, color = Color.White.copy(alpha = alpha))
            Text(if (enabled) detail else "Not supported on this phone", fontSize = 14.sp,
                color = Theme.secondary.copy(alpha = Theme.secondary.alpha * alpha))
        }
        Box(
            Modifier.size(26.dp).clip(CircleShape)
                .background(if (selected) Theme.accent else Color.Transparent)
                .border(2.dp, if (selected) Theme.accent else Color.White.copy(alpha = 0.25f * alpha), CircleShape),
            contentAlignment = Alignment.Center,
        ) {
            if (selected) Icon(Icons.Filled.Check, null, tint = Color.White, modifier = Modifier.size(16.dp))
        }
    }
}
