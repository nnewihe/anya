// FinishScreen.kt -- after Stop (FinishView.swift's twin): analysis catches up
// with the camera and the reel is cut -- seconds when analysis kept up, longer
// if the phone ran hot. The match info is typed here meanwhile, so the wait is
// not idle.
package com.build2launch.anyatennis.screens

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.QuestionMark
import androidx.compose.material.icons.filled.Save
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.build2launch.anyatennis.app.AppModel
import com.build2launch.anyatennis.analysis.CourtFinisher
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.layout.fillMaxWidth
import com.build2launch.anyatennis.storage.MatchManifest

@Composable
fun FinishScreen(model: AppModel) {
    val controller = model.current
    var info by remember(controller) { mutableStateOf(controller?.manifest?.info ?: MatchManifest.Info()) }
    fun openMatch() {
        val c = controller ?: return
        c.updateInfo(info)
        model.showDetail(c.manifest.id)
    }

    Row(Modifier.fillMaxSize().safeDrawingPadding().padding(horizontal = 24.dp, vertical = 8.dp),
        horizontalArrangement = Arrangement.spacedBy(24.dp), verticalAlignment = Alignment.CenterVertically) {
        Column(Modifier.widthIn(max = 440.dp).verticalScroll(rememberScrollState())) {
            Column(Modifier.card(18.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                Text("Match info", style = Theme.display(24, FontWeight.Black))
                Text("Fill this in while the reel is cut.", fontSize = 15.sp, color = Theme.secondary)
                MatchInfoForm(info) { info = it }
                SecondaryButton("Save info", { controller?.updateInfo(info) }, icon = Icons.Filled.Save)
            }
        }
        Column(Modifier.weight(1f).fillMaxHeight(), horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(16.dp, Alignment.CenterVertically)) {
            val manifest = controller?.manifest
            when {
                manifest?.state == MatchManifest.State.finished && manifest.reel == null -> {
                    Badge(Icons.Filled.QuestionMark, Theme.warning)
                    Text(manifest.lastError ?: "No points were found.", fontSize = 20.sp, fontWeight = FontWeight.SemiBold, textAlign = TextAlign.Center)
                    Text("The full recording is kept; save it to the Gallery from the match.", color = Theme.secondary, textAlign = TextAlign.Center)
                    PrimaryButton("Open the match", ::openMatch, large = true)
                }
                manifest?.state == MatchManifest.State.finished -> {
                    Badge(Icons.Filled.Check, Theme.done)
                    Text("The reel is ready", style = Theme.display(28, FontWeight.Black))
                    manifest.reel?.let {
                        Text("${points(it.points)} · ${clock(it.seconds)}", fontSize = 17.sp, fontWeight = FontWeight.SemiBold, color = Theme.secondary)
                    }
                    PrimaryButton("Open the reel", ::openMatch, icon = Icons.Filled.PlayArrow, large = true)
                }
                manifest?.state == MatchManifest.State.failed -> {
                    Badge(Icons.Filled.Warning, Theme.warning)
                    Text(manifest.lastError ?: "Something went wrong.", fontSize = 17.sp, fontWeight = FontWeight.SemiBold, textAlign = TextAlign.Center)
                    Row(horizontalArrangement = Arrangement.spacedBy(12.dp), verticalAlignment = Alignment.CenterVertically) {
                        PrimaryButton("Try again", { model.finish(manifest) })
                        SecondaryButton("Back to matches", { controller.updateInfo(info); model.showMatches() })
                    }
                }
                else -> {
                    Box(Modifier.size(92.dp).background(Theme.accent.copy(alpha = 0.12f), CircleShape), contentAlignment = Alignment.Center) {
                        CircularProgressIndicator(color = Theme.accent, modifier = Modifier.size(40.dp))
                    }
                    Text(controller?.finishingStep?.ifEmpty { null } ?: "Finishing…", style = Theme.display(24), textAlign = TextAlign.Center)
                    val progress = controller?.finishProgress
                    val waiting = controller?.analysisStatus?.segmentsWaiting ?: 0
                    if (progress != null && progress.samplesTotal > 0) {
                        val fraction = progress.samplesDone.toFloat() / progress.samplesTotal
                        LinearProgressIndicator(progress = { fraction }, color = Theme.accent, trackColor = Theme.stroke,
                            modifier = Modifier.widthIn(max = 320.dp).fillMaxWidth())
                        Text(progressText(progress, fraction), fontSize = 17.sp, fontWeight = FontWeight.SemiBold,
                            color = if (progress.pausedForHeat) Theme.warning else Theme.secondary)
                    } else if (waiting > 0) {
                        Text("${waiting * 2} s of recording left to analyse", fontSize = 17.sp,
                            fontWeight = FontWeight.SemiBold, color = Theme.secondary)
                    }
                    // Android keeps going in the background (a foreground service), unlike iOS.
                    Text("You can leave the app; the reel keeps being made.", fontSize = 13.sp, color = Theme.tertiary)
                }
            }
        }
    }
}

private fun progressText(progress: CourtFinisher.Progress, fraction: Float): String {
    val percent = (fraction * 100).toInt()
    if (progress.pausedForHeat) return "$percent% · paused while the phone cools"
    val left = progress.secondsLeft ?: return "$percent%"
    if (left <= 0) return "$percent%"
    return "$percent% · about ${kotlin.math.ceil(left / 60).toInt()} min left"
}

@Composable
fun MatchInfoForm(info: MatchManifest.Info, onChange: (MatchManifest.Info) -> Unit) {
    fun player(i: Int, value: String) = onChange(info.copy(players = info.players.toMutableList().also { it[i] = value }))
    Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
        FilledField(info.title, { onChange(info.copy(title = it)) }, "Title (e.g. Club final)")
        Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            FilledField(info.players[0], { player(0, it) }, "Near player", Modifier.weight(1f))
            FilledField(info.players[1], { player(1, it) }, "Partner (doubles)", Modifier.weight(1f))
        }
        Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            FilledField(info.players[2], { player(2, it) }, "Far player", Modifier.weight(1f))
            FilledField(info.players[3], { player(3, it) }, "Partner (doubles)", Modifier.weight(1f))
        }
        FilledField(info.location, { onChange(info.copy(location = it)) }, "Where")
        FilledField(info.notes, { onChange(info.copy(notes = it)) }, "Notes", singleLine = false, minLines = 2, maxLines = 4)
    }
}
