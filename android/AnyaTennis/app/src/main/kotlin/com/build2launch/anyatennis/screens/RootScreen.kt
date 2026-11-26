// RootScreen.kt -- the screen AppModel says is up, plus the home screen: start a
// new match, pick up an interrupted one, open a finished reel.
package com.build2launch.anyatennis.screens

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ChevronRight
import androidx.compose.material.icons.filled.VideoCall
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.build2launch.anyatennis.app.AppModel
import com.build2launch.anyatennis.storage.MatchManifest

@Composable
fun RootScreen(model: AppModel, requestPermissions: (() -> Unit) -> Unit) {
    Surface(Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.background) {
        when (val screen = model.screen) {
            AppModel.Screen.List -> MatchListScreen(model, requestPermissions)
            AppModel.Screen.Calibrate -> CalibrateScreen(model)
            AppModel.Screen.Record -> RecordScreen(model)
            AppModel.Screen.Paused -> PausedScreen(model)
            AppModel.Screen.Finish -> FinishScreen(model)
            is AppModel.Screen.Detail -> MatchDetailScreen(model, screen.id)
        }
    }
    val screen = model.screen
    BackHandler(enabled = screen == AppModel.Screen.Calibrate || screen is AppModel.Screen.Detail) { model.home() }
    model.error?.let { message ->
        AlertDialog(
            onDismissRequest = { model.error = null },
            title = { Text("Anya") },
            text = { Text(message) },
            confirmButton = { TextButton(onClick = { model.error = null }) { Text("OK") } },
        )
    }
}

private val UNFINISHED = setOf(MatchManifest.State.calibrated, MatchManifest.State.paused, MatchManifest.State.recording,
    MatchManifest.State.failed, MatchManifest.State.finishing)

@Composable
fun MatchListScreen(model: AppModel, requestPermissions: (() -> Unit) -> Unit) {
    val unfinished = model.matches.filter { it.state in UNFINISHED }
    val finished = model.matches.filter { it.state == MatchManifest.State.finished }
    LazyColumn(Modifier.fillMaxSize().padding(horizontal = 24.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
        item {
            Text("Anya Tennis", style = MaterialTheme.typography.headlineLarge, fontWeight = FontWeight.Bold,
                modifier = Modifier.padding(top = 24.dp))
        }
        item {
            Button(onClick = { requestPermissions { model.newMatch() } }) {
                Icon(Icons.Filled.VideoCall, contentDescription = null)
                Text("  New match", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
            }
            Text("Put the phone on a tripod behind the baseline, high enough to see the whole court.",
                style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.padding(top = 6.dp))
        }
        if (unfinished.isNotEmpty()) {
            item { Text("Interrupted", style = MaterialTheme.typography.titleMedium, modifier = Modifier.padding(top = 12.dp)) }
            items(unfinished, key = { it.id }) { match ->
                Card(Modifier.fillMaxWidth()) {
                    Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                        Text(match.displayTitle, style = MaterialTheme.typography.titleMedium)
                        Text(match.lastError ?: if (match.parts.isEmpty()) "Calibrated, not recorded yet."
                            else "Recording stopped unexpectedly. What's recorded is safe.",
                            style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            if (match.state == MatchManifest.State.paused || match.state == MatchManifest.State.calibrated) {
                                OutlinedButton(onClick = { requestPermissions { model.resume(match) } }) {
                                    Text(if (match.parts.isEmpty()) "Record" else "Resume recording")
                                }
                            }
                            if (match.parts.isNotEmpty()) OutlinedButton(onClick = { model.finish(match) }) { Text("Finish") }
                            OutlinedButton(onClick = { model.delete(match.id) }) { Text("Delete", color = Color(0xFFEF5350)) }
                        }
                    }
                }
            }
        }
        item { Text("Matches", style = MaterialTheme.typography.titleMedium, modifier = Modifier.padding(top = 12.dp)) }
        if (finished.isEmpty()) {
            item { Text("No matches yet.", color = MaterialTheme.colorScheme.onSurfaceVariant) }
        }
        items(finished, key = { it.id }) { match ->
            Row(Modifier.fillMaxWidth().clickable { model.showDetail(match.id) }.padding(vertical = 10.dp),
                verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text(match.displayTitle, style = MaterialTheme.typography.titleMedium)
                    match.reel?.let {
                        Text("${it.points} points · reel ${clock(it.seconds)}", style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                }
                Icon(Icons.Filled.ChevronRight, contentDescription = null)
            }
            HorizontalDivider()
        }
    }
}
