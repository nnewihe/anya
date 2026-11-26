// FinishScreen.kt -- after Stop: analysis catches up with the camera and the reel
// is cut -- seconds when analysis kept up, longer if the phone ran hot. The
// match info is typed here meanwhile, so the wait is not idle.
package com.build2launch.anyatennis.screens

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import com.build2launch.anyatennis.app.AppModel
import com.build2launch.anyatennis.storage.MatchManifest

@Composable
fun FinishScreen(model: AppModel) {
    val controller = model.current
    var info by remember(controller) { mutableStateOf(controller?.manifest?.info ?: MatchManifest.Info()) }
    Row(Modifier.fillMaxSize().padding(24.dp), horizontalArrangement = Arrangement.spacedBy(32.dp)) {
        Column(Modifier.widthIn(max = 420.dp).verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Text("Match info", style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
            MatchInfoForm(info) { info = it }
            OutlinedButton(onClick = { controller?.updateInfo(info) }) { Text("Save info") }
        }
        Column(Modifier.weight(1f).fillMaxSize(), horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(16.dp, Alignment.CenterVertically)) {
            val manifest = controller?.manifest
            when {
                manifest?.state == MatchManifest.State.finished && manifest.reel == null -> {
                    Text("?", style = MaterialTheme.typography.displayMedium, color = Color(0xFFFFA726))
                    Text(manifest.lastError ?: "No points were found.", style = MaterialTheme.typography.titleMedium)
                    Text("The full recording is kept; save it to the Gallery from the match.", color = MaterialTheme.colorScheme.onSurfaceVariant)
                    Button(onClick = { controller.updateInfo(info); model.showDetail(manifest.id) }) { Text("Open the match") }
                }
                manifest?.state == MatchManifest.State.finished -> {
                    Text("✓", style = MaterialTheme.typography.displayMedium, color = Color(0xFF66BB6A))
                    Text("The reel is ready", style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
                    manifest.reel?.let { Text("${it.points} points · ${clock(it.seconds)}", color = MaterialTheme.colorScheme.onSurfaceVariant) }
                    Button(onClick = { controller.updateInfo(info); model.showDetail(manifest.id) }) { Text("Open the reel") }
                }
                manifest?.state == MatchManifest.State.failed -> {
                    Text("!", style = MaterialTheme.typography.displayMedium, color = Color(0xFFFFA726))
                    Text(manifest.lastError ?: "Something went wrong.", textAlign = TextAlign.Center)
                    Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                        Button(onClick = { model.finish(manifest) }) { Text("Try again") }
                        OutlinedButton(onClick = { controller.updateInfo(info); model.home() }) { Text("Back to matches") }
                    }
                }
                else -> {
                    CircularProgressIndicator()
                    Text(controller?.finishingStep?.ifEmpty { null } ?: "Finishing…", style = MaterialTheme.typography.titleMedium)
                    val waiting = controller?.analysisStatus?.segmentsWaiting ?: 0
                    if (waiting > 0) Text("${waiting * 2} s of recording left to analyse", color = MaterialTheme.colorScheme.onSurfaceVariant)
                    Text("Keep the app open until the reel is ready.", style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
            }
        }
    }
}

@Composable
fun MatchInfoForm(info: MatchManifest.Info, onChange: (MatchManifest.Info) -> Unit) {
    fun player(i: Int, value: String) = onChange(info.copy(players = info.players.toMutableList().also { it[i] = value }))
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        OutlinedTextField(info.title, { onChange(info.copy(title = it)) }, label = { Text("Title (e.g. Club final)") }, singleLine = true)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            OutlinedTextField(info.players[0], { player(0, it) }, label = { Text("Near player") }, singleLine = true, modifier = Modifier.weight(1f))
            OutlinedTextField(info.players[1], { player(1, it) }, label = { Text("Partner (doubles)") }, singleLine = true, modifier = Modifier.weight(1f))
        }
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            OutlinedTextField(info.players[2], { player(2, it) }, label = { Text("Far player") }, singleLine = true, modifier = Modifier.weight(1f))
            OutlinedTextField(info.players[3], { player(3, it) }, label = { Text("Partner (doubles)") }, singleLine = true, modifier = Modifier.weight(1f))
        }
        OutlinedTextField(info.location, { onChange(info.copy(location = it)) }, label = { Text("Where") }, singleLine = true)
        OutlinedTextField(info.notes, { onChange(info.copy(notes = it)) }, label = { Text("Notes") }, minLines = 2, maxLines = 4)
    }
}
