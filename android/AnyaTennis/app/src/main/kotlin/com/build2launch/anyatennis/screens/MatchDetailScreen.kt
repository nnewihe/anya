// MatchDetailScreen.kt -- a finished match: watch the reel, save it (or the whole
// recording) to the Gallery, share it, or upload it to YouTube.
package com.build2launch.anyatennis.screens

import android.app.Activity
import android.content.Intent
import android.net.Uri
import android.widget.MediaController
import android.widget.VideoView
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.IntentSenderRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.FileProvider
import com.build2launch.anyatennis.app.AppModel
import com.build2launch.anyatennis.output.GallerySaver
import com.build2launch.anyatennis.output.YouTubeUploader
import com.build2launch.anyatennis.storage.MatchManifest
import com.build2launch.anyatennis.storage.MatchStore
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

@Composable
fun MatchDetailScreen(model: AppModel, matchID: String) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val controller = model.current
    val manifest = controller?.manifest
    val reelFile = manifest?.reel?.let { MatchStore.file(it.file, matchID) }
    var info by remember(matchID) { mutableStateOf(manifest?.info ?: MatchManifest.Info()) }
    var busy by remember { mutableStateOf("") }
    var privacy by remember { mutableStateOf("private") }

    fun run(label: String, work: suspend () -> Unit) {
        busy = label
        scope.launch {
            try {
                work()
                controller?.update { it.copy(lastError = null) }
            } catch (failure: Throwable) {
                controller?.update { it.copy(lastError = failure.message ?: failure.toString()) }
            } finally {
                busy = ""
            }
        }
    }

    suspend fun startUpload(token: String) {
        val m = controller?.manifest ?: return
        val reel = reelFile ?: return
        val players = m.info.players.filter { it.isNotEmpty() }.joinToString(", ")
        val description = listOf(players, m.info.location, m.info.notes, "Highlights cut by Anya Tennis.")
            .filter { it.isNotEmpty() }.joinToString("\n")
        val session = YouTubeUploader.openSession(reel, m.displayTitle, description, privacy, token)
        controller.update { it.copy(upload = it.upload.copy(sessionURL = session, privacy = privacy)) }
        YouTubeUploader.send(context, matchID)
    }

    val consent = rememberLauncherForActivityResult(ActivityResultContracts.StartIntentSenderForResult()) { result ->
        if (result.resultCode == Activity.RESULT_OK) {
            run("Starting the upload…") { startUpload(YouTubeUploader.tokenFromConsent(context as Activity, result.data)) }
        }
    }

    Row(Modifier.fillMaxSize().padding(16.dp), horizontalArrangement = Arrangement.spacedBy(24.dp)) {
        Column(Modifier.weight(1f), horizontalAlignment = Alignment.CenterHorizontally) {
            if (reelFile != null) {
                AndroidView(
                    modifier = Modifier.fillMaxWidth().aspectRatio(16f / 9f),
                    factory = { viewContext ->
                        VideoView(viewContext).apply {
                            setMediaController(MediaController(viewContext).also { it.setAnchorView(this) })
                            setVideoURI(Uri.fromFile(reelFile))
                            setOnPreparedListener { seekTo(1) }
                        }
                    },
                    onRelease = { it.stopPlayback() },
                )
                manifest.reel?.let {
                    Text("${it.points} points · ${clock(it.seconds)} · ${it.nearServes + it.farServes} serves found",
                        style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.padding(top = 6.dp))
                }
            } else {
                Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                    Text("No reel: no points were found.", color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
            }
        }
        Column(Modifier.width(380.dp).verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            TextButton(onClick = { model.home() }) { Text("‹ Matches") }
            MatchInfoForm(info) { info = it }
            OutlinedButton(onClick = { controller?.updateInfo(info) }) { Text("Save info") }
            HorizontalDivider()
            OutlinedButton(enabled = reelFile != null && busy.isEmpty(), onClick = {
                run("Saving the reel…") {
                    withContext(Dispatchers.IO) { GallerySaver.save(context, listOf(reelFile!!), listOf("${safeName(manifest)} reel.mp4")) }
                    controller?.update { it.copy(savedReelToGallery = true) }
                }
            }) { Text(if (manifest?.savedReelToGallery == true) "Reel saved to the Gallery" else "Save reel to the Gallery") }
            OutlinedButton(enabled = manifest != null && busy.isEmpty(), onClick = {
                run("Saving the full recording…") {
                    val m = manifest ?: return@run
                    withContext(Dispatchers.IO) {
                        GallerySaver.save(context, m.parts.map { MatchStore.file(it.file, matchID) },
                            m.parts.mapIndexed { i, _ -> "${safeName(m)} part ${i + 1}.mp4" })
                    }
                    controller?.update { it.copy(savedRawToGallery = true) }
                }
            }) { Text(if (manifest?.savedRawToGallery == true) "Recording saved to the Gallery" else "Save full recording to the Gallery") }
            if (reelFile != null) {
                OutlinedButton(onClick = {
                    val uri = FileProvider.getUriForFile(context, context.packageName + ".files", reelFile)
                    val send = Intent(Intent.ACTION_SEND).setType("video/mp4").putExtra(Intent.EXTRA_STREAM, uri)
                        .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                    context.startActivity(Intent.createChooser(send, "Share the reel"))
                }) { Text("Share the reel") }
            }
            if (YouTubeUploader.isConfigured) {
                YouTubeSection(manifest, privacy, { privacy = it }, busy.isEmpty(), scope, onUpload = {
                    run("Starting the upload…") {
                        try {
                            startUpload(YouTubeUploader.accessToken(context))
                        } catch (needs: YouTubeUploader.NeedsConsent) {
                            needs.result.pendingIntent?.let { consent.launch(IntentSenderRequest.Builder(it.intentSender).build()) }
                        }
                    }
                }, onResume = { YouTubeUploader.send(context, matchID) }, onSignOut = { YouTubeUploader.signOut(context) })
            } else {
                Text("YouTube upload: not set up in this build", style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            OutlinedButton(onClick = { model.delete(matchID); model.home() }) { Text("Delete match", color = Color(0xFFEF5350)) }
            if (busy.isNotEmpty()) { Text(busy); LinearProgressIndicator(Modifier.fillMaxWidth()) }
            manifest?.lastError?.let { Text(it, style = MaterialTheme.typography.bodySmall, color = Color(0xFFFFA726)) }
        }
    }
}

@Composable
private fun YouTubeSection(manifest: MatchManifest?, privacy: String, setPrivacy: (String) -> Unit, idle: Boolean,
                           scope: CoroutineScope, onUpload: () -> Unit, onResume: () -> Unit, onSignOut: suspend () -> Unit) {
    val context = LocalContext.current
    val videoID = manifest?.upload?.videoID
    when {
        videoID != null -> OutlinedButton(onClick = {
            context.startActivity(Intent(Intent.ACTION_VIEW, Uri.parse("https://youtu.be/$videoID")))
        }) { Text("On YouTube") }
        manifest?.upload?.sessionURL != null -> OutlinedButton(onClick = onResume) { Text("Uploading to YouTube… (tap to resume)") }
        else -> {
            val options = listOf("private" to "Private", "unlisted" to "Unlisted", "public" to "Public")
            SingleChoiceSegmentedButtonRow {
                options.forEachIndexed { i, (value, label) ->
                    SegmentedButton(selected = privacy == value, onClick = { setPrivacy(value) },
                        shape = SegmentedButtonDefaults.itemShape(i, options.size)) { Text(label) }
                }
            }
            OutlinedButton(enabled = idle && manifest?.reel != null, onClick = onUpload) { Text("Upload the reel to YouTube") }
        }
    }
    TextButton(onClick = { scope.launch { onSignOut() } }) { Text("Disconnect Google account") }
}

private fun safeName(manifest: MatchManifest?): String =
    (manifest?.displayTitle ?: "Anya match").replace(Regex("[^A-Za-z0-9 ._-]"), "-").take(60)
