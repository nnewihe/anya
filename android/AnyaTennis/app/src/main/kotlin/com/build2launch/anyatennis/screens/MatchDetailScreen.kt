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
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.systemBarsPadding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Movie
import androidx.compose.material.icons.filled.PhotoLibrary
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Save
import androidx.compose.material.icons.filled.Share
import androidx.compose.material.icons.filled.SmartDisplay
import androidx.compose.material.icons.filled.SportsBaseball
import androidx.compose.material.icons.filled.SportsTennis
import androidx.compose.material.icons.outlined.VideoLibrary
import androidx.compose.material3.Icon
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.sp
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
import androidx.compose.material3.LinearProgressIndicator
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

    var savedInfo by remember(matchID) { mutableStateOf(false) }
    var confirmDelete by remember { mutableStateOf(false) }

    Row(Modifier.fillMaxSize().systemBarsPadding().padding(horizontal = 24.dp, vertical = 12.dp),
        horizontalArrangement = Arrangement.spacedBy(22.dp)) {
        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(16.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                CircleIconButton(Icons.AutoMirrored.Filled.ArrowBack, "Back") { model.showMatches() }
                Column {
                    Text(manifest?.displayTitle ?: "Match", style = Theme.display(24, FontWeight.Black), maxLines = 1,
                        overflow = TextOverflow.Ellipsis)
                    if (manifest != null && manifest.info.title.isNotEmpty()) {
                        Text(shortDate(manifest, withTime = true), fontSize = 13.sp, color = Theme.secondary)
                    }
                }
            }
            // 16:9, as large as fits beside the header and stats (SwiftUI's aspectRatio(.fit)).
            Box(Modifier.weight(1f, fill = false).aspectRatio(16f / 9f, matchHeightConstraintsFirst = true)
                .align(Alignment.CenterHorizontally).clip(Theme.cardShape).background(Theme.card)
                .border(1.dp, Theme.stroke, Theme.cardShape), contentAlignment = Alignment.Center) {
                if (reelFile != null) {
                    AndroidView(
                        modifier = Modifier.fillMaxSize(),
                        factory = { viewContext ->
                            VideoView(viewContext).apply {
                                setMediaController(MediaController(viewContext).also { it.setAnchorView(this) })
                                setVideoURI(Uri.fromFile(reelFile))
                                setOnPreparedListener { seekTo(1) }
                            }
                        },
                        onRelease = { it.stopPlayback() },
                    )
                } else {
                    Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(10.dp)) {
                        Icon(Icons.Filled.Movie, null, tint = Theme.tertiary, modifier = Modifier.size(34.dp))
                        Text("No reel: no points were found.", color = Theme.secondary)
                    }
                }
            }
            manifest?.reel?.let { reel ->
                Row(horizontalArrangement = Arrangement.spacedBy(26.dp)) {
                    StatChip("${reel.points}", if (reel.points == 1) "point" else "points", Icons.Filled.SportsTennis)
                    StatChip(clock(reel.seconds), "reel", Icons.Filled.Movie)
                    StatChip("${reel.nearServes + reel.farServes}", "serves found", Icons.Filled.SportsBaseball)
                }
            }
        }
        Column(Modifier.width(360.dp).verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(16.dp)) {
            Column(Modifier.card(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                SectionLabel("Match info")
                MatchInfoForm(info) { info = it; savedInfo = false }
                SecondaryButton(if (savedInfo) "Saved" else "Save info", { controller?.updateInfo(info); savedInfo = true },
                    icon = if (savedInfo) Icons.Filled.Check else Icons.Filled.Save)
            }
            Column(Modifier.card(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                SectionLabel("Keep and share")
                val reelSaved = manifest?.savedReelToGallery == true
                ActionRow(if (reelSaved) "Reel saved to the Gallery" else "Save reel to the Gallery",
                    if (reelSaved) Icons.Filled.CheckCircle else Icons.Filled.PhotoLibrary, enabled = reelFile != null && busy.isEmpty(), onClick = {
                    run("Saving the reel…") {
                        withContext(Dispatchers.IO) { GallerySaver.save(context, listOf(reelFile!!), listOf("${safeName(manifest)} reel.mp4")) }
                        controller?.update { it.copy(savedReelToGallery = true) }
                    }
                })
                val rawSaved = manifest?.savedRawToGallery == true
                ActionRow(if (rawSaved) "Recording saved to the Gallery" else "Save full recording to the Gallery",
                    if (rawSaved) Icons.Filled.CheckCircle else Icons.Outlined.VideoLibrary, enabled = manifest != null && busy.isEmpty(), onClick = {
                    run("Saving the full recording…") {
                        val m = manifest ?: return@run
                        withContext(Dispatchers.IO) {
                            GallerySaver.save(context, m.parts.map { MatchStore.file(it.file, matchID) },
                                m.parts.mapIndexed { i, _ -> "${safeName(m)} part ${i + 1}.mp4" })
                        }
                        controller?.update { it.copy(savedRawToGallery = true) }
                    }
                })
                if (reelFile != null) {
                    ActionRow("Share the reel", Icons.Filled.Share, onClick = {
                        val uri = FileProvider.getUriForFile(context, context.packageName + ".files", reelFile)
                        val send = Intent(Intent.ACTION_SEND).setType("video/mp4").putExtra(Intent.EXTRA_STREAM, uri)
                            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                        context.startActivity(Intent.createChooser(send, "Share the reel"))
                    })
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
                    Row(Modifier.padding(horizontal = 14.dp, vertical = 4.dp), verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Icon(Icons.Filled.SmartDisplay, null, tint = Theme.secondary, modifier = Modifier.size(16.dp))
                        Text("YouTube upload: not set up in this build", fontSize = 13.sp, color = Theme.secondary)
                    }
                }
                if (busy.isNotEmpty()) {
                    Text(busy, fontSize = 14.sp, modifier = Modifier.padding(top = 4.dp))
                    LinearProgressIndicator(Modifier.fillMaxWidth(), color = Theme.accent)
                }
                manifest?.lastError?.let { Text(it, fontSize = 13.sp, color = Theme.warning) }
            }
            ActionRow("Delete match", Icons.Filled.Delete, tint = Theme.record, onClick = { confirmDelete = true })
        }
    }
    if (confirmDelete) {
        DeleteMatchDialog(onDelete = { model.delete(matchID); model.showMatches() }, onDismiss = { confirmDelete = false })
    }
}

@Composable
private fun YouTubeSection(manifest: MatchManifest?, privacy: String, setPrivacy: (String) -> Unit, idle: Boolean,
                           scope: CoroutineScope, onUpload: () -> Unit, onResume: () -> Unit, onSignOut: suspend () -> Unit) {
    val context = LocalContext.current
    val videoID = manifest?.upload?.videoID
    when {
        videoID != null -> ActionRow("On YouTube", Icons.Filled.SmartDisplay, onClick = {
            context.startActivity(Intent(Intent.ACTION_VIEW, Uri.parse("https://youtu.be/$videoID")))
        })
        manifest?.upload?.sessionURL != null -> ActionRow("Uploading to YouTube… (tap to resume)", Icons.Filled.Refresh, onClick = onResume)
        else -> {
            val options = listOf("private" to "Private", "unlisted" to "Unlisted", "public" to "Public")
            SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth()) {
                options.forEachIndexed { i, (value, label) ->
                    SegmentedButton(selected = privacy == value, onClick = { setPrivacy(value) },
                        shape = SegmentedButtonDefaults.itemShape(i, options.size)) { Text(label) }
                }
            }
            ActionRow("Upload the reel to YouTube", Icons.Filled.SmartDisplay, enabled = idle && manifest?.reel != null, onClick = onUpload)
        }
    }
    TextButton(onClick = { scope.launch { onSignOut() } }) { Text("Disconnect Google account", fontSize = 13.sp) }
}

private fun safeName(manifest: MatchManifest?): String =
    (manifest?.displayTitle ?: "Anya match").replace(Regex("[^A-Za-z0-9 ._-]"), "-").take(60)
