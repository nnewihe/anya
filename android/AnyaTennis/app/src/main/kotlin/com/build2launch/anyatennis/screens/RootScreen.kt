// RootScreen.kt -- the screen AppModel says is up, and My matches
// (MatchListView.swift's twin): start a new match, pick up an interrupted one,
// open a finished reel.
package com.build2launch.anyatennis.screens

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.combinedClickable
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
import androidx.compose.foundation.layout.systemBarsPadding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.GridItemSpan
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.FiberManualRecord
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.TouchApp
import androidx.compose.material.icons.filled.VideoCall
import androidx.compose.material.icons.filled.WorkspacePremium
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.safeDrawingPadding
import kotlinx.coroutines.delay
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Icon
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.build2launch.anyatennis.app.AppModel
import com.build2launch.anyatennis.storage.MatchManifest
import java.time.Instant
import java.time.ZoneId
import java.time.format.DateTimeFormatter
import java.time.format.FormatStyle

@Composable
fun RootScreen(model: AppModel, requestPermissions: (() -> Unit) -> Unit) {
    Surface(Modifier.fillMaxSize(), color = Theme.background) {
        when (val screen = model.screen) {
            AppModel.Screen.Home -> HomeScreen(model, requestPermissions)
            AppModel.Screen.List -> MatchListScreen(model, requestPermissions)
            AppModel.Screen.Settings -> SettingsScreen(model)
            AppModel.Screen.Setup -> SetupScreen(model)
            AppModel.Screen.Calibrate -> CalibrateScreen(model)
            AppModel.Screen.Court -> CourtTapScreen(model)
            AppModel.Screen.Record -> RecordScreen(model)
            AppModel.Screen.Paused -> PausedScreen(model)
            AppModel.Screen.Finish -> FinishScreen(model)
            is AppModel.Screen.Detail -> MatchDetailScreen(model, screen.id)
            AppModel.Screen.SignIn -> SignInScreen(model)
            AppModel.Screen.Paywall -> PaywallScreen(model)
            AppModel.Screen.Account -> AccountScreen(model)
        }
        model.notice?.let { NoticeBanner(it) { model.notice = null } }
    }
    // Back goes where the screen's own back button goes.
    when (model.screen) {
        AppModel.Screen.List, AppModel.Screen.Setup, AppModel.Screen.Settings -> BackHandler { model.showHome() }
        AppModel.Screen.Calibrate -> BackHandler { model.backToSetup() }
        AppModel.Screen.Court -> BackHandler { model.showMatches() }
        is AppModel.Screen.Detail -> BackHandler { model.showMatches() }
        AppModel.Screen.SignIn, AppModel.Screen.Paywall, AppModel.Screen.Account -> BackHandler { model.closeAccountScreen() }
        else -> {}
    }
    model.error?.let { message ->
        AlertDialog(
            onDismissRequest = { model.error = null },
            title = { Text("Anya") },
            text = { Text(message) },
            confirmButton = { TextButton(onClick = { model.error = null }) { Text("OK") } },
            containerColor = Theme.cardRaised,
        )
    }
}

/** A non-blocking message across the top; goes by itself after a while, or on a tap. */
@Composable
private fun NoticeBanner(text: String, onDismiss: () -> Unit) {
    LaunchedEffect(text) { delay(10_000); onDismiss() }
    Box(Modifier.fillMaxWidth().safeDrawingPadding().padding(top = 64.dp, start = 16.dp, end = 16.dp), contentAlignment = Alignment.TopCenter) {
        Row(Modifier.widthIn(max = 560.dp).clip(Theme.cardShape).clickable(onClick = onDismiss).glass(Theme.cardShape)
                .padding(horizontal = 16.dp, vertical = 12.dp),
            verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            Icon(Icons.Filled.WorkspacePremium, null, tint = Theme.warning, modifier = Modifier.size(22.dp))
            Text(text, fontSize = 15.sp)
        }
    }
}

/** "Delete this match?", as on iOS. */
@Composable
fun DeleteMatchDialog(onDelete: () -> Unit, onDismiss: () -> Unit) {
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Delete this match?") },
        text = { Text("The video is removed from this phone. Copies saved to the Gallery or YouTube stay.") },
        confirmButton = { TextButton(onClick = { onDismiss(); onDelete() }) { Text("Delete the recording and reel", color = Theme.record) } },
        dismissButton = { TextButton(onClick = onDismiss) { Text("Cancel") } },
        containerColor = Theme.cardRaised,
    )
}

fun shortDate(manifest: MatchManifest, withTime: Boolean = false): String =
    (if (withTime) DateTimeFormatter.ofLocalizedDateTime(FormatStyle.MEDIUM, FormatStyle.SHORT)
     else DateTimeFormatter.ofLocalizedDate(FormatStyle.MEDIUM))
        .withZone(ZoneId.systemDefault()).format(Instant.parse(manifest.createdAt))

@Composable
fun MatchListScreen(model: AppModel, requestPermissions: (() -> Unit) -> Unit) {
    LaunchedEffect(Unit) { model.refresh() }
    val unfinished = model.matches.filter { it.state in UNFINISHED }
    val finished = model.matches.filter { it.state == MatchManifest.State.finished }
    var deleting by remember { mutableStateOf<MatchManifest?>(null) }

    LazyVerticalGrid(
        GridCells.Adaptive(250.dp),
        Modifier.fillMaxSize().systemBarsPadding().padding(horizontal = 24.dp),
        horizontalArrangement = Arrangement.spacedBy(16.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp),
    ) {
        item(span = { GridItemSpan(maxLineSpan) }) {
            Row(Modifier.padding(top = 16.dp, bottom = 10.dp), verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(14.dp)) {
                CircleIconButton(Icons.AutoMirrored.Filled.ArrowBack, "Back") { model.showHome() }
                Text("My matches", style = Theme.display(30, FontWeight.Black))
                Spacer(Modifier.weight(1f))
                PrimaryButton("New match", { requestPermissions { model.newMatch() } }, icon = Icons.Filled.FiberManualRecord)
            }
        }
        if (unfinished.isNotEmpty()) {
            item(span = { GridItemSpan(maxLineSpan) }) { SectionLabel("To finish") }
            items(unfinished, key = { it.id }, span = { GridItemSpan(maxLineSpan) }) { match ->
                InterruptedCard(match, model, requestPermissions) { deleting = match }
            }
        }
        if (finished.isEmpty() && unfinished.isEmpty()) {
            item(span = { GridItemSpan(maxLineSpan) }) { EmptyState() }
        } else if (finished.isNotEmpty()) {
            item(span = { GridItemSpan(maxLineSpan) }) { Box(Modifier.padding(top = 10.dp)) { SectionLabel("Reels") } }
            items(finished, key = { it.id }) { match ->
                MatchCard(match, onOpen = { model.showDetail(match.id) }, onLongPress = { deleting = match })
            }
        }
        item(span = { GridItemSpan(maxLineSpan) }) { Spacer(Modifier.height(16.dp)) }
    }
    deleting?.let { match -> DeleteMatchDialog(onDelete = { model.delete(match.id) }, onDismiss = { deleting = null }) }
}

@Composable
private fun EmptyState() {
    Column(Modifier.fillMaxWidth().card(32.dp), horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(14.dp)) {
        Box(Modifier.size(84.dp).background(Theme.accent.copy(alpha = 0.15f), CircleShape), contentAlignment = Alignment.Center) {
            Icon(Icons.Filled.VideoCall, null, tint = Theme.accent, modifier = Modifier.size(40.dp))
        }
        Text("No matches yet", fontSize = 20.sp, fontWeight = FontWeight.Bold)
        Text("Put the phone on a tripod behind the baseline, high enough to see the whole court, and tap New match.",
            color = Theme.secondary, fontSize = 15.sp, textAlign = TextAlign.Center, modifier = Modifier.widthIn(max = 420.dp))
    }
}

/** A finished match: its court, title and reel. Long-press to delete (iOS: the context menu). */
@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun MatchCard(match: MatchManifest, onOpen: () -> Unit, onLongPress: () -> Unit) {
    Column(
        Modifier.clip(Theme.cardShape).background(Theme.card).border(1.dp, Theme.stroke, Theme.cardShape)
            .combinedClickable(onClick = onOpen, onLongClick = onLongPress),
    ) {
        Box(contentAlignment = Alignment.BottomEnd) {
            MatchThumbnail(match.id, Modifier.fillMaxWidth().height(130.dp))
            match.reel?.let { reel ->
                Row(Modifier.padding(10.dp).glass(CircleShape).padding(horizontal = 10.dp, vertical = 6.dp),
                    verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                    Icon(Icons.Filled.PlayArrow, null, modifier = Modifier.size(14.dp))
                    Text(clock(reel.seconds), fontSize = 12.sp, fontWeight = FontWeight.SemiBold)
                }
            }
        }
        Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Text(match.displayTitle, fontWeight = FontWeight.SemiBold, fontSize = 17.sp, maxLines = 1, overflow = TextOverflow.Ellipsis)
            Text(subtitle(match), fontSize = 13.sp, color = Theme.secondary, maxLines = 1, overflow = TextOverflow.Ellipsis)
        }
    }
}

private fun subtitle(match: MatchManifest): String {
    val parts = ArrayList<String>()
    parts += match.reel?.let { points(it.points) } ?: "No points found"
    if (match.info.title.isNotEmpty()) parts += shortDate(match)
    val players = match.info.players.filter { it.isNotEmpty() }
    if (players.isNotEmpty()) parts += players.joinToString(" · ")
    return parts.joinToString(" · ")
}

/** A match that stopped before its reel: resume, finish or delete it. */
@Composable
private fun InterruptedCard(match: MatchManifest, model: AppModel, requestPermissions: (() -> Unit) -> Unit, onDelete: () -> Unit) {
    val waitingForCourt = match.state == MatchManifest.State.needsCourt
    val waitingFor = match.waiting.takeIf { match.state == MatchManifest.State.failed }
    Row(Modifier.fillMaxWidth().card(14.dp, (if (waitingForCourt || waitingFor != null) Theme.accent else Theme.warning).copy(alpha = 0.10f)),
        verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(16.dp)) {
        MatchThumbnail(match.id, Modifier.size(120.dp, 68.dp).clip(RoundedCornerShape(12.dp)))
        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Text(match.displayTitle, fontWeight = FontWeight.SemiBold, fontSize = 17.sp)
            Text(match.lastError ?: when {
                    waitingForCourt -> "Recorded. Tap the four corners of the court to make the reel."
                    match.parts.isEmpty() -> "Not recorded yet."
                    else -> "Recording stopped unexpectedly. What's recorded is safe."
                },
                fontSize = 13.sp, color = Theme.secondary, maxLines = 2, overflow = TextOverflow.Ellipsis)
        }
        Row(horizontalArrangement = Arrangement.spacedBy(10.dp), verticalAlignment = Alignment.CenterVertically) {
            if (waitingForCourt) {
                PrimaryButton("Tap the court", { model.finish(match) }, icon = Icons.Filled.TouchApp)
            } else if (waitingFor == "signIn" && model.auth.user == null) {
                PrimaryButton("Sign in", { model.showSignIn(forMatch = match.id) })
            } else if (waitingFor == "premium" && !model.entitlement.isPremium) {
                PrimaryButton("Get Premium", { model.showPaywall(forMatch = match.id) }, icon = Icons.Filled.WorkspacePremium)
                SecondaryButton("Try again", { model.finish(match) })
            } else if (waitingFor != null) {
                PrimaryButton("Make the reel", { model.finish(match) })
            } else {
                if (match.state == MatchManifest.State.paused || match.state == MatchManifest.State.calibrated) {
                    PrimaryButton(if (match.parts.isEmpty()) "Record" else "Resume", { requestPermissions { model.resume(match) } }, tint = Theme.record)
                }
                if (match.parts.isNotEmpty()) SecondaryButton("Finish", { model.finish(match) })
            }
            SecondaryButton(null, onDelete, icon = Icons.Filled.Delete, tint = Theme.record)
        }
    }
}
