// HomeScreen.kt -- the first screen (HomeView.swift's twin): the app's tagline
// and the two ways in, "Start a match" and "My matches".
package com.build2launch.anyatennis.screens

import androidx.compose.foundation.Image
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.systemBarsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ChevronRight
import androidx.compose.material.icons.filled.FiberManualRecord
import androidx.compose.material.icons.filled.PauseCircle
import androidx.compose.material.icons.outlined.VideoLibrary
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.build2launch.anyatennis.R
import com.build2launch.anyatennis.app.AppModel
import com.build2launch.anyatennis.storage.MatchManifest

val UNFINISHED = setOf(MatchManifest.State.calibrated, MatchManifest.State.paused, MatchManifest.State.recording,
    MatchManifest.State.needsCourt, MatchManifest.State.failed, MatchManifest.State.finishing)

@Composable
fun HomeScreen(model: AppModel, requestPermissions: (() -> Unit) -> Unit) {
    LaunchedEffect(Unit) { model.refresh() }
    val finished = model.matches.count { it.state == MatchManifest.State.finished }
    val unfinished = model.matches.count { it.state in UNFINISHED }
    val waitingForCourt = model.matches.count { it.state == MatchManifest.State.needsCourt }

    BoxWithConstraints(Modifier.fillMaxSize().systemBarsPadding()) {
        val height = maxHeight
        // 270 dp as on iOS, smaller on short screens so the top bar and the banner still fit.
        val posterHeight = minOf(270.dp, height * 0.5f)
        Column(
            Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(horizontal = 24.dp, vertical = 16.dp)
                .heightIn(min = height - 32.dp),
            // Top bar at the top, the hero in the middle (weights don't work in a scrolling column).
            verticalArrangement = Arrangement.SpaceBetween,
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Wordmark()
                Spacer(Modifier.weight(1f))
                SecondaryButton(if (finished == 0) "My matches" else "My matches · $finished", { model.showMatches() },
                    icon = Icons.Outlined.VideoLibrary)
            }
            Column(verticalArrangement = Arrangement.spacedBy(28.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(28.dp)) {
                Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(16.dp)) {
                    Text("CUT THE DEAD TIME. SEE THE ACTION.", fontSize = 12.sp, fontWeight = FontWeight.Bold,
                        letterSpacing = 1.6.sp, color = Theme.accent)
                    Text(buildAnnotatedString {
                        append("Watch your match in minutes, ")
                        withStyle(SpanStyle(color = Theme.accent)) { append("not hours.") }
                    }, style = Theme.display(38, FontWeight.Black))
                    Row(Modifier.padding(top = 4.dp), horizontalArrangement = Arrangement.spacedBy(12.dp),
                        verticalAlignment = Alignment.CenterVertically) {
                        PrimaryButton("Start a match", { requestPermissions { model.newMatch() } },
                            icon = Icons.Filled.FiberManualRecord, large = true)
                        SecondaryButton("My matches", { model.showMatches() })
                    }
                }
                // The anyatennis.com poster, at its 2:3.
                Image(painterResource(R.drawable.poster), null, contentScale = ContentScale.Crop,
                    modifier = Modifier.size(posterHeight * 2 / 3, posterHeight).clip(Theme.cardShape).border(1.dp, Theme.stroke, Theme.cardShape))
            }
            if (unfinished > 0) InterruptedBanner(unfinished, waitingForCourt) { model.showMatches() }
            }
            Spacer(Modifier.size(0.dp))
        }
    }
}

@Composable
private fun InterruptedBanner(count: Int, waitingForCourt: Int, onClick: () -> Unit) {
    val allWaiting = waitingForCourt == count
    Row(
        Modifier.fillMaxWidth().clip(Theme.cardShape).clickable(onClick = onClick).card(16.dp, Theme.warning.copy(alpha = 0.12f)),
        verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        Icon(Icons.Filled.PauseCircle, null, tint = Theme.warning, modifier = Modifier.size(28.dp))
        Column(Modifier.weight(1f)) {
            Text(when {
                allWaiting && count == 1 -> "A match is waiting for its court"
                allWaiting -> "$count matches are waiting for their court"
                count == 1 -> "A match was interrupted"
                else -> "$count matches need finishing"
            }, fontWeight = FontWeight.SemiBold, fontSize = 17.sp)
            Text(if (allWaiting) "Tap the four corners in My matches to make the reel."
                 else "What was recorded is safe. Pick it up in My matches.", color = Theme.secondary, fontSize = 15.sp)
        }
        Box { Icon(Icons.Filled.ChevronRight, null, tint = Theme.tertiary) }
    }
}
