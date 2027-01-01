// HomeScreen.kt -- the first screen (HomeView.swift's twin): the app's tagline
// and the two ways in, "Start a match" and "My matches"; the gear opens Settings, the account icon the account.
package com.build2launch.anyatennis.screens

import androidx.compose.foundation.clickable
import androidx.compose.foundation.shape.CircleShape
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
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ChevronRight
import androidx.compose.material.icons.outlined.RadioButtonChecked
import androidx.compose.material.icons.filled.PauseCircle
import androidx.compose.material.icons.outlined.Settings
import androidx.compose.material.icons.outlined.AccountCircle
import androidx.compose.material.icons.outlined.VideoLibrary
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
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
    val waitingForAccount = model.matches.count { it.state == MatchManifest.State.failed && it.waiting != null }

    BoxWithConstraints(Modifier.fillMaxSize().safeDrawingPadding()) {
        val height = maxHeight
        Column(
            Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(horizontal = 24.dp, vertical = 16.dp)
                .heightIn(min = height - 32.dp),
            // Top bar at the top, the hero in the middle (weights don't work in a scrolling column).
            verticalArrangement = Arrangement.SpaceBetween,
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f).padding(end = 12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    model.auth.greeting?.let {
                        Text(it, style = Theme.display(24, FontWeight.Bold), maxLines = 1, overflow = TextOverflow.Ellipsis)
                    }
                    Wordmark()
                }
                Row(horizontalArrangement = Arrangement.spacedBy(10.dp), verticalAlignment = Alignment.CenterVertically) {
                    SecondaryButton(if (finished == 0) "My matches" else "My matches · $finished", { model.showMatches() },
                        icon = Icons.Outlined.VideoLibrary)
                    CircleIconButton(Icons.Outlined.Settings, "Settings") { model.showSettings() }
                    if (model.auth.available) CircleIconButton(Icons.Outlined.AccountCircle, "Account") { model.showAccount() }
                }
            }
            Column(Modifier.fillMaxWidth(), horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(28.dp)) {
                Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(16.dp)) {
                    Text("CUT THE DEAD TIME. SEE THE ACTION.", fontSize = 12.sp, fontWeight = FontWeight.Bold,
                        letterSpacing = 1.6.sp, color = Theme.accent, textAlign = TextAlign.Center)
                    Text(buildAnnotatedString {
                        append("Watch your match in minutes, ")
                        withStyle(SpanStyle(color = Theme.accent)) { append("not hours.") }
                    }, style = Theme.display(38, FontWeight.Black), textAlign = TextAlign.Center)
                    Row(Modifier.padding(top = 4.dp), horizontalArrangement = Arrangement.spacedBy(12.dp),
                        verticalAlignment = Alignment.CenterVertically) {
                        PrimaryButton("Start a match", { requestPermissions { model.newMatch() } },
                            icon = Icons.Outlined.RadioButtonChecked, large = true)
                        SecondaryButton("My matches", { model.showMatches() })
                    }
                    PremiumStatusLine(model)
                }
                if (unfinished > 0) InterruptedBanner(unfinished, waitingForCourt, waitingForAccount) { model.showMatches() }
            }
            Spacer(Modifier.size(0.dp))
        }
    }
}

@Composable
private fun InterruptedBanner(count: Int, waitingForCourt: Int, waitingForAccount: Int, onClick: () -> Unit) {
    val allWaiting = waitingForCourt == count
    val allForAccount = waitingForAccount == count
    Row(
        Modifier.fillMaxWidth().clip(Theme.cardShape).clickable(onClick = onClick).card(16.dp, Theme.warning.copy(alpha = 0.12f)),
        verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        Icon(Icons.Filled.PauseCircle, null, tint = Theme.warning, modifier = Modifier.size(28.dp))
        Column(Modifier.weight(1f)) {
            Text(when {
                allForAccount && count == 1 -> "A match is waiting for its reel"
                allForAccount -> "$count matches are waiting for their reels"
                allWaiting && count == 1 -> "A match is waiting for its court"
                allWaiting -> "$count matches are waiting for their court"
                count == 1 -> "A match was interrupted"
                else -> "$count matches need finishing"
            }, fontWeight = FontWeight.SemiBold, fontSize = 17.sp)
            Text(if (allForAccount) "Recorded and saved. Make the reel in My matches."
                 else if (allWaiting) "Tap the four corners in My matches to make the reel."
                 else "What was recorded is safe. Pick it up in My matches.", color = Theme.secondary, fontSize = 15.sp)
        }
        Box { Icon(Icons.Filled.ChevronRight, null, tint = Theme.tertiary) }
    }
}

/** "1 free match available" / "Next free match Feb 3 · Get Premium", for a signed-in member without Premium. */
@Composable
private fun PremiumStatusLine(model: AppModel) {
    val info = model.entitlement.info ?: return
    if (model.auth.user == null || info.active) return
    Row(Modifier.clip(CircleShape).clickable { model.showPaywall() }.padding(horizontal = 12.dp, vertical = 6.dp),
        verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        Text(if (info.freeMatchAvailable) "1 free match available"
             else info.nextFreeAt?.let { "Next free match ${shortDay(it)}" } ?: "No free match left",
            color = Theme.secondary, fontSize = 14.sp)
        Text("· Get Premium", color = Theme.accent, fontSize = 14.sp, fontWeight = FontWeight.SemiBold)
    }
}
