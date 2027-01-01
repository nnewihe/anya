// AccountSection.kt -- the top of Settings: who is signed in, log out, and delete
// the account (Play's data-deletion policy). Deleting is final, so the dialog says
// what goes and what stays, and its button waits for DELETE to be typed.
package com.build2launch.anyatennis.screens

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.Logout
import androidx.compose.material.icons.filled.DeleteForever
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.DialogProperties
import com.build2launch.anyatennis.account.BillingRepo
import com.build2launch.anyatennis.app.AppModel

private const val CONFIRM_WORD = "DELETE"

@Composable
fun AccountSection(model: AppModel) {
    val user = model.auth.user
    var confirming by remember { mutableStateOf(false) }
    val deletion = model.deletion

    SectionLabel("Account")
    if (user == null) {
        Text("Sign in to make reels and to use Premium on all your devices.", color = Theme.secondary, fontSize = 15.sp)
        PrimaryButton("Sign in", { model.showSignIn() })
    } else {
        Column(Modifier.fillMaxWidth().card(16.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Text(model.auth.name ?: user.email ?: "Your Anya account", fontSize = 18.sp, fontWeight = FontWeight.SemiBold)
            if (model.auth.name != null) user.email?.let { Text(it, color = Theme.secondary, fontSize = 15.sp) }
        }
        val deleting = deletion == AppModel.Deletion.Working
        ActionRow("Log out", Icons.AutoMirrored.Filled.Logout, { model.signOut() }, tint = Color.White, enabled = !deleting)
        ActionRow(if (deleting) "Deleting…" else "Delete account", Icons.Filled.DeleteForever, { confirming = true },
            tint = Theme.record, enabled = !deleting)
        (deletion as? AppModel.Deletion.Failed)?.let {
            Text("Your account was not deleted. ${it.why}", color = Theme.warning, fontSize = 15.sp)
        }
        Text("Your matches and reels stay on this phone either way.", color = Theme.tertiary, fontSize = 13.sp)
    }

    if (confirming) DeleteAccountDialog(onKeep = { confirming = false }) {
        confirming = false
        model.deleteAccount()
    }
}

@Composable
private fun DeleteAccountDialog(onKeep: () -> Unit, onDelete: () -> Unit) {
    var typed by remember { mutableStateOf("") }
    val confirmed = typed.trim().equals(CONFIRM_WORD, ignoreCase = true)
    AlertDialog(
        onDismissRequest = onKeep,
        title = { Text("Delete your account?") },
        text = {
            // Scrolls: in landscape the keyboard leaves room for only a few lines.
            Column(Modifier.verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Text("This is final and can't be undone.", fontWeight = FontWeight.Bold)
                Text("Your account, Premium and match count are deleted from our server. " +
                    "Your matches and reels stay on this phone. A Google Play or App Store subscription is not " +
                    "cancelled by this: cancel it in the store so you aren't charged again.")
                Text("Are you sure you want to delete your account? Type $CONFIRM_WORD to confirm.", fontWeight = FontWeight.Bold)
                FilledField(typed, { typed = it }, CONFIRM_WORD, Modifier.fillMaxWidth())
            }
        },
        confirmButton = { TextButton(onClick = onDelete, enabled = confirmed) {
            Text("Delete forever", color = if (confirmed) Theme.record else Theme.tertiary)
        } },
        dismissButton = { TextButton(onClick = onKeep) { Text("Keep my account", fontWeight = FontWeight.Bold) } },
        containerColor = Theme.cardRaised,
        // Wider than the default, so all of it fits in landscape.
        properties = DialogProperties(usePlatformDefaultWidth = false),
    )
}

/** After a deletion, over whatever screen is up. */
@Composable
fun AccountDeletedDialog(model: AppModel) {
    val done = model.deletion as? AppModel.Deletion.Done ?: return
    val context = LocalContext.current
    AlertDialog(
        onDismissRequest = { model.deletionSeen() },
        title = { Text("Account deleted") },
        text = { Text(if (done.storeSubscription) "Your store subscription is still active. Cancel it in Google Play (or the App Store, if you subscribed on an iPhone) so you aren't charged again."
                      else "Your Anya account has been deleted.") },
        confirmButton = { TextButton(onClick = { model.deletionSeen() }) { Text("OK") } },
        dismissButton = if (done.storeSubscription) ({ TextButton(onClick = {
            context.openUrl(BillingRepo.manageUrl(context.packageName))
        }) { Text("Open Google Play") } }) else null,
        containerColor = Theme.cardRaised,
    )
}
