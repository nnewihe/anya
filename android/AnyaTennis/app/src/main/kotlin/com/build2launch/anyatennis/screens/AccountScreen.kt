// AccountScreen.kt -- the account icon on home: who is signed in, their plan and where
// it is billed (with the store's manage link), a password for signing into
// desktop, sign out, and delete the account (Play's data-deletion policy).
package com.build2launch.anyatennis.screens

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.size
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.Logout
import androidx.compose.material.icons.filled.Computer
import androidx.compose.material.icons.filled.DeleteForever
import androidx.compose.material.icons.automirrored.filled.OpenInNew
import androidx.compose.material.icons.filled.WorkspacePremium
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.build2launch.anyatennis.account.AuthRepo
import com.build2launch.anyatennis.account.BillingRepo
import com.build2launch.anyatennis.app.AppModel
import kotlinx.coroutines.launch

@Composable
fun AccountScreen(model: AppModel) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val user = model.auth.user
    val info = model.entitlement.info
    var settingPassword by remember { mutableStateOf(false) }
    var confirmingDelete by remember { mutableStateOf(false) }
    var deleting by remember { mutableStateOf(false) }
    var message by remember { mutableStateOf<String?>(null) }
    var afterDelete by remember { mutableStateOf<Boolean?>(null) }
    LaunchedEffect(user?.uid) { if (user != null) model.entitlement.refresh() }

    AccountPage("Account", onBack = { model.closeAccountScreen() }) {
        if (user == null) {
            Text("Sign in to make reels and to use Premium on all your devices.", color = Theme.secondary, fontSize = 16.sp)
            PrimaryButton("Sign in", { model.showSignIn() }, large = true)
            return@AccountPage
        }
        Column(Modifier.fillMaxWidth().card(18.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            SectionLabel("Signed in as")
            Text(user.email ?: "Your Anya account", fontSize = 18.sp, fontWeight = FontWeight.SemiBold)
            if (model.auth.needsEmailVerification) {
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    Text("Email not confirmed yet.", color = Theme.warning, fontSize = 14.sp)
                    SecondaryButton("Resend link", { scope.launch {
                        message = runCatching { model.auth.resendVerification(); "Sent. Check your inbox." }.getOrElse { it.message }
                    } })
                }
            }
        }

        // ── the plan ──
        Column(Modifier.fillMaxWidth().card(18.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            SectionLabel("Plan")
            when {
                info == null -> Text(if (model.entitlement.offline) "Offline: connect to see your plan." else "Loading…", color = Theme.secondary)
                info.active -> {
                    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                        Icon(Icons.Filled.WorkspacePremium, null, tint = Theme.done, modifier = Modifier.size(22.dp))
                        Text(when (info.plan) { "a", "annual" -> "Anya Premium · annual"; "m", "monthly" -> "Anya Premium · monthly"; else -> "Anya Premium" },
                            fontSize = 18.sp, fontWeight = FontWeight.SemiBold)
                    }
                    if (info.status == "trialing") Text("Free trial", color = Theme.done, fontSize = 15.sp)
                    (info.currentPeriodEnd ?: info.until)?.let { end ->
                        Text((if (info.cancelAtPeriodEnd) "Ends " else if (info.source in setOf("google", "apple", "stripe")) "Renews " else "Until ") + shortDay(end),
                            color = Theme.secondary, fontSize = 15.sp)
                    }
                    info.billedThrough?.let { Text("Billed through $it.", color = Theme.secondary, fontSize = 15.sp) }
                    info.manageUrl?.let { url -> ActionRow("Manage subscription", Icons.AutoMirrored.Filled.OpenInNew, { context.openUrl(url) }) }
                }
                else -> {
                    Text("Free", fontSize = 18.sp, fontWeight = FontWeight.SemiBold)
                    Text(if (info.freeMatchAvailable) "1 free match available (1 every 60 days)."
                         else info.nextFreeAt?.let { "Next free match ${shortDay(it)}." } ?: "Your free match is used.",
                        color = Theme.secondary, fontSize = 15.sp)
                    PrimaryButton("Get Premium", { model.showPaywall() }, icon = Icons.Filled.WorkspacePremium)
                }
            }
        }

        // ── use on a computer ──
        Column(Modifier.fillMaxWidth().card(18.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            SectionLabel("Use on a computer")
            if (model.auth.hasPassword) {
                Text("Sign into Anya on your computer with ${user.email} and your password.", color = Theme.secondary, fontSize = 15.sp)
            } else {
                Text("Anya for desktop signs in with email and a password. Set one for ${user.email ?: "this account"}.",
                    color = Theme.secondary, fontSize = 15.sp)
                ActionRow("Set a password", Icons.Filled.Computer, { settingPassword = true }, enabled = user.email != null)
            }
        }

        message?.let { Text(it, color = Theme.warning, fontSize = 15.sp) }
        ActionRow("Sign out", Icons.AutoMirrored.Filled.Logout, { model.signOut() }, tint = androidx.compose.ui.graphics.Color.White)
        ActionRow(if (deleting) "Deleting…" else "Delete account", Icons.Filled.DeleteForever, { confirmingDelete = true },
            tint = Theme.record, enabled = !deleting)
        Text("Your matches and reels stay on this phone either way.", color = Theme.tertiary, fontSize = 13.sp)
    }

    if (settingPassword) SetPasswordDialog(model.auth) { done ->
        settingPassword = false
        if (done) message = "Password set. Sign into Anya on your computer with ${model.auth.email}."
    }
    if (confirmingDelete) AlertDialog(
        onDismissRequest = { confirmingDelete = false },
        title = { Text("Delete your Anya account?") },
        text = { Text("Your account, Premium and match count are deleted from our server, and this can't be undone. " +
            "A Google Play subscription is not cancelled by this: cancel it in Google Play so you aren't charged again.") },
        confirmButton = { TextButton(onClick = {
            confirmingDelete = false
            deleting = true
            scope.launch {
                try {
                    afterDelete = model.deleteAccount()
                } catch (e: Throwable) {
                    message = "Couldn't delete the account: ${e.message ?: "try again"}. You can also delete it at $DELETE_ACCOUNT_URL"
                } finally {
                    deleting = false
                }
            }
        }) { Text("Delete account", color = Theme.record) } },
        dismissButton = { TextButton(onClick = { confirmingDelete = false }) { Text("Cancel") } },
        containerColor = Theme.cardRaised,
    )
    afterDelete?.let { store ->
        AlertDialog(
            onDismissRequest = { afterDelete = null; model.signOut() },
            title = { Text("Account deleted") },
            text = { Text(if (store) "Your store subscription is still active. Cancel it in Google Play (or the App Store, if you subscribed on an iPhone) so you aren't charged again."
                          else "Your Anya account has been deleted.") },
            confirmButton = { TextButton(onClick = { afterDelete = null; model.signOut() }) { Text("OK") } },
            dismissButton = if (store) ({ TextButton(onClick = {
                context.openUrl(BillingRepo.manageUrl(context.packageName))
            }) { Text("Open Google Play") } }) else null,
            containerColor = Theme.cardRaised,
        )
    }
}

@Composable
private fun SetPasswordDialog(auth: AuthRepo, onDone: (Boolean) -> Unit) {
    val scope = rememberCoroutineScope()
    var password by remember { mutableStateOf("") }
    var again by remember { mutableStateOf("") }
    var problem by remember { mutableStateOf<String?>(null) }
    var working by remember { mutableStateOf(false) }
    AlertDialog(
        onDismissRequest = { if (!working) onDone(false) },
        title = { Text("Set a password") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Text("For signing into Anya on a computer as ${auth.email}.", color = Theme.secondary, fontSize = 14.sp)
                FilledField(password, { password = it }, "Password (6+ characters)", Modifier.fillMaxWidth(), password = true)
                FilledField(again, { again = it }, "Password again", Modifier.fillMaxWidth(), password = true)
                problem?.let { Text(it, color = Theme.record, fontSize = 14.sp) }
            }
        },
        confirmButton = { TextButton(enabled = !working && password.isNotEmpty(), onClick = {
            if (password != again) { problem = "The passwords don't match."; return@TextButton }
            working = true
            scope.launch {
                try { auth.linkPassword(password); onDone(true) }
                catch (e: Throwable) { problem = e.message ?: "Couldn't set the password." }
                finally { working = false }
            }
        }) { Text("Set password") } },
        dismissButton = { TextButton(onClick = { onDone(false) }, enabled = !working) { Text("Cancel") } },
        containerColor = Theme.cardRaised,
    )
}
