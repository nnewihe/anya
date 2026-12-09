// SignInScreen.kt -- an Anya account is needed to make a reel: Google, Apple, or
// email and password (the same accounts as desktop and iOS).
package com.build2launch.anyatennis.screens

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.build2launch.anyatennis.account.AuthRepo
import com.build2launch.anyatennis.app.AppModel
import kotlinx.coroutines.launch

@Composable
fun SignInScreen(model: AppModel) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    var email by remember { mutableStateOf("") }
    var password by remember { mutableStateOf("") }
    var creating by remember { mutableStateOf(false) }
    var working by remember { mutableStateOf(false) }
    var problem by remember { mutableStateOf<String?>(null) }
    var info by remember { mutableStateOf<String?>(null) }

    fun attempt(block: suspend () -> Unit, after: (() -> Unit)? = null) {
        if (working) return
        working = true; problem = null; info = null
        scope.launch {
            try {
                block()
                if (after != null) after() else model.signedIn()
            } catch (e: AuthRepo.Cancelled) {
            } catch (e: AuthRepo.Failure) {
                problem = e.message
            } catch (e: Throwable) {
                problem = e.message ?: "Sign-in failed."
            } finally {
                working = false
            }
        }
    }

    AccountPage("Sign in", onBack = { model.closeAccountScreen() }) {
        Text(if (model.pendingMatch != null) "Your match is saved. Sign in to make its reel."
             else "Sign in to make reels. The same account works on Anya for iPhone and on your computer.",
            color = Theme.secondary, fontSize = 16.sp)
        Column(Modifier.fillMaxWidth().card(18.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            PrimaryButton("Continue with Google", {
                val activity = context.findActivity() ?: return@PrimaryButton
                attempt({ model.auth.signInWithGoogle(activity) })
            }, Modifier.fillMaxWidth(), enabled = !working)
            PrimaryButton("Continue with Apple", {
                val activity = context.findActivity() ?: return@PrimaryButton
                attempt({ model.auth.signInWithApple(activity) })
            }, Modifier.fillMaxWidth(), tint = androidx.compose.ui.graphics.Color(0xFF3A3A3C), enabled = !working)
        }
        Column(Modifier.fillMaxWidth().card(18.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Text(if (creating) "Create an account with email" else "Sign in with email", fontWeight = FontWeight.SemiBold, fontSize = 17.sp)
            FilledField(email, { email = it }, "Email", Modifier.fillMaxWidth(), keyboardType = KeyboardType.Email)
            FilledField(password, { password = it }, if (creating) "Choose a password (6+ characters)" else "Password",
                Modifier.fillMaxWidth(), password = true)
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                PrimaryButton(if (creating) "Create account" else "Sign in", {
                    attempt({ if (creating) model.auth.createAccount(email, password) else model.auth.signIn(email, password) })
                }, enabled = !working && email.isNotBlank() && password.isNotEmpty())
                SecondaryButton(if (creating) "I have an account" else "New? Create one", { creating = !creating; problem = null })
                if (!creating) SecondaryButton("Forgot?", {
                    if (email.isBlank()) problem = "Type your email first, then tap Forgot."
                    else attempt({ model.auth.sendPasswordReset(email) }) { info = "We've emailed a link to reset your password." }
                }, enabled = !working)
            }
            if (creating) Text("We'll email you a link to confirm your address.", color = Theme.tertiary, fontSize = 13.sp)
        }
        problem?.let { Text(it, color = Theme.record, fontSize = 15.sp) }
        info?.let { Text(it, color = Theme.done, fontSize = 15.sp) }
        Text("By continuing you agree to the Terms and the Privacy Policy.", color = Theme.tertiary, fontSize = 13.sp)
        Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            SecondaryButton("Terms", { context.openUrl(TERMS_URL) })
            SecondaryButton("Privacy", { context.openUrl(PRIVACY_URL) })
        }
    }
}
