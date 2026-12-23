// PaywallScreen.kt -- Anya Premium through Google Play: the two base plans with
// Play's own prices, the 14-day trial when Play offers it to this account, the
// auto-renew terms, Terms and Privacy, and Restore. Hidden behind "You have
// Premium" when the account is already entitled from any source (no double
// billing). Gifts are web-only and never mentioned here.
package com.build2launch.anyatennis.screens

import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.WorkspacePremium
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.build2launch.anyatennis.account.BillingRepo
import com.build2launch.anyatennis.app.AppModel
import kotlinx.coroutines.launch

@Composable
fun PaywallScreen(model: AppModel) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val info = model.entitlement.info
    val billing = model.billing
    LaunchedEffect(model.auth.uid) { if (billing.plans.isEmpty()) billing.loadPlans() }

    AccountPage("Anya Premium", onBack = { model.closeAccountScreen() }) {
        if (model.pendingMatch != null) {
            Text("Your match is saved. " + (if (info?.trialUsed == false) "Start your free trial to get the reel." else "Get Premium to make the reel."),
                fontSize = 18.sp, fontWeight = FontWeight.SemiBold)
        }
        Column(Modifier.fillMaxWidth().card(18.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Benefit("A highlight reel of every match, as many as you play")
            Benefit("All the analysis on your phone: your video stays with you")
            Benefit("The same Premium on Anya for iPhone and on your computer")
            if (info != null && !info.active) {
                Text(if (info.freeMatchAvailable) "Without Premium: 1 free match every 60 days. Yours is available."
                     else "Without Premium: 1 free match every 60 days." + (info.nextFreeAt?.let { " Your next one is ${shortDay(it)}." } ?: ""),
                    color = Theme.secondary, fontSize = 14.sp)
            }
        }

        when {
            model.auth.user == null -> {
                Text("Sign in first, so Premium belongs to your Anya account on every device.", color = Theme.secondary, fontSize = 15.sp)
                PrimaryButton("Sign in", { model.signInThenPaywall() }, large = true)
            }
            info?.active == true -> Entitled(model)
            billing.plans.isEmpty() && billing.plansProblem != null -> {
                Text(billing.plansProblem!!, color = Theme.warning, fontSize = 15.sp)
                PrimaryButton("Try again", { scope.launch { billing.loadPlans() } })
            }
            billing.plans.isEmpty() -> Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                CircularProgressIndicator(Modifier.size(20.dp), strokeWidth = 2.dp)
                Text("Loading prices from Google Play…", color = Theme.secondary)
            }
            else -> Plans(model, billing.plans)
        }

        billing.message?.let { Text(it, fontSize = 15.sp, color = Theme.warning) }
        if (model.auth.user != null && info?.active != true) {
            SecondaryButton("Restore purchases", { billing.message = null; scope.launch { billing.restore(userStarted = true) } },
                enabled = !billing.busy)
        }
        Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            SecondaryButton("Terms of Use", { context.openUrl(TERMS_URL) })
            SecondaryButton("Privacy Policy", { context.openUrl(PRIVACY_URL) })
        }
    }
}

@Composable
private fun Benefit(text: String) {
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
        Icon(Icons.Filled.CheckCircle, null, tint = Theme.done, modifier = Modifier.size(20.dp))
        Text(text, fontSize = 16.sp)
    }
}

@Composable
private fun Plans(model: AppModel, plans: List<BillingRepo.Plan>) {
    val context = LocalContext.current
    var chosen by remember(plans) { mutableStateOf(plans.first()) }
    plans.forEach { plan ->
        val selected = plan == chosen
        Column(
            Modifier.fillMaxWidth().clip(Theme.cardShape).clickable { chosen = plan }
                .border(2.dp, if (selected) Theme.accent else Theme.stroke, Theme.cardShape).card(16.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(if (plan.period == "year") "Annual" else "Monthly", fontWeight = FontWeight.Bold, fontSize = 18.sp,
                    modifier = Modifier.weight(1f))
                Text("${plan.price} / ${plan.period}", fontWeight = FontWeight.SemiBold, fontSize = 18.sp)
            }
            Text(terms(plan), color = Theme.secondary, fontSize = 14.sp)
        }
    }
    PrimaryButton(if (chosen.trialDays > 0) "Start ${chosen.trialDays}-day free trial" else "Subscribe for ${chosen.price} / ${chosen.period}",
        { context.findActivity()?.let { model.billing.message = null; model.billing.buy(it, chosen) } },
        Modifier.fillMaxWidth(), large = true, enabled = !model.billing.busy)
    Text(
        (if (chosen.trialDays > 0) "Free for ${chosen.trialDays} days, then ${chosen.price} per ${chosen.period}. Cancel before the trial ends and you won't be charged. "
         else "") +
        "The subscription renews automatically at ${chosen.price} per ${chosen.period} until you cancel. " +
        "Cancel any time in Google Play → Payments & subscriptions, at least 24 hours before it renews. Payment is charged to your Google Play account.",
        color = Theme.tertiary, fontSize = 13.sp,
    )
}

private fun terms(plan: BillingRepo.Plan): String =
    if (plan.trialDays > 0) "${plan.trialDays} days free, then ${plan.price} per ${plan.period}. Renews automatically."
    else "${plan.price} per ${plan.period}. Renews automatically."

@Composable
private fun Entitled(model: AppModel) {
    val context = LocalContext.current
    val info = model.entitlement.info ?: return
    Column(Modifier.fillMaxWidth().card(18.dp, Theme.done.copy(alpha = 0.10f)), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            Icon(Icons.Filled.WorkspacePremium, null, tint = Theme.done, modifier = Modifier.size(24.dp))
            Text("You have Anya Premium", fontWeight = FontWeight.Bold, fontSize = 18.sp)
        }
        info.billedThrough?.let { Text("Your Premium is billed through $it.", color = Theme.secondary, fontSize = 15.sp) }
        info.manageUrl?.let { url -> SecondaryButton("Manage subscription", { context.openUrl(url) }, Modifier.padding(top = 4.dp)) }
    }
}
