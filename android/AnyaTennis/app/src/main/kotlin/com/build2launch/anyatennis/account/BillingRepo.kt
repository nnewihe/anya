// BillingRepo.kt -- Google Play Billing for the one subscription, `premium`,
// with base plans `monthly` and `annual` and the offer `trial-14d` (Play only
// returns it to accounts that never had the subscription).
//
// The app never acknowledges. Every PURCHASED token goes to the server's
// verifyPlayPurchase, which checks it with the Play Developer API, links it to
// this uid, grants Premium and acknowledges it (Play refunds anything left
// unacknowledged for 3 days). Purchases are queried again on every resume, so
// a purchase whose verify call was lost (killed app, no signal) is retried.
package com.build2launch.anyatennis.account

import android.app.Activity
import android.content.Context
import android.util.Log
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import com.android.billingclient.api.BillingClient
import com.android.billingclient.api.BillingClientStateListener
import com.android.billingclient.api.BillingFlowParams
import com.android.billingclient.api.BillingResult
import com.android.billingclient.api.PendingPurchasesParams
import com.android.billingclient.api.ProductDetails
import com.android.billingclient.api.Purchase
import com.android.billingclient.api.QueryProductDetailsParams
import com.android.billingclient.api.QueryPurchasesParams
import com.android.billingclient.api.queryProductDetails
import com.android.billingclient.api.queryPurchasesAsync
import com.google.firebase.functions.FirebaseFunctionsException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withTimeoutOrNull

class BillingRepo(
    context: Context,
    private val auth: AuthRepo,
    private val entitlement: EntitlementRepo,
    private val scope: CoroutineScope,
) {
    /** One base plan as Play offers it to this account. */
    data class Plan(
        val basePlanId: String,            // monthly | annual
        val offerToken: String,
        val price: String,                 // "$39.99", the recurring price
        val period: String,                // "year" | "month"
        val trialDays: Int,                // 14 when trial-14d applies to this account, else 0
        val details: ProductDetails,
    )

    var plans by mutableStateOf<List<Plan>>(emptyList())
        private set
    /** Why the plans couldn't be loaded (Play unreachable, no Google account, product missing); null while loading or loaded. */
    var plansProblem by mutableStateOf<String?>(null)
        private set
    var busy by mutableStateOf(false)
        private set
    /** Something to tell the user after a purchase (success, pending, or a problem). */
    var message by mutableStateOf<String?>(null)
    /** Bumped when a purchase made this account Premium, for the model to carry on a waiting match. */
    var granted by mutableStateOf(0)
        private set

    private val prefs = context.getSharedPreferences("anya.billing", Context.MODE_PRIVATE)
    private val verifying = Mutex()
    private var connected: CompletableDeferred<Boolean>? = null

    private val client: BillingClient = BillingClient.newBuilder(context.applicationContext)
        .setListener { result, purchases -> scope.launch { onPurchasesUpdated(result, purchases) } }
        .enablePendingPurchases(PendingPurchasesParams.newBuilder().enableOneTimeProducts().build())
        .enableAutoServiceReconnection()
        .build()

    private suspend fun ready(): Boolean {
        if (client.isReady) return true
        val waiting = connected?.takeIf { it.isActive } ?: CompletableDeferred<Boolean>().also { deferred ->
            connected = deferred
            client.startConnection(object : BillingClientStateListener {
                override fun onBillingSetupFinished(result: BillingResult) {
                    deferred.complete(result.responseCode == BillingClient.BillingResponseCode.OK)
                }
                override fun onBillingServiceDisconnected() { deferred.complete(false) }
            })
        }
        return withTimeoutOrNull(15_000) { waiting.await() } ?: false
    }

    /** The plans and prices for the paywall. */
    suspend fun loadPlans() {
        plansProblem = null
        if (!auth.available) { plansProblem = "Purchases aren't set up in this build."; return }
        if (!ready()) { plansProblem = UNREACHABLE; return }
        val params = QueryProductDetailsParams.newBuilder().setProductList(listOf(
            QueryProductDetailsParams.Product.newBuilder().setProductId(PRODUCT_ID).setProductType(BillingClient.ProductType.SUBS).build(),
        )).build()
        val result = client.queryProductDetails(params)
        if (result.billingResult.responseCode != BillingClient.BillingResponseCode.OK) {
            Log.w(TAG, "product details: ${result.billingResult.debugMessage}")
            plansProblem = UNREACHABLE
            return
        }
        val details = result.productDetailsList?.firstOrNull { it.productId == PRODUCT_ID }
        val loaded = details?.let { plansFrom(it) }.orEmpty()
        if (loaded.isEmpty()) {
            Log.w(TAG, "product details: no $PRODUCT_ID plans for this account")
            plansProblem = "Anya Premium isn't available from Google Play on this phone right now."
            return
        }
        plans = loaded
    }

    private fun plansFrom(details: ProductDetails): List<Plan> {
        val offers = details.subscriptionOfferDetails.orEmpty()
        return listOf(ANNUAL, MONTHLY).mapNotNull { basePlan ->
            val mine = offers.filter { it.basePlanId == basePlan }
            // The trial when Play offers it to this account, otherwise the plain base plan.
            val offer = mine.firstOrNull { it.offerId == TRIAL_OFFER } ?: mine.firstOrNull { it.offerId == null } ?: return@mapNotNull null
            val phases = offer.pricingPhases.pricingPhaseList
            val recurring = phases.lastOrNull() ?: return@mapNotNull null
            val free = phases.firstOrNull { it.priceAmountMicros == 0L }
            Plan(basePlan, offer.offerToken, recurring.formattedPrice,
                if (recurring.billingPeriod.endsWith("Y")) "year" else "month",
                free?.let { days(it.billingPeriod) } ?: 0, details)
        }
    }

    /** Open Play's purchase sheet. The result arrives in onPurchasesUpdated. */
    fun buy(activity: Activity, plan: Plan) {
        val uid = auth.uid ?: run { message = "Sign in first."; return }
        if (entitlement.isPremium) { message = "You already have Premium."; return }
        prefs.edit().putString(KEY_BASE_PLAN, plan.basePlanId).apply()
        val params = BillingFlowParams.newBuilder()
            .setProductDetailsParamsList(listOf(
                BillingFlowParams.ProductDetailsParams.newBuilder().setProductDetails(plan.details).setOfferToken(plan.offerToken).build()))
            .setObfuscatedAccountId(EntitlementRules.obfuscatedAccountId(uid))
            .build()
        val result = client.launchBillingFlow(activity, params)
        if (result.responseCode != BillingClient.BillingResponseCode.OK) {
            message = "Google Play couldn't start the purchase (${result.debugMessage.ifEmpty { "code ${result.responseCode}" }})."
        }
    }

    private suspend fun onPurchasesUpdated(result: BillingResult, purchases: List<Purchase>?) {
        when (result.responseCode) {
            BillingClient.BillingResponseCode.OK -> purchases.orEmpty().forEach { verify(it, userStarted = true) }
            BillingClient.BillingResponseCode.USER_CANCELED -> {}
            BillingClient.BillingResponseCode.ITEM_ALREADY_OWNED -> {
                message = "This Google account already has Anya Premium. Restoring it…"
                restore(userStarted = true)
            }
            else -> message = "The purchase didn't go through (${result.debugMessage.ifEmpty { "code ${result.responseCode}" }})."
        }
    }

    /** Resume and "Restore purchases": hand any unacknowledged subscription to the server. */
    suspend fun restore(userStarted: Boolean = false) {
        if (!auth.available || auth.uid == null || !ready()) {
            if (userStarted) message = "Google Play isn't reachable right now."
            return
        }
        // With auto-reconnection, isReady stays true while Play is unreachable, and this
        // query then never answers (seen on the emulator with no Google account): time it out.
        val result = withTimeoutOrNull(20_000) {
            client.queryPurchasesAsync(QueryPurchasesParams.newBuilder().setProductType(BillingClient.ProductType.SUBS).build())
        }
        if (result == null || result.billingResult.responseCode != BillingClient.BillingResponseCode.OK) {
            Log.w(TAG, "purchases: ${result?.billingResult?.debugMessage ?: "no answer from Google Play"}")
            if (userStarted) message = "Google Play isn't reachable right now."
            return
        }
        val mine = result.purchasesList.filter { PRODUCT_ID in it.products }
        // Acknowledged means the server has already verified it; refreshing picks up any change.
        val toVerify = mine.filter { userStarted || !it.isAcknowledged }
        toVerify.forEach { verify(it, userStarted) }
        if (userStarted && mine.isEmpty()) message = "No Anya Premium subscription on this Google account."
    }

    private suspend fun verify(purchase: Purchase, userStarted: Boolean) {
        if (PRODUCT_ID !in purchase.products) return
        if (purchase.purchaseState == Purchase.PurchaseState.PENDING) {
            if (userStarted) message = "Your payment is pending. Premium starts as soon as Google Play confirms it."
            return
        }
        if (purchase.purchaseState != Purchase.PurchaseState.PURCHASED) return
        val uid = auth.uid ?: return
        // Bought for another Anya account on this phone: leave it to that account, unless asked.
        val owner = purchase.accountIdentifiers?.obfuscatedAccountId
        if (!userStarted && owner != null && owner != EntitlementRules.obfuscatedAccountId(uid)) return
        verifying.withLock {
            busy = true
            try {
                entitlement.call("verifyPlayPurchase", mapOf(
                    "purchaseToken" to purchase.purchaseToken,
                    "productId" to PRODUCT_ID,
                    "basePlanId" to (prefs.getString(KEY_BASE_PLAN, null) ?: ""),
                ))
                entitlement.refresh(forceToken = true)
                if (entitlement.isPremium) {
                    granted += 1
                    if (userStarted) message = "Welcome to Anya Premium."
                }
            } catch (e: Throwable) {
                Log.w(TAG, "verifyPlayPurchase failed", e)
                message = when {
                    e is FirebaseFunctionsException && e.code == FirebaseFunctionsException.Code.ALREADY_EXISTS -> {
                        val masked = (e.details as? Map<*, *>)?.get("maskedEmail") as? String
                        "This Google Play subscription belongs to another Anya account" + (masked?.let { " ($it)" } ?: "") +
                            ". Sign in with that account to use it."
                    }
                    EntitlementRepo.isNetwork(e) -> "Purchase received. Premium will switch on when you're back online."
                    else -> "We couldn't confirm your purchase yet. It will be retried; nothing was charged twice."
                }.takeIf { userStarted || it.startsWith("This Google Play") }
            } finally {
                busy = false
            }
        }
    }

    companion object {
        private const val TAG = "AnyaBilling"
        private const val UNREACHABLE = "Couldn't reach Google Play. Check you're signed into the Play Store and online, then try again."
        const val PRODUCT_ID = "premium"
        const val MONTHLY = "monthly"
        const val ANNUAL = "annual"
        const val TRIAL_OFFER = "trial-14d"
        private const val KEY_BASE_PLAN = "basePlan"

        /** Play's ISO-8601 period ("P14D", "P2W", "P1M") in days. */
        fun days(period: String): Int {
            val match = Regex("""P(\d+)([DWMY])""").matchEntire(period) ?: return 0
            val n = match.groupValues[1].toInt()
            return when (match.groupValues[2]) { "D" -> n; "W" -> 7 * n; "M" -> 30 * n; else -> 365 * n }
        }

        /** Play's subscription centre for `premium` (also what the server's manageUrl points to). */
        fun manageUrl(packageName: String) =
            "https://play.google.com/store/account/subscriptions?sku=$PRODUCT_ID&package=$packageName"
    }
}
