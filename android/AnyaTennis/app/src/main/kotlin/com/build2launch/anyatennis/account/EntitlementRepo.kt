// EntitlementRepo.kt -- what the signed-in user may do: getEntitlement() for the
// screens, claimMatch() at the moment a reel is made, and the offline grace
// (EntitlementRules.evaluate, desktop's rules) when the server can't be reached.
// The server decides; the app only remembers the last ID token so that an
// entitled user can finish a match on a court with no signal.
package com.build2launch.anyatennis.account

import android.content.Context
import android.util.Log
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import com.google.firebase.FirebaseNetworkException
import com.google.firebase.functions.FirebaseFunctions
import com.google.firebase.functions.FirebaseFunctionsException
import kotlinx.coroutines.tasks.await
import java.io.IOException

class EntitlementRepo(context: Context, private val auth: AuthRepo) {
    private val prefs = context.getSharedPreferences("anya.entitlement", Context.MODE_PRIVATE)
    private val functions: FirebaseFunctions? = if (auth.available) FirebaseFunctions.getInstance(REGION) else null

    /** The last getEntitlement() answer for the signed-in user (null until fetched, or signed out). */
    var info by mutableStateOf<EntitlementRules.Info?>(null)
        private set
    /** True while the last refresh failed for lack of a connection. */
    var offline by mutableStateOf(false)
        private set

    /** What the gate decided for one match. */
    sealed class Gate {
        /** Make the reel. `kind`: unlimited | free | grace | unconfigured. */
        data class Proceed(val kind: String) : Gate()
        object NeedsSignIn : Gate()
        /** An email/password account whose address isn't confirmed: the server won't count a free match for it. */
        object NeedsEmailVerification : Gate()
        data class Refused(val nextFreeAt: Long?) : Gate()
        /** A free user with no connection: the claim needs one network call. */
        object Offline : Gate()
        data class Failed(val message: String) : Gate()
    }

    /** May match `matchId` be made into a reel? Called once, right before finishing. */
    suspend fun gate(matchId: String): Gate {
        if (!auth.available) return Gate.Proceed("unconfigured")
        val uid = auth.uid ?: return Gate.NeedsSignIn
        // The link may have been tapped since sign-in: the token says so only once refreshed.
        auth.reloadIfUnverified()
        return try {
            val result = call("claimMatch", mapOf("matchId" to matchId, "platform" to "android"))
            rememberToken(uid, online = true)
            when (val claim = EntitlementRules.parseClaim(result)) {
                is EntitlementRules.Claim.Ok -> {
                    if (claim.kind == "free") info = info?.copy(freeMatchAvailable = false, nextFreeAt = claim.nextFreeAt)
                    Gate.Proceed(claim.kind)
                }
                is EntitlementRules.Claim.Refused -> {
                    info = info?.copy(freeMatchAvailable = false, nextFreeAt = claim.nextFreeAt ?: info?.nextFreeAt)
                    Gate.Refused(claim.nextFreeAt)
                }
            }
        } catch (e: Throwable) {
            when {
                isUnauthenticated(e) -> Gate.NeedsSignIn
                isUnverified(e) && auth.needsEmailVerification -> Gate.NeedsEmailVerification
                isNetwork(e) -> {
                    val verdict = offlineVerdict(uid)
                    Log.i(TAG, "claim offline: ${verdict.state} (${verdict.reason})")
                    if (verdict.state.allowsReel) Gate.Proceed("grace") else Gate.Offline
                }
                else -> { Log.w(TAG, "claimMatch failed", e); Gate.Failed(e.message ?: "Couldn't check your account.") }
            }
        }
    }

    /** Fetch getEntitlement(); `forceToken` also refreshes the ID token (after a grant). */
    suspend fun refresh(forceToken: Boolean = false) {
        val uid = auth.uid ?: run { info = null; return }
        try {
            if (forceToken) auth.idToken(forceRefresh = true)
            info = EntitlementRules.parseInfo(call("getEntitlement", null))
            rememberToken(uid, online = true)
            offline = false
        } catch (e: Throwable) {
            if (isNetwork(e)) offline = true else Log.w(TAG, "getEntitlement failed", e)
        }
    }

    /** Entitled now, as far as the app can tell (online answer, or offline grace). */
    val isPremium: Boolean get() = info?.active == true

    /** deleteAccount(): true when a store subscription must still be cancelled in the store. */
    suspend fun deleteAccount(): Boolean {
        val result = call("deleteAccount", null) as? Map<*, *>
        clear()
        val store = result?.get("storeSubscription")
        return store == true || (store is String && store.isNotEmpty())
    }

    fun clear() {
        info = null
        prefs.edit().clear().apply()
    }

    suspend fun call(name: String, data: Any?): Any? {
        val functions = functions ?: throw IllegalStateException("Premium isn't set up in this build.")
        return functions.getHttpsCallable(name).call(data).await().getData()
    }

    // ── the offline grace ─────────────────────────────────────────────────

    /** Save the current ID token (just used online) and reset the offline count. */
    private suspend fun rememberToken(uid: String, online: Boolean) {
        val token = runCatching { auth.idToken(forceRefresh = false) }.getOrNull() ?: return
        val now = System.currentTimeMillis() / 1000
        prefs.edit()
            .putString(KEY_UID, uid).putString(KEY_TOKEN, token)
            .putLong(KEY_HWM, maxOf(prefs.getLong(KEY_HWM, 0), now))
            .apply { if (online) putInt(KEY_OFFLINE, 0) }
            .apply()
    }

    /** One offline check: counted, the clock's high-water mark kept, then judged. */
    private fun offlineVerdict(uid: String): EntitlementRules.Verdict {
        val now = System.currentTimeMillis() / 1000
        val sameUser = prefs.getString(KEY_UID, null) == uid
        val session = EntitlementRules.Session(
            uid = uid,
            idToken = if (sameUser) prefs.getString(KEY_TOKEN, null) else null,
            hwm = prefs.getLong(KEY_HWM, 0),
            offlineChecks = prefs.getInt(KEY_OFFLINE, 0),
        )
        prefs.edit().putInt(KEY_OFFLINE, session.offlineChecks + 1).putLong(KEY_HWM, maxOf(session.hwm, now)).apply()
        return EntitlementRules.evaluate(session, now, onlineOk = false, projectId = auth.projectId)
    }

    companion object {
        private const val TAG = "AnyaEntitlement"
        const val REGION = "us-central1"
        private const val KEY_UID = "uid"
        private const val KEY_TOKEN = "idToken"
        private const val KEY_HWM = "hwm"
        private const val KEY_OFFLINE = "offlineChecks"

        fun isNetwork(e: Throwable): Boolean = when (e) {
            is FirebaseNetworkException, is IOException -> true
            is FirebaseFunctionsException -> e.code == FirebaseFunctionsException.Code.UNAVAILABLE ||
                e.code == FirebaseFunctionsException.Code.DEADLINE_EXCEEDED || (e.cause?.let(::isNetwork) ?: false)
            else -> e.cause?.let(::isNetwork) ?: false
        }

        /** claimMatch's refusal for an unconfirmed email/password account (functions/src/quota.ts). */
        fun isUnverified(e: Throwable) = e is FirebaseFunctionsException && e.code == FirebaseFunctionsException.Code.FAILED_PRECONDITION

        fun isUnauthenticated(e: Throwable) = e is FirebaseFunctionsException && e.code == FirebaseFunctionsException.Code.UNAUTHENTICATED
    }
}
