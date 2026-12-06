// EntitlementRules.kt -- the pure half of Premium: what the callables' answers
// mean, and whether a signed-in user may make a reel offline. No Android, no
// Firebase, so app/src/test exercises it on the JVM.
//
// The offline grace is desktop/entitlement.py's evaluate(), ported: the window
// starts at the `iat` of the last Firebase ID token (stamped by Google, so the
// app cannot move it), and is bounded by the highest wall clock seen (`hwm`),
// a count of offline checks, and the claim's own `entExp`. Grace extends a
// missed CHECK, never a lapsed SUBSCRIPTION.
package com.build2launch.anyatennis.account

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.jsonObject
import java.security.MessageDigest
import java.util.Base64

object EntitlementRules {
    const val GRACE_DAYS = 14
    const val GRACE_SECONDS = GRACE_DAYS * 24L * 60 * 60
    /** NTP corrections and daylight-saving oddities must not read as a rollback. */
    const val CLOCK_SKEW_TOLERANCE_S = 300L
    /** More than a fortnight of ordinary use; a genuinely offline subscriber never reaches it. */
    const val MAX_OFFLINE_CHECKS = 30

    enum class State { SignedOut, Unentitled, Entitled, Grace, Expired;
        val allowsReel get() = this == Entitled || this == Grace
    }

    data class Verdict(val state: State, val plan: String? = null, val expiresAt: Long? = null, val reason: String = "")

    /** What the app remembers between launches to judge offline: the last ID token and two counters. */
    data class Session(val uid: String, val idToken: String?, val hwm: Long = 0, val offlineChecks: Int = 0)

    /** The JWT's payload, unverified (Google signed it; we only read it). Null if malformed. */
    fun decodePayload(token: String): JsonObject? = runCatching {
        val parts = token.split(".")
        if (parts.size != 3) return null
        val bytes = Base64.getUrlDecoder().decode(parts[1].trimEnd('='))
        Json.parseToJsonElement(String(bytes, Charsets.UTF_8)).jsonObject
    }.getOrNull()

    private fun JsonObject.long(key: String): Long? = (this[key] as? JsonPrimitive)?.doubleOrNull?.toLong()
    private fun JsonObject.string(key: String): String? = (this[key] as? JsonPrimitive)?.takeIf { it.isString }?.content
    private fun JsonObject.truthy(key: String): Boolean {
        val p = this[key] as? JsonPrimitive ?: return false
        return p.booleanOrNull ?: p.doubleOrNull?.let { it != 0.0 } ?: (p.isString && p.content.isNotEmpty())
    }

    /** A token for this Firebase project and this user (desktop's token_looks_like_ours). */
    fun looksLikeOurs(claims: JsonObject, uid: String, projectId: String?): Boolean {
        if (claims.string("sub") != uid) return false
        if (projectId != null && claims.string("aud") != projectId) return false
        return true
    }

    /**
     * desktop/entitlement.py evaluate(): pure, `now` in unix seconds. `onlineOk`
     * says the token in `session` was just refreshed; then the claim is the answer.
     */
    fun evaluate(session: Session?, now: Long, onlineOk: Boolean, projectId: String? = null): Verdict {
        if (session == null) return Verdict(State.SignedOut, reason = "no session")
        val claims = session.idToken?.let(::decodePayload)?.takeIf { looksLikeOurs(it, session.uid, projectId) }
            ?: return Verdict(State.Unentitled, reason = "no usable token")
        val plan = claims.string("pl")
        val entExp = claims.long("entExp")
        if (!claims.truthy("ent") || entExp == null) return Verdict(State.Unentitled, plan, reason = "no entitlement claim")
        // Lapsed is lapsed, online or not: entExp already carries the issuer's slack.
        if (now >= entExp) return Verdict(State.Expired, plan, entExp, "subscription lapsed")
        if (onlineOk) return Verdict(State.Entitled, plan, entExp, "verified online")

        // ── Offline: the four bounds ──
        val iat = claims.long("iat") ?: return Verdict(State.Expired, plan, entExp, "token has no iat")
        if (now < session.hwm - CLOCK_SKEW_TOLERANCE_S) return Verdict(State.Expired, plan, entExp, "clock rolled back")
        if (session.offlineChecks >= MAX_OFFLINE_CHECKS) return Verdict(State.Expired, plan, entExp, "too many offline checks")
        if (now >= iat + GRACE_SECONDS) return Verdict(State.Expired, plan, entExp, "grace window elapsed")
        // Unreachable while `now >= entExp` above stands; kept as the invariant (see desktop).
        if (now >= entExp + GRACE_SECONDS) return Verdict(State.Expired, plan, entExp, "past entitlement grace")
        val daysLeft = (iat + GRACE_SECONDS - now) / 86400
        return Verdict(State.Grace, plan, entExp, "offline, $daysLeft day(s) of grace left")
    }

    // ── the callables' answers ────────────────────────────────────────────

    /** getEntitlement(): only what the app shows or decides on. */
    data class Info(
        val active: Boolean,
        val until: Long?,                 // unix seconds
        val source: String?,              // stripe | apple | google | gift | grandfathered | comp
        val plan: String?,
        val status: String?,
        val currentPeriodEnd: Long?,
        val cancelAtPeriodEnd: Boolean,
        val email: String?,
        val manageUrl: String?,
        val trialUsed: Boolean,
        val freeMatchAvailable: Boolean,
        val nextFreeAt: Long?,
    ) {
        /** "Your Premium is billed through …", or null when there is nothing to manage in a store. */
        val billedThrough: String? get() = when (source) {
            "google" -> "Google Play"
            "apple" -> "the App Store"
            "stripe" -> "anya on the web"
            "gift" -> "a gift"
            "grandfathered", "comp" -> "Anya (complimentary)"
            else -> null
        }
    }

    fun parseInfo(data: Any?): Info? {
        val m = data as? Map<*, *> ?: return null
        val ent = m["entitlement"] as? Map<*, *>
        val free = m["freeMatch"] as? Map<*, *>
        return Info(
            active = ent?.get("active") == true,
            until = seconds(ent?.get("until")),
            source = (m["source"] ?: ent?.get("source")) as? String,
            plan = m["plan"] as? String,
            status = m["status"] as? String,
            currentPeriodEnd = seconds(m["currentPeriodEnd"]),
            cancelAtPeriodEnd = m["cancelAtPeriodEnd"] == true,
            email = m["email"] as? String,
            manageUrl = m["manageUrl"] as? String,
            trialUsed = m["trialUsed"] == true,
            freeMatchAvailable = free?.get("available") == true,
            nextFreeAt = seconds(free?.get("nextFreeAt")),
        )
    }

    /** claimMatch(): may this match be made into a reel? */
    sealed class Claim {
        data class Ok(val kind: String, val nextFreeAt: Long?) : Claim()   // kind: unlimited | free
        data class Refused(val nextFreeAt: Long?) : Claim()
    }

    fun parseClaim(data: Any?): Claim {
        val m = data as? Map<*, *> ?: return Claim.Refused(null)
        val next = seconds(m["nextFreeAt"])
        if (m["ok"] != true) return Claim.Refused(next)
        return Claim.Ok(if (m["unlimited"] == true) "unlimited" else "free", next)
    }

    /** Numbers arrive from the callable as Int, Long or Double; also tolerate milliseconds. */
    fun seconds(value: Any?): Long? {
        val n = (value as? Number)?.toDouble() ?: return null
        if (!n.isFinite() || n <= 0) return null
        return (if (n > 1e11) n / 1000 else n).toLong()
    }

    /** Play's obfuscatedAccountId: lowercase hex sha256 of the Firebase uid (64 chars, Play's limit). */
    fun obfuscatedAccountId(uid: String): String =
        MessageDigest.getInstance("SHA-256").digest(uid.toByteArray(Charsets.UTF_8)).joinToString("") { "%02x".format(it) }
}
