// EntitlementRulesTest.kt -- the offline grace (desktop/entitlement.py's tests,
// in miniature) and the callables' parsing.
package com.build2launch.anyatennis

import com.build2launch.anyatennis.account.BillingRepo
import com.build2launch.anyatennis.account.EntitlementRules
import com.build2launch.anyatennis.account.EntitlementRules.State
import java.util.Base64
import org.junit.jupiter.api.Test
import kotlin.test.assertEquals
import kotlin.test.assertIs
import kotlin.test.assertNull

class EntitlementRulesTest {
    private val uid = "user-1"
    private val project = "anya-tennis-61658"
    private val now = 1_800_000_000L
    private val day = 86_400L

    private fun token(claims: String): String {
        val enc = Base64.getUrlEncoder().withoutPadding()
        return enc.encodeToString("""{"alg":"RS256"}""".toByteArray()) + "." + enc.encodeToString(claims.toByteArray()) + ".sig"
    }

    private fun session(iat: Long = now - day, entExp: Long? = now + 30 * day, ent: Boolean = true, hwm: Long = 0,
                        offline: Int = 0, sub: String = uid, aud: String = project): EntitlementRules.Session {
        val exp = entExp?.let { ""","entExp":$it""" } ?: ""
        return EntitlementRules.Session(uid, token("""{"sub":"$sub","aud":"$aud","iat":$iat,"ent":$ent,"pl":"a"$exp}"""), hwm, offline)
    }

    private fun state(s: EntitlementRules.Session?, online: Boolean = false) = EntitlementRules.evaluate(s, now, online, project).state

    @Test fun signedOutAndUnentitled() {
        assertEquals(State.SignedOut, state(null))
        assertEquals(State.Unentitled, state(EntitlementRules.Session(uid, null)))
        assertEquals(State.Unentitled, state(session(ent = false)))
        assertEquals(State.Unentitled, state(session(entExp = null)))
        assertEquals(State.Unentitled, state(session(sub = "someone-else")))
        assertEquals(State.Unentitled, state(session(aud = "another-project")))
    }

    @Test fun onlineIsTheClaim() {
        assertEquals(State.Entitled, state(session(), online = true))
        assertEquals(State.Expired, state(session(entExp = now), online = true))
    }

    @Test fun offlineGraceAndItsBounds() {
        assertEquals(State.Grace, state(session(iat = now - 13 * day)))
        assertEquals(State.Expired, state(session(iat = now - 14 * day)))            // window elapsed
        assertEquals(State.Expired, state(session(entExp = now - 1)))                // lapsed subscription
        assertEquals(State.Expired, state(session(hwm = now + 301)))                 // clock rolled back
        assertEquals(State.Grace, state(session(hwm = now + 300)))                   // within skew
        assertEquals(State.Expired, state(session(offline = EntitlementRules.MAX_OFFLINE_CHECKS)))
        assertEquals(State.Grace, state(session(offline = EntitlementRules.MAX_OFFLINE_CHECKS - 1)))
    }

    @Test fun parsesGetEntitlement() {
        val info = EntitlementRules.parseInfo(mapOf(
            "entitlement" to mapOf("active" to true, "until" to 1_900_000_000, "source" to "google"),
            "plan" to "annual", "status" to "trialing", "currentPeriodEnd" to 1_900_000_000_000.0,
            "cancelAtPeriodEnd" to false, "source" to "google", "manageUrl" to "https://play.google.com/x",
            "trialUsed" to true, "freeMatch" to mapOf("available" to false, "nextFreeAt" to 1_850_000_000L),
        ))!!
        assertEquals(true, info.active)
        assertEquals(1_900_000_000L, info.until)
        assertEquals(1_900_000_000L, info.currentPeriodEnd)   // milliseconds tolerated
        assertEquals("Google Play", info.billedThrough)
        assertEquals(false, info.freeMatchAvailable)
        assertEquals(1_850_000_000L, info.nextFreeAt)
        assertNull(EntitlementRules.parseInfo("nonsense"))
    }

    @Test fun parsesClaimMatch() {
        assertEquals(EntitlementRules.Claim.Ok("unlimited", null), EntitlementRules.parseClaim(mapOf("ok" to true, "unlimited" to true)))
        assertEquals(EntitlementRules.Claim.Ok("free", 1_850_000_000L),
            EntitlementRules.parseClaim(mapOf("ok" to true, "free" to true, "nextFreeAt" to 1_850_000_000)))
        assertEquals(EntitlementRules.Claim.Refused(1_850_000_000L), EntitlementRules.parseClaim(mapOf("ok" to false, "nextFreeAt" to 1_850_000_000)))
        assertIs<EntitlementRules.Claim.Refused>(EntitlementRules.parseClaim(null))
    }

    @Test fun obfuscatedAccountIdIsHexSha256() {
        val id = EntitlementRules.obfuscatedAccountId("abc")
        assertEquals("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", id)
    }

    @Test fun playPeriods() {
        assertEquals(14, BillingRepo.days("P14D"))
        assertEquals(14, BillingRepo.days("P2W"))
        assertEquals(0, BillingRepo.days("nonsense"))
    }
}
