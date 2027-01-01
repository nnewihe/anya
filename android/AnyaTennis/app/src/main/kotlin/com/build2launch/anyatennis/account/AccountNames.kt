// AccountNames.kt -- what to call the signed-in player. The same rule as
// desktop/auth.py and AccountNames.swift.
package com.build2launch.anyatennis.account

object AccountNames {
    /** "Hide My Email" addresses: the part before the @ is random letters. */
    private const val APPLE_RELAY = "@privaterelay.appleid.com"

    /** "Hi, Sam": the first name, else the email up to the @. */
    fun greeting(name: String?, email: String?): String {
        val first = name?.trim()?.split(Regex("\\s+"))?.first().orEmpty()
        val address = email?.trim().orEmpty()
        val who = when {
            first.isNotEmpty() -> first
            address.endsWith(APPLE_RELAY, ignoreCase = true) -> ""
            else -> address.substringBefore("@")
        }
        return if (who.isEmpty()) "Hi there" else "Hi, $who"
    }
}
