// AccountNamesTest.kt -- the home page's greeting (desktop/tests/test_greeting_and_delete.py's cases).
package com.build2launch.anyatennis

import com.build2launch.anyatennis.account.AccountNames.greeting
import org.junit.jupiter.api.Test
import kotlin.test.assertEquals

class AccountNamesTest {
    @Test
    fun firstNameElseTheEmailUpToTheAt() {
        assertEquals("Hi, Sam", greeting("Sam Player", "sp@example.com"))
        assertEquals("Hi, Sam", greeting("  Sam  ", "sp@example.com"))
        assertEquals("Hi, sam.player", greeting(null, "sam.player@example.com"))
        assertEquals("Hi, sam.player", greeting("   ", "sam.player@example.com"))
    }

    @Test
    fun noRandomLettersFromHideMyEmail() {
        assertEquals("Hi there", greeting(null, "x7k2p9@privaterelay.appleid.com"))
        assertEquals("Hi there", greeting(null, null))
    }
}
