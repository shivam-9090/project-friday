package com.friday.companion

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** Regression: VoiceManager used to match the wake word with plain
 * substring search. Harmless with the old default "baymax" (rare as a
 * substring), but the default is now "hey" — a substring of "they",
 * "obey", "whey", "grey"... — so any sentence containing one of those
 * words would false-trigger a wake with the old logic. */
class WakeWordMatcherTest {

    @Test
    fun `containsWake does not match hey inside they`() {
        assertFalse(WakeWordMatcher.containsWake("I think they are wrong", "hey"))
    }

    @Test
    fun `containsWake does not match hey inside obey or whey`() {
        assertFalse(WakeWordMatcher.containsWake("you must obey the rules", "hey"))
        assertFalse(WakeWordMatcher.containsWake("protein whey powder", "hey"))
    }

    @Test
    fun `containsWake matches a standalone hey`() {
        assertTrue(WakeWordMatcher.containsWake("hey what time is it", "hey"))
        assertTrue(WakeWordMatcher.containsWake("quick question, hey can you help", "hey"))
    }

    @Test
    fun `containsWake is case-insensitive`() {
        assertTrue(WakeWordMatcher.containsWake("HEY open spotify", "hey"))
    }

    @Test
    fun `stripWake returns null when the wake word is only a substring`() {
        assertNull(WakeWordMatcher.stripWake("they said hello", "hey"))
    }

    @Test
    fun `stripWake returns the text after a standalone wake word`() {
        val result = WakeWordMatcher.stripWake("hey open spotify", "hey")
        assertEquals(" open spotify", result)
    }

    @Test
    fun `stripWake finds the wake word mid-sentence`() {
        val result = WakeWordMatcher.stripWake("quick one, hey turn off the lights", "hey")
        assertEquals(" turn off the lights", result)
    }

    @Test
    fun `startsWithWake requires the wake word as the leading standalone token`() {
        assertTrue(WakeWordMatcher.startsWithWake("hey open spotify", "hey"))
        assertFalse(WakeWordMatcher.startsWithWake("heyyy open spotify", "hey"))
        assertFalse(WakeWordMatcher.startsWithWake("they said hello", "hey"))
    }

    @Test
    fun `dropLeadingWake only drops a genuinely leading standalone wake word`() {
        assertEquals(" open spotify", WakeWordMatcher.dropLeadingWake("hey open spotify", "hey"))
        assertEquals("they said hello", WakeWordMatcher.dropLeadingWake("they said hello", "hey"))
    }

    @Test
    fun `a longer wake word like baymax is unaffected by the boundary change`() {
        assertTrue(WakeWordMatcher.containsWake("baymax open spotify", "baymax"))
        assertFalse(WakeWordMatcher.containsWake("the baymaxx typo", "baymax"))
    }

    @Test
    fun `blank wake word never matches`() {
        assertFalse(WakeWordMatcher.containsWake("hello there", ""))
        assertNull(WakeWordMatcher.stripWake("hello there", "  "))
    }
}
