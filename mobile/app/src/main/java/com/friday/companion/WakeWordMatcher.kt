package com.friday.companion

import java.util.Locale

/**
 * Word-boundary wake-word matching. Pure Kotlin, no Android dependency —
 * testable as plain JUnit.
 *
 * [VoiceManager] used to match the wake word with plain substring search
 * (`String.contains`/`indexOf`). That was harmless while the wake word was
 * "baymax" (long and unlikely to appear inside another word), but the
 * default changed to "hey" — tested more reliably by STT — which IS a
 * substring of ordinary words: "they", "obey", "whey", "grey"... Any
 * sentence containing one of those would false-trigger a wake. This
 * matches the wake word only as a standalone token.
 */
object WakeWordMatcher {
    private fun escaped(wakeWord: String): String =
        Regex.escape(wakeWord.trim().lowercase(Locale.US))

    private fun anywhereRegex(wakeWord: String): Regex =
        Regex("\\b${escaped(wakeWord)}\\b")

    private fun leadingRegex(wakeWord: String): Regex =
        Regex("^${escaped(wakeWord)}\\b")

    /** True if the wake word appears anywhere in [text] as a standalone word. */
    fun containsWake(text: String, wakeWord: String): Boolean =
        wakeWord.isNotBlank() && anywhereRegex(wakeWord).containsMatchIn(text.lowercase(Locale.US))

    /** The text after the first standalone occurrence of the wake word, or
     * null if the wake word isn't present as a standalone word at all. */
    fun stripWake(text: String, wakeWord: String): String? {
        if (wakeWord.isBlank()) return null
        val match = anywhereRegex(wakeWord).find(text.lowercase(Locale.US)) ?: return null
        return text.substring(match.range.last + 1)
    }

    /** True if [text] begins with the wake word as a standalone leading token
     * (so "hey open spotify" matches but "heyyy open spotify" does not). */
    fun startsWithWake(text: String, wakeWord: String): Boolean =
        wakeWord.isNotBlank() && leadingRegex(wakeWord).containsMatchIn(text.lowercase(Locale.US))

    /** Drops a leading standalone wake word, if present; returns [text] unchanged otherwise. */
    fun dropLeadingWake(text: String, wakeWord: String): String =
        if (startsWithWake(text, wakeWord)) text.drop(wakeWord.length) else text
}
