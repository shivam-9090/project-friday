package com.friday.companion

import android.content.Context
import java.util.UUID

/** Durable identity and replay cursor for the mobile control plane, kept in
 * an Android Keystore-encrypted store rather than plaintext
 * SharedPreferences (mobile/IMPLEMENTATION_TRACKER.md P1 "Encrypted local
 * Room/outbox storage"). None of `conversation_id`/`voice_session_id`/
 * `last_seen_event_id`/`outbound_sequence` are secrets on their own, but
 * they're stable correlators for this device's conversation history — worth
 * the same at-rest protection as the bearer credentials in
 * [SecureCredentialStore], especially since an app-data extraction (ADB
 * backup exploit, a rooted device) is exactly the threat model this is
 * defending against. */
class SessionStore(context: Context) {
    private val store = SecureCredentialStore(
        context, prefsName = "baymax_session", keyAlias = "baymax.mobile.session.v1",
    )

    val conversationId: String
        get() = stableId("conversation_id")

    val voiceSessionId: String
        get() = stableId("voice_session_id")

    var lastSeenEventId: Long
        get() = store.get("last_seen_event_id").toLongOrNull() ?: 0L
        set(value) {
            if (value > lastSeenEventId) store.put("last_seen_event_id", value.toString())
        }

    @Synchronized
    fun nextSequence(): Long {
        val next = (store.get("outbound_sequence").toLongOrNull() ?: 0L) + 1L
        store.put("outbound_sequence", next.toString())
        return next
    }

    fun newTurnId(): String = UUID.randomUUID().toString()

    @Synchronized
    private fun stableId(key: String): String {
        store.get(key).takeIf { it.isNotEmpty() }?.let { return it }
        val generated = UUID.randomUUID().toString()
        store.put(key, generated)
        return generated
    }
}
