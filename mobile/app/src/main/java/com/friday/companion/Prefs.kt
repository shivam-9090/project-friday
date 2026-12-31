package com.friday.companion

import android.content.Context

/** Persisted companion settings. Bluetooth-only is the safe hands-free default. */
class Prefs(ctx: Context) {
    private val sp = ctx.getSharedPreferences("friday", Context.MODE_PRIVATE)
    private val credentials = SecureCredentialStore(ctx)

    var host: String
        get() = sp.getString("host", "baymax.tailnet.ts.net") ?: "baymax.tailnet.ts.net"
        set(v) = sp.edit().putString("host", v).apply()
    var port: String
        get() = sp.getString("port", "443") ?: "443"
        set(v) = sp.edit().putString("port", v).apply()

    fun gateway(): GatewayEndpoint = GatewayEndpoint(host, port.toIntOrNull() ?: 443)

    var token: String
        get() = secureValue("token")
        set(v) = credentials.put("token", v)
    var deviceId: String
        get() = sp.getString("device_id", "") ?: ""
        set(v) = sp.edit().putString("device_id", v).apply()
    var deviceKey: String
        get() = secureValue("device_key")
        set(v) = credentials.put("device_key", v)
    var refreshToken: String
        get() = secureValue("refresh_token")
        set(v) = credentials.put("refresh_token", v)

    var conversational: Boolean
        get() = sp.getBoolean("conversational", true)
        set(v) = sp.edit().putBoolean("conversational", v).apply()

    var bluetoothOnly: Boolean
        get() = sp.getBoolean("bluetooth_only", true)
        set(v) = sp.edit().putBoolean("bluetooth_only", v).apply()

    // Must match backend/config.yaml's wake_word so both surfaces behave the
    // same way. "friday" is a real, common English word and transcribes far
    // more reliably than the made-up "baymax" did.
    var wakeWord: String
        get() = sp.getString("wake_word", "friday") ?: "friday"
        set(v) = sp.edit().putString("wake_word", v.trim().lowercase()).apply()

    /** Package names whose notifications are never forwarded, regardless of
     * content (mobile/IMPLEMENTATION_TRACKER.md M4 notification filtering). */
    var blockedNotificationApps: Set<String>
        get() = sp.getStringSet("blocked_notification_apps", emptySet()) ?: emptySet()
        set(v) = sp.edit().putStringSet("blocked_notification_apps", v).apply()

    /** TITLE_ONLY by default — "Filtered notifications" per
     * MOBILE-APP-ISSUE.MD's Standard security mode. A sensitive
     * notification (OTP, password reset, card/balance) is never forwarded
     * regardless of this setting. */
    var notificationForwardMode: NotificationForwardMode
        get() = runCatching {
            NotificationForwardMode.valueOf(sp.getString("notification_forward_mode", "TITLE_ONLY")!!)
        }.getOrDefault(NotificationForwardMode.TITLE_ONLY)
        set(v) = sp.edit().putString("notification_forward_mode", v.name).apply()

    private fun secureValue(name: String): String {
        credentials.get(name).takeIf { it.isNotEmpty() }?.let { return it }
        val legacy = sp.getString(name, "").orEmpty()
        if (legacy.isNotEmpty()) {
            credentials.put(name, legacy)
            sp.edit().remove(name).apply()
        }
        return legacy
    }
}
