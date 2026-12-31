package com.friday.companion

import android.service.notification.NotificationListenerService
import android.service.notification.StatusBarNotification
import org.json.JSONObject

/** Forwards phone notifications (WhatsApp, email, …) to FridayService's
 * queue — filtered first through [NotificationFilter] so OTP codes,
 * password resets, card/balance details and blocked apps never leave the
 * phone (MOBILE-APP-ISSUE.MD "Notifications and messages"). */
class NotificationListener : NotificationListenerService() {
    override fun onNotificationPosted(sbn: StatusBarNotification) {
        val extras = sbn.notification.extras
        val title = extras.getCharSequence("android.title")?.toString() ?: ""
        val text = extras.getCharSequence("android.text")?.toString() ?: ""
        if (title.isBlank() && text.isBlank()) return

        val prefs = Prefs(this)
        val decision = NotificationFilter.decide(
            pkg = sbn.packageName,
            title = title,
            text = text,
            blockedApps = prefs.blockedNotificationApps,
            mode = prefs.notificationForwardMode,
        )
        // Sensitive/blocked/off content is dropped here — never serialized,
        // never queued, never sent. Matches "Never send or permanently
        // store" for OTP/password-reset/card/balance content.
        if (!decision.forward) return

        val o = JSONObject()
            .put("type", "notification")
            .put("app", appLabel(sbn.packageName))
            .put("pkg", sbn.packageName)
            .put("title", decision.title.orEmpty())
            .put("text", decision.text.orEmpty())
        // push immediately so FRIDAY announces it in real time (falls back to queue)
        val svc = FridayService.instance
        if (svc != null) {
            svc.pushNotification(o)
        } else synchronized(FridayService.pendingNotifications) {
            FridayService.pendingNotifications.addLast(o)
            while (FridayService.pendingNotifications.size > 50)
                FridayService.pendingNotifications.removeFirst()
        }
    }

    private fun appLabel(pkg: String): String = try {
        val pm = packageManager
        pm.getApplicationLabel(pm.getApplicationInfo(pkg, 0)).toString()
    } catch (_: Exception) { pkg }
}
