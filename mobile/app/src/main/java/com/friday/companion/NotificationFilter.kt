package com.friday.companion

/**
 * Local, on-device classification for notification content that must
 * never leave the phone (MOBILE-APP-ISSUE.MD "Notifications and messages":
 * OTP codes, password reset codes, banking balances, card details,
 * authentication links). Pure regex heuristics, no Android dependency and
 * no network call — this has to run BEFORE anything is transmitted, so it
 * can't itself depend on the thing it's protecting against. Deliberately
 * conservative: a false positive just means one harmless notification
 * doesn't get forwarded; a false negative would leak a credential.
 */
object SensitiveNotificationDetector {
    private val otpNumberThenWord = Regex(
        """\b\d{4,8}\b[^\d]{0,40}\b(otp|one[- ]?time|verification code|security code|passcode)\b""",
        RegexOption.IGNORE_CASE,
    )
    private val otpWordThenNumber = Regex(
        """\b(otp|one[- ]?time|verification code|security code|passcode|code is)\b[^\d]{0,40}\b\d{4,8}\b""",
        RegexOption.IGNORE_CASE,
    )
    private val passwordReset = Regex(
        """\b(password reset|reset your password|reset link|forgot password)\b""",
        RegexOption.IGNORE_CASE,
    )
    private val cardNumber = Regex("""\b(?:\d[ -]?){13,19}\b""")
    private val cvv = Regex("""\bcvv\b""", RegexOption.IGNORE_CASE)
    private val authLink = Regex(
        """\b(verify|confirm) (your|this) (email|account|identity|device)\b""",
        RegexOption.IGNORE_CASE,
    )
    private val balance = Regex(
        """\b(available balance|account balance|a/c balance|current balance)\b""",
        RegexOption.IGNORE_CASE,
    )

    fun isSensitive(title: String, text: String): Boolean {
        val combined = "$title $text"
        return otpNumberThenWord.containsMatchIn(combined) ||
            otpWordThenNumber.containsMatchIn(combined) ||
            passwordReset.containsMatchIn(combined) ||
            cardNumber.containsMatchIn(combined) ||
            cvv.containsMatchIn(combined) ||
            authLink.containsMatchIn(combined) ||
            balance.containsMatchIn(combined)
    }
}

/** How much of a (non-sensitive, non-blocked) notification's content
 * reaches the server. TITLE_ONLY is the default — "Filtered notifications"
 * per MOBILE-APP-ISSUE.MD's Standard security mode; FULL is opt-in. */
enum class NotificationForwardMode { FULL, TITLE_ONLY, OFF }

data class NotificationDecision(
    val forward: Boolean,
    val title: String?,
    val text: String?,
    val sensitive: Boolean,
)

/** The decision point `NotificationListener` calls before a notification is
 * ever serialized or queued — a `forward = false` result means the content
 * is never sent AND never persisted, matching MOBILE-APP-ISSUE.MD's "Never
 * send or permanently store" list. */
object NotificationFilter {
    fun decide(
        pkg: String,
        title: String,
        text: String,
        blockedApps: Set<String>,
        mode: NotificationForwardMode,
    ): NotificationDecision {
        if (mode == NotificationForwardMode.OFF) {
            return NotificationDecision(forward = false, title = null, text = null, sensitive = false)
        }
        if (pkg in blockedApps) {
            return NotificationDecision(forward = false, title = null, text = null, sensitive = false)
        }
        if (SensitiveNotificationDetector.isSensitive(title, text)) {
            return NotificationDecision(forward = false, title = null, text = null, sensitive = true)
        }
        return when (mode) {
            NotificationForwardMode.TITLE_ONLY ->
                NotificationDecision(forward = true, title = title, text = null, sensitive = false)
            NotificationForwardMode.FULL ->
                NotificationDecision(forward = true, title = title, text = text, sensitive = false)
            NotificationForwardMode.OFF ->
                NotificationDecision(forward = false, title = null, text = null, sensitive = false)
        }
    }
}
