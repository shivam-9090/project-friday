package com.friday.companion

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SensitiveNotificationDetectorTest {

    @Test
    fun `flags an OTP with the code before the keyword`() {
        assertTrue(SensitiveNotificationDetector.isSensitive("Bank", "482913 is your OTP. Do not share it."))
    }

    @Test
    fun `flags an OTP with the keyword before the code`() {
        assertTrue(SensitiveNotificationDetector.isSensitive("Verification", "Your verification code is 118204"))
    }

    @Test
    fun `flags a one-time-code style message`() {
        assertTrue(SensitiveNotificationDetector.isSensitive("Login", "Use one-time code 5521 to sign in"))
    }

    @Test
    fun `flags a password reset notification`() {
        assertTrue(SensitiveNotificationDetector.isSensitive("Account", "Click here to reset your password"))
    }

    @Test
    fun `flags a card number`() {
        assertTrue(SensitiveNotificationDetector.isSensitive("Card", "Your card ending 4242424242424242 was charged"))
    }

    @Test
    fun `flags a cvv mention`() {
        assertTrue(SensitiveNotificationDetector.isSensitive("Payment", "Enter your CVV to confirm"))
    }

    @Test
    fun `flags an account verification link prompt`() {
        assertTrue(SensitiveNotificationDetector.isSensitive("Security", "Please verify your account to continue"))
    }

    @Test
    fun `flags an account balance notification`() {
        assertTrue(SensitiveNotificationDetector.isSensitive("Bank", "Your available balance is 12,500.00"))
    }

    @Test
    fun `does not flag an ordinary work notification`() {
        assertFalse(SensitiveNotificationDetector.isSensitive("Gmail", "A client replied to the proposal"))
    }

    @Test
    fun `does not flag an ordinary chat message`() {
        assertFalse(SensitiveNotificationDetector.isSensitive("WhatsApp", "Are we still on for lunch tomorrow?"))
    }

    @Test
    fun `a short number alone is not enough to trigger the otp pattern`() {
        assertFalse(SensitiveNotificationDetector.isSensitive("Sports", "Final score 4291 to 3"))
    }
}

class NotificationFilterTest {

    @Test
    fun `off mode never forwards anything`() {
        val decision = NotificationFilter.decide(
            pkg = "com.example.app", title = "Hi", text = "hello",
            blockedApps = emptySet(), mode = NotificationForwardMode.OFF,
        )
        assertFalse(decision.forward)
        assertFalse(decision.sensitive)
    }

    @Test
    fun `a blocked app is never forwarded even with a harmless message`() {
        val decision = NotificationFilter.decide(
            pkg = "com.blocked.app", title = "Hi", text = "hello",
            blockedApps = setOf("com.blocked.app"), mode = NotificationForwardMode.FULL,
        )
        assertFalse(decision.forward)
    }

    @Test
    fun `an otp is never forwarded regardless of mode`() {
        val decision = NotificationFilter.decide(
            pkg = "com.bank.app", title = "OTP", text = "482913 is your OTP",
            blockedApps = emptySet(), mode = NotificationForwardMode.FULL,
        )
        assertFalse(decision.forward)
        assertTrue(decision.sensitive)
    }

    @Test
    fun `title-only mode strips the body text`() {
        val decision = NotificationFilter.decide(
            pkg = "com.example.mail", title = "Client replied", text = "Full email body here",
            blockedApps = emptySet(), mode = NotificationForwardMode.TITLE_ONLY,
        )
        assertTrue(decision.forward)
        assertEquals("Client replied", decision.title)
        assertEquals(null, decision.text)
    }

    @Test
    fun `full mode forwards both title and text for ordinary content`() {
        val decision = NotificationFilter.decide(
            pkg = "com.example.mail", title = "Client replied", text = "Full email body here",
            blockedApps = emptySet(), mode = NotificationForwardMode.FULL,
        )
        assertTrue(decision.forward)
        assertEquals("Client replied", decision.title)
        assertEquals("Full email body here", decision.text)
    }
}
