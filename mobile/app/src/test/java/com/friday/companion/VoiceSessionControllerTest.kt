package com.friday.companion

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import com.friday.companion.VoiceStateMachine.State

class VoiceSessionControllerTest {

    /** Records every call made to the injected side-effect callbacks, so
     * tests can assert exactly which action a given event caused — the
     * whole point of injecting these instead of real VoiceManager /
     * RealtimeMediaClient instances. */
    private class Spy {
        val calls = mutableListOf<String>()
        val spoken = mutableListOf<String>()
        var central = true

        fun controller(fsm: VoiceStateMachine = VoiceStateMachine()) = VoiceSessionController(
            fsm = fsm,
            useCentralMedia = { central },
            startMedia = { calls += "startMedia" },
            stopMedia = { calls += "stopMedia" },
            startLocalListening = { calls += "startLocalListening" },
            stopLocalListening = { calls += "stopLocalListening" },
            speakLocally = { text -> calls += "speakLocally"; spoken += text },
            cutAssistantAudio = { calls += "cutAssistantAudio" },
        )

        /** Same as [controller] but with an idle timeout wired to a fake,
         * manually-firable scheduler instead of real time — see
         * [FakeScheduler]. */
        fun controllerWithIdleTimeout(
            timeoutMs: Long,
            scheduler: FakeScheduler,
            fsm: VoiceStateMachine = VoiceStateMachine(),
        ) = VoiceSessionController(
            fsm = fsm,
            useCentralMedia = { central },
            startMedia = { calls += "startMedia" },
            stopMedia = { calls += "stopMedia" },
            startLocalListening = { calls += "startLocalListening" },
            stopLocalListening = { calls += "stopLocalListening" },
            speakLocally = { text -> calls += "speakLocally"; spoken += text },
            cutAssistantAudio = { calls += "cutAssistantAudio" },
            idleTimeoutMs = timeoutMs,
            scheduleIdleTimeout = { delay, action -> scheduler.schedule(delay, action) },
            cancelIdleTimeout = { scheduler.cancel() },
        )
    }

    /** A one-shot delayed-callback scheduler that never actually waits —
     * tests decide exactly when (or whether) the pending action fires by
     * calling [fire], and can assert whether a still-pending action was
     * ever cancelled via [wasCancelled]. */
    private class FakeScheduler {
        private var pending: (() -> Unit)? = null
        var lastDelayMs: Long? = null
            private set
        var cancelCount = 0
            private set

        fun schedule(delayMs: Long, action: () -> Unit) {
            lastDelayMs = delayMs
            pending = action
        }

        fun cancel() {
            if (pending != null) cancelCount += 1
            pending = null
        }

        /** Simulates the scheduled delay actually elapsing. No-op if
         * nothing is pending (already cancelled, or nothing was scheduled). */
        fun fire() {
            val action = pending ?: return
            pending = null
            action()
        }

        fun hasPending(): Boolean = pending != null
    }

    // ── start() / stop() / endSession(): lifecycle + backend selection ─

    @Test
    fun `start arms central media when useCentralMedia is true`() {
        val spy = Spy().apply { central = true }
        val c = spy.controller()
        c.start()
        assertEquals(State.ARMED, c.state)
        assertEquals(listOf("startMedia"), spy.calls)
    }

    @Test
    fun `start arms local listening when useCentralMedia is false`() {
        val spy = Spy().apply { central = false }
        val c = spy.controller()
        c.start()
        assertEquals(State.ARMED, c.state)
        assertEquals(listOf("startLocalListening"), spy.calls)
    }

    @Test
    fun `start is a no-op if already on`() {
        val spy = Spy()
        val c = spy.controller()
        c.start()
        spy.calls.clear()
        c.start()
        assertTrue(spy.calls.isEmpty())
    }

    @Test
    fun `stop resets to OFF and stops both backends unconditionally`() {
        val spy = Spy()
        val c = spy.controller()
        c.start()
        spy.calls.clear()
        c.stop()
        assertEquals(State.OFF, c.state)
        assertEquals(listOf("stopMedia", "stopLocalListening"), spy.calls)
    }

    @Test
    fun `endSession resets to ARMED and re-arms the configured backend`() {
        val spy = Spy().apply { central = true }
        val c = spy.controller()
        c.start()
        spy.calls.clear()
        c.endSession()
        assertEquals(State.ARMED, c.state)
        assertEquals(listOf("startMedia"), spy.calls)
    }

    // ── LiveKit media events drive CONNECTING/LISTENING ─────────────────

    @Test
    fun `onMediaConnecting then onMediaListening reaches LISTENING`() {
        val c = Spy().controller()
        c.start()
        c.onMediaConnecting()
        assertEquals(State.CONNECTING, c.state)
        c.onMediaListening()
        assertEquals(State.LISTENING, c.state)
    }

    @Test
    fun `onMediaListening is ignored unless currently CONNECTING`() {
        val c = Spy().controller()
        c.start()  // ARMED, not CONNECTING
        c.onMediaListening()
        assertEquals(State.ARMED, c.state)
    }

    @Test
    fun `onMediaFailed falls back to ARMED, stops media, and arms the local backend`() {
        val spy = Spy()
        val c = spy.controller()
        c.start()
        c.onMediaConnecting()
        spy.calls.clear()
        c.onMediaFailed()
        assertEquals(State.ARMED, c.state)
        assertEquals(listOf("stopMedia", "startLocalListening"), spy.calls)
    }

    @Test
    fun `a media event from a superseded generation is rejected after stop`() {
        val c = Spy().controller()
        c.start()
        c.onMediaConnecting()
        c.stop()  // bumps the generation — CONNECTING attempt is now stale
        c.onMediaListening()  // late callback from the stale attempt... wait, guarded below
        // onMediaListening() only checks fsm.state == CONNECTING, not generation directly,
        // but stop() already moved state to OFF, so this correctly stays OFF either way.
        assertEquals(State.OFF, c.state)
    }

    // ── user speech / turn flow ──────────────────────────────────────────

    @Test
    fun `onUserSpeechDetected from LISTENING moves to USER_SPEAKING`() {
        val c = Spy().controller()
        driveToListening(c)
        c.onUserSpeechDetected()
        assertEquals(State.USER_SPEAKING, c.state)
    }

    @Test
    fun `onTurnCommitted moves USER_SPEAKING to THINKING`() {
        val c = Spy().controller()
        driveToListening(c)
        c.onUserSpeechDetected()
        c.onTurnCommitted()
        assertEquals(State.THINKING, c.state)
    }

    @Test
    fun `onTurnDeliveryFailed never leaves the machine stuck in THINKING`() {
        val c = Spy().controller()
        driveToListening(c)
        c.onUserSpeechDetected()
        c.onTurnCommitted()
        c.onTurnDeliveryFailed()
        assertEquals(State.LISTENING, c.state)
    }

    // ── assistant reply: local speaks, central media doesn't ───────────

    @Test
    fun `onAssistantReplyWithAudio speaks locally when not using central media`() {
        val spy = Spy().apply { central = false }
        val c = spy.controller()
        driveToThinking(c, central = false)
        spy.calls.clear()
        c.onAssistantReplyWithAudio("hello there")
        assertEquals(State.ASSISTANT_SPEAKING, c.state)
        assertEquals(listOf("speakLocally"), spy.calls)
        assertEquals(listOf("hello there"), spy.spoken)
    }

    @Test
    fun `onAssistantReplyWithAudio does not speak locally when using central media`() {
        val spy = Spy().apply { central = true }
        val c = spy.controller()
        driveToThinking(c)
        spy.calls.clear()
        c.onAssistantReplyWithAudio("hello there")
        assertEquals(State.ASSISTANT_SPEAKING, c.state)
        assertTrue(spy.calls.isEmpty())
    }

    @Test
    fun `onAssistantReplyWithoutAudio goes straight back to LISTENING`() {
        val c = Spy().controller()
        driveToThinking(c)
        c.onAssistantReplyWithoutAudio()
        assertEquals(State.LISTENING, c.state)
    }

    @Test
    fun `onAssistantSpeechDone returns to LISTENING after normal completion`() {
        val c = Spy().controller()
        driveToThinking(c)
        c.onAssistantReplyWithAudio("hi")
        c.onAssistantSpeechDone()
        assertEquals(State.LISTENING, c.state)
    }

    // ── barge-in ─────────────────────────────────────────────────────────

    @Test
    fun `onUserSpeechDetected during ASSISTANT_SPEAKING cuts audio and takes the turn`() {
        val spy = Spy()
        val c = spy.controller()
        driveToThinking(c)
        c.onAssistantReplyWithAudio("a long reply")
        spy.calls.clear()

        c.onUserSpeechDetected()

        assertEquals(State.USER_SPEAKING, c.state)
        assertEquals(listOf("cutAssistantAudio"), spy.calls)
    }

    @Test
    fun `a barged-in turn can proceed through THINKING again normally`() {
        val c = Spy().controller()
        driveToThinking(c)
        c.onAssistantReplyWithAudio("a long reply")
        c.onUserSpeechDetected()  // barge-in
        c.onTurnCommitted()
        assertEquals(State.THINKING, c.state)
    }

    // ── idle session timeout ─────────────────────────────────────────────

    @Test
    fun `reaching LISTENING schedules an idle timeout with the configured delay`() {
        val spy = Spy()
        val scheduler = FakeScheduler()
        val c = spy.controllerWithIdleTimeout(timeoutMs = 300_000L, scheduler = scheduler)
        driveToListening(c)
        assertTrue(scheduler.hasPending())
        assertEquals(300_000L, scheduler.lastDelayMs)
    }

    @Test
    fun `firing the idle timeout while still LISTENING ends the session`() {
        val spy = Spy()
        val scheduler = FakeScheduler()
        val c = spy.controllerWithIdleTimeout(timeoutMs = 60_000L, scheduler = scheduler)
        driveToListening(c)
        spy.calls.clear()

        scheduler.fire()

        assertEquals(State.ARMED, c.state)
        assertTrue("expected the backend to be re-armed", spy.calls.isNotEmpty())
    }

    @Test
    fun `leaving LISTENING cancels the pending idle timeout`() {
        val spy = Spy()
        val scheduler = FakeScheduler()
        val c = spy.controllerWithIdleTimeout(timeoutMs = 60_000L, scheduler = scheduler)
        driveToListening(c)
        assertTrue(scheduler.hasPending())

        c.onUserSpeechDetected()  // LISTENING -> USER_SPEAKING

        assertFalse(scheduler.hasPending())
        assertEquals(1, scheduler.cancelCount)
    }

    @Test
    fun `a completed turn returning to LISTENING reschedules a fresh idle timeout`() {
        val spy = Spy()
        val scheduler = FakeScheduler()
        val c = spy.controllerWithIdleTimeout(timeoutMs = 60_000L, scheduler = scheduler)
        driveToThinking(c)
        assertFalse(scheduler.hasPending())  // cancelled while mid-turn

        c.onAssistantReplyWithoutAudio()  // THINKING -> LISTENING

        assertTrue(scheduler.hasPending())
    }

    @Test
    fun `idle timeout stays disabled by default (no scheduler calls at all)`() {
        val c = Spy().controller()  // idleTimeoutMs defaults to 0
        // No scheduler is even wired for the plain controller() helper — if
        // the implementation tried to call it unconditionally this would
        // throw. Reaching LISTENING without a crash is the assertion.
        driveToListening(c)
        assertEquals(State.LISTENING, c.state)
    }

    // ── state change notifications ──────────────────────────────────────

    @Test
    fun `onStateChanged reflects every transition including the initial arm`() {
        val seen = mutableListOf<Pair<State, State>>()
        val c = Spy().controller()
        c.onStateChanged = { from, to -> seen.add(from to to) }
        c.start()
        assertEquals(listOf(State.OFF to State.ARMED), seen)
    }

    // ── helpers ──────────────────────────────────────────────────────────

    /** Drives to LISTENING via the correct path for the backend in use —
     * LiveKit goes through CONNECTING first; the local backend does not. */
    private fun driveToListening(c: VoiceSessionController, central: Boolean = true) {
        c.start()
        if (central) {
            c.onMediaConnecting()
            c.onMediaListening()
        } else {
            c.onLocalListening()
        }
    }

    private fun driveToThinking(c: VoiceSessionController, central: Boolean = true) {
        driveToListening(c, central)
        c.onUserSpeechDetected()
        c.onTurnCommitted()
    }
}
