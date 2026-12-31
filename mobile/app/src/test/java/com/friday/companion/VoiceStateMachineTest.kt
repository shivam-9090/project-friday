package com.friday.companion

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import com.friday.companion.VoiceStateMachine.State
import com.friday.companion.VoiceStateMachine.TransitionResult

class VoiceStateMachineTest {

    private lateinit var fsm: VoiceStateMachine

    @Before
    fun setUp() {
        fsm = VoiceStateMachine()
    }

    // ── initial state ────────────────────────────────────────────────────

    @Test
    fun `starts OFF and inactive`() {
        assertEquals(State.OFF, fsm.state)
        assertFalse(fsm.isActive())
    }

    // ── the normal happy-path flow ──────────────────────────────────────

    @Test
    fun `full happy path OFF to ASSISTANT_SPEAKING and back to LISTENING`() {
        assertTrue(fsm.transition(State.ARMED) is TransitionResult.Applied)
        assertTrue(fsm.transition(State.CONNECTING) is TransitionResult.Applied)
        assertTrue(fsm.transition(State.LISTENING) is TransitionResult.Applied)
        assertTrue(fsm.transition(State.USER_SPEAKING) is TransitionResult.Applied)
        assertTrue(fsm.transition(State.THINKING) is TransitionResult.Applied)
        assertTrue(fsm.transition(State.ASSISTANT_SPEAKING) is TransitionResult.Applied)
        assertTrue(fsm.transition(State.LISTENING) is TransitionResult.Applied)
        assertEquals(State.LISTENING, fsm.state)
        assertTrue(fsm.isActive())
    }

    @Test
    fun `ARMED can skip straight to LISTENING without CONNECTING (local fallback path)`() {
        fsm.transition(State.ARMED)
        assertTrue(fsm.transition(State.LISTENING) is TransitionResult.Applied)
    }

    @Test
    fun `THINKING can go straight back to LISTENING when the reply has no audio`() {
        driveTo(State.THINKING)
        assertTrue(fsm.transition(State.LISTENING) is TransitionResult.Applied)
    }

    @Test
    fun `CONNECTING can fall back to ARMED on connect failure`() {
        fsm.transition(State.ARMED)
        fsm.transition(State.CONNECTING)
        assertTrue(fsm.transition(State.ARMED) is TransitionResult.Applied)
    }

    // ── illegal transitions are rejected, not silently applied ─────────

    @Test
    fun `OFF cannot jump straight to LISTENING`() {
        val result = fsm.transition(State.LISTENING)
        assertTrue(result is TransitionResult.Rejected)
        assertEquals(State.OFF, fsm.state)
    }

    @Test
    fun `LISTENING cannot jump straight to THINKING`() {
        fsm.transition(State.ARMED)
        fsm.transition(State.LISTENING)
        val result = fsm.transition(State.THINKING)
        assertTrue(result is TransitionResult.Rejected)
        assertEquals(State.LISTENING, fsm.state)
    }

    @Test
    fun `ASSISTANT_SPEAKING cannot jump straight to THINKING`() {
        driveTo(State.ASSISTANT_SPEAKING)
        val result = fsm.transition(State.THINKING)
        assertTrue(result is TransitionResult.Rejected)
        assertEquals(State.ASSISTANT_SPEAKING, fsm.state)
    }

    @Test
    fun `rejected transition reports from and attempted state`() {
        val result = fsm.transition(State.THINKING) as TransitionResult.Rejected
        assertEquals(State.OFF, result.from)
        assertEquals(State.THINKING, result.attempted)
    }

    // ── barge-in ─────────────────────────────────────────────────────────

    @Test
    fun `bargeIn moves ASSISTANT_SPEAKING to USER_SPEAKING`() {
        driveTo(State.ASSISTANT_SPEAKING)
        val result = fsm.bargeIn()
        assertTrue(result is TransitionResult.Applied)
        assertEquals(State.USER_SPEAKING, fsm.state)
    }

    @Test
    fun `bargeIn is rejected from any state other than ASSISTANT_SPEAKING`() {
        for (target in listOf(State.OFF, State.ARMED, State.LISTENING, State.THINKING)) {
            val fresh = VoiceStateMachine()
            driveFreshTo(fresh, target)
            val result = fresh.bargeIn()
            assertTrue("expected reject from $target, got $result", result is TransitionResult.Rejected)
            assertEquals(target, fresh.state)
        }
    }

    // ── stop() / endSession(): universal resets from any state ─────────

    @Test
    fun `stop resets to OFF from every state`() {
        for (target in State.values()) {
            val fresh = VoiceStateMachine()
            driveFreshTo(fresh, target)
            val result = fresh.stop()
            assertTrue(result is TransitionResult.Applied)
            assertEquals(State.OFF, fresh.state)
            assertFalse(fresh.isActive())
        }
    }

    @Test
    fun `endSession resets to ARMED from every state`() {
        for (target in State.values()) {
            val fresh = VoiceStateMachine()
            driveFreshTo(fresh, target)
            val result = fresh.endSession()
            assertTrue(result is TransitionResult.Applied)
            assertEquals(State.ARMED, fresh.state)
        }
    }

    @Test
    fun `stop and endSession bump the generation`() {
        val g0 = fsm.currentGeneration
        fsm.stop()
        assertTrue(fsm.currentGeneration > g0)

        val g1 = fsm.currentGeneration
        fsm.endSession()
        assertTrue(fsm.currentGeneration > g1)
    }

    // ── generation-awareness: stale async callbacks are rejected ───────

    @Test
    fun `a transition using a superseded generation is rejected, not applied`() {
        fsm.transition(State.ARMED)
        val staleGen = fsm.beginGeneration()  // e.g. a LiveKit connect starts here
        fsm.stop()                            // user backs out — supersedes staleGen

        val result = fsm.transition(State.CONNECTING, staleGen)
        assertTrue(result is TransitionResult.StaleGeneration)
        assertEquals(State.OFF, fsm.state)  // stop()'s result must not be overwritten
    }

    @Test
    fun `a transition using the current generation still succeeds`() {
        fsm.transition(State.ARMED)
        val gen = fsm.beginGeneration()
        val result = fsm.transition(State.CONNECTING, gen)
        assertTrue(result is TransitionResult.Applied)
    }

    @Test
    fun `stale generation result reports both the requested and current generation`() {
        fsm.transition(State.ARMED)
        val staleGen = fsm.beginGeneration()
        fsm.stop()
        val result = fsm.transition(State.CONNECTING, staleGen) as TransitionResult.StaleGeneration
        assertEquals(staleGen, result.requested)
        assertEquals(fsm.currentGeneration, result.current)
    }

    // ── onTransition callback ────────────────────────────────────────────

    @Test
    fun `onTransition fires with correct from-to pairs, including resets`() {
        val seen = mutableListOf<Pair<State, State>>()
        fsm.onTransition = { from, to -> seen.add(from to to) }

        fsm.transition(State.ARMED)
        fsm.transition(State.LISTENING)
        fsm.stop()

        assertEquals(
            listOf(State.OFF to State.ARMED, State.ARMED to State.LISTENING, State.LISTENING to State.OFF),
            seen,
        )
    }

    @Test
    fun `onTransition does not fire for a rejected transition`() {
        var fired = false
        fsm.onTransition = { _, _ -> fired = true }
        fsm.transition(State.THINKING)  // illegal from OFF
        assertFalse(fired)
    }

    @Test
    fun `onTransition does not fire for a stale-generation transition`() {
        fsm.transition(State.ARMED)
        val staleGen = fsm.beginGeneration()
        fsm.stop()
        var fired = false
        fsm.onTransition = { _, _ -> fired = true }
        fsm.transition(State.CONNECTING, staleGen)
        assertFalse(fired)
    }

    // ── helpers ──────────────────────────────────────────────────────────

    /** Drives [fsm] through the shortest legal path from OFF to [target]. */
    private fun driveTo(target: State) = driveFreshTo(fsm, target)

    private fun driveFreshTo(machine: VoiceStateMachine, target: State) {
        val path = listOf(
            State.OFF, State.ARMED, State.CONNECTING, State.LISTENING,
            State.USER_SPEAKING, State.THINKING, State.ASSISTANT_SPEAKING,
        )
        val targetIndex = path.indexOf(target)
        for (i in 1..targetIndex) {
            machine.transition(path[i])
        }
    }
}
