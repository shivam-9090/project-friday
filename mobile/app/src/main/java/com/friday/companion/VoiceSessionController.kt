package com.friday.companion

/**
 * Owns the voice session end-to-end: the single [VoiceStateMachine], and
 * the decision of which backend — the local Android SpeechRecognizer/TTS
 * fallback ([VoiceManager]) or the continuous LiveKit media path
 * ([RealtimeMediaClient]) — is active at any given time.
 *
 * Before this, that decision and the resulting state were split across
 * VoiceManager's own informal string states, RealtimeMediaClient's
 * separate State enum, and FridayService's ad hoc callback wiring between
 * them (media.onState calling voice.setCentralMediaActive(...)). This is
 * the "sole microphone/session owner" from
 * mobile/IMPLEMENTATION_TRACKER.md's M1 release gate.
 *
 * Side-effecting actions (actually starting/stopping the real backends)
 * are injected as plain callbacks rather than this class depending on
 * VoiceManager / RealtimeMediaClient directly — so the decision logic
 * here (which event causes which action and which state transition) is
 * fully unit-testable without Android, LiveKit, or Robolectric.
 * FridayService is expected to construct this with the real callbacks and
 * wire VoiceManager's / RealtimeMediaClient's own event callbacks into
 * this controller's onXxx methods, replacing its current direct wiring.
 *
 * NOTE — integration gap, tracked in IMPLEMENTATION_TRACKER.md M1: the
 * LiveKit path does not yet emit an explicit "agent audio started/stopped
 * playing" signal (subscribed audio just renders automatically today), so
 * [onAssistantReplyWithAudio] / [onAssistantSpeechDone] are ready to
 * receive that signal once it exists (e.g. a durable "agent_speaking" /
 * "agent_done" control event) but nothing calls them for the LiveKit path
 * yet — only the local-fallback path is fully wired end-to-end today.
 */
class VoiceSessionController(
    private val fsm: VoiceStateMachine = VoiceStateMachine(),
    /** True = use RealtimeMediaClient (LiveKit); false = use VoiceManager (local). */
    private val useCentralMedia: () -> Boolean = { true },
    private val startMedia: () -> Unit = {},
    private val stopMedia: () -> Unit = {},
    private val startLocalListening: () -> Unit = {},
    private val stopLocalListening: () -> Unit = {},
    private val speakLocally: (String) -> Unit = {},
    private val cutAssistantAudio: () -> Unit = {},
    /** Idle session timeout: if the session sits in LISTENING (armed,
     * nobody talking) for this long, [endSession] fires automatically —
     * "go back to sleep" after a while of silence. 0 disables it (the
     * default): no caller passes a scheduler either, so this is opt-in. */
    private val idleTimeoutMs: Long = 0L,
    /** One-shot delayed callback, e.g. Handler.postDelayed — invoke [action]
     * after [delayMs]. Whatever is scheduled must be cancellable via
     * [cancelIdleTimeout]; a plain no-op default matches idleTimeoutMs=0. */
    private val scheduleIdleTimeout: (delayMs: Long, action: () -> Unit) -> Unit = { _, _ -> },
    private val cancelIdleTimeout: () -> Unit = {},
) {
    val state: VoiceStateMachine.State get() = fsm.state

    /** External state-change notifications (e.g. FridayService updating the
     * UI/notification). Internal bookkeeping (the idle timer) is wired
     * directly to the fsm below and does not go through this field, so
     * setting it can never silently break that bookkeeping. */
    var onStateChanged: ((VoiceStateMachine.State, VoiceStateMachine.State) -> Unit)? = null

    init {
        fsm.onTransition = { from, to ->
            if (to == VoiceStateMachine.State.LISTENING) resetIdleTimer() else cancelIdleTimeout()
            onStateChanged?.invoke(from, to)
        }
    }

    /** The generation the currently-armed backend attempt was started
     * under — events from a superseded attempt (e.g. a LiveKit connect
     * that resolves after [stop] or [endSession] already fired) are
     * rejected by the underlying [VoiceStateMachine] rather than
     * corrupting state. */
    private var mediaGeneration: Int = fsm.currentGeneration

    private fun resetIdleTimer() {
        cancelIdleTimeout()
        if (idleTimeoutMs > 0) {
            scheduleIdleTimeout(idleTimeoutMs) { onIdleTimeout() }
        }
    }

    /** Only ends the session if still genuinely idle (LISTENING) when the
     * timer fires — a stale timer callback from a state we've since left
     * (e.g. the user started talking right before the deadline) must not
     * cut off an active turn. */
    private fun onIdleTimeout() {
        if (fsm.state == VoiceStateMachine.State.LISTENING) endSession()
    }

    // ── session lifecycle ───────────────────────────────────────────────

    /** Turn conversational mode on: OFF -> ARMED, then arm whichever
     * backend is configured. No-op if already on. */
    fun start() {
        if (fsm.state != VoiceStateMachine.State.OFF) return
        fsm.transition(VoiceStateMachine.State.ARMED)
        armBackend()
    }

    /** Turn conversational mode off entirely and stop both backends. */
    fun stop() {
        fsm.stop()
        stopMedia()
        stopLocalListening()
    }

    /** Session timeout, or "go to sleep" while conversational mode stays
     * enabled: back to ARMED (wake word required again), backend re-armed. */
    fun endSession() {
        fsm.endSession()
        armBackend()
    }

    private fun armBackend() {
        mediaGeneration = fsm.beginGeneration()
        if (useCentralMedia()) startMedia() else startLocalListening()
    }

    // ── events from RealtimeMediaClient (LiveKit) ───────────────────────

    fun onMediaConnecting() {
        fsm.transition(VoiceStateMachine.State.CONNECTING, mediaGeneration)
    }

    fun onMediaListening() {
        if (fsm.state != VoiceStateMachine.State.CONNECTING) return
        fsm.transition(VoiceStateMachine.State.LISTENING, mediaGeneration)
    }

    // ── events from VoiceManager (local SpeechRecognizer fallback) ─────

    /** The local backend has no connect phase — it goes straight from
     * ARMED to LISTENING (the fsm's ARMED -> LISTENING edge exists
     * specifically for this path; LiveKit instead goes through
     * [onMediaConnecting] first). */
    fun onLocalListening() {
        fsm.transition(VoiceStateMachine.State.LISTENING, mediaGeneration)
    }

    /** Media failed (connect error, or a live session dropped). Resets to
     * ARMED — a fresh generation, so any late callback from the dead
     * attempt is rejected — and falls back to the local backend rather
     * than leaving the session with nothing listening at all. */
    fun onMediaFailed() {
        fsm.endSession()
        stopMedia()
        startLocalListening()
    }

    // ── events from whichever backend is actually listening ────────────

    /** Speech onset detected — from LISTENING, a normal turn start; from
     * ASSISTANT_SPEAKING, this IS the barge-in: cut assistant audio first,
     * then take the turn. Ignored (rejected by the fsm) from any other
     * state, e.g. a stray VAD blip while still THINKING. */
    fun onUserSpeechDetected() {
        if (fsm.state == VoiceStateMachine.State.ASSISTANT_SPEAKING) {
            cutAssistantAudio()
            fsm.bargeIn()
            return
        }
        fsm.transition(VoiceStateMachine.State.USER_SPEAKING)
    }

    /** The user's utterance was committed as a turn and sent for a reply. */
    fun onTurnCommitted() {
        fsm.transition(VoiceStateMachine.State.THINKING)
    }

    /** A reply arrived that should be spoken. For the local backend this
     * actually triggers TTS; for the central-media backend, audio arrives
     * as a subscribed LiveKit track (see class doc) — [text] is only used
     * in that case for logging/UI, not synthesis. */
    fun onAssistantReplyWithAudio(text: String) {
        val result = fsm.transition(VoiceStateMachine.State.ASSISTANT_SPEAKING)
        if (result is VoiceStateMachine.TransitionResult.Applied && !useCentralMedia()) {
            speakLocally(text)
        }
    }

    /** A reply arrived with no audio to play (text-only control-plane
     * delivery) — a terminal delivery in its own right, straight back to
     * listening rather than through ASSISTANT_SPEAKING. */
    fun onAssistantReplyWithoutAudio() {
        fsm.transition(VoiceStateMachine.State.LISTENING)
    }

    /** Assistant audio finished playing normally (not interrupted). */
    fun onAssistantSpeechDone() {
        fsm.transition(VoiceStateMachine.State.LISTENING)
    }

    /** The turn failed to deliver (network/timeout) — never leave the
     * state machine in THINKING; go back to LISTENING so the user isn't
     * stuck waiting on a turn that will never resolve. */
    fun onTurnDeliveryFailed() {
        fsm.transition(VoiceStateMachine.State.LISTENING)
    }
}
