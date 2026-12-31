package com.friday.companion

/**
 * The single, authoritative voice session state machine.
 *
 * States: OFF, ARMED, CONNECTING, LISTENING, USER_SPEAKING, THINKING,
 * ASSISTANT_SPEAKING — per mobile/IMPLEMENTATION_TRACKER.md's M1 release
 * gate. Before this, session/microphone state was split across
 * VoiceManager's own informal string states and RealtimeMediaClient's
 * separate State enum, coordinated ad hoc via callbacks in FridayService.
 * This is the "sole microphone/session owner" the tracker calls for — see
 * VoiceSessionController for the component that actually owns
 * VoiceManager + RealtimeMediaClient and drives this machine.
 *
 * Framework-free by design (no Android/coroutines dependency) so it is
 * fully unit-testable and can be driven by any real transport without
 * this class knowing anything about SpeechRecognizer, TTS, or LiveKit.
 *
 * Generation-aware: every state-changing call takes the generation it
 * believes is current. A call whose generation has been superseded (a
 * stale async callback — e.g. a LiveKit connect that resolves after the
 * user already backed out, or a reply that arrives after a hard reset) is
 * rejected rather than corrupting the state. [stop] and [endSession] are
 * the only ways to advance the generation — they are the universal
 * "abort whatever was in flight" escapes, legal from any state.
 */
class VoiceStateMachine {

    enum class State {
        OFF, ARMED, CONNECTING, LISTENING, USER_SPEAKING, THINKING, ASSISTANT_SPEAKING
    }

    sealed class TransitionResult {
        data class Applied(val from: State, val to: State) : TransitionResult()
        data class Rejected(val from: State, val attempted: State, val reason: String) : TransitionResult()
        data class StaleGeneration(val requested: Int, val current: Int) : TransitionResult()
    }

    // from -> legal "to" states via a normal (non-reset) transition. stop()
    // and endSession() are deliberately NOT part of this map — they are
    // universal resets available from any state, kept distinct so a reset
    // is always an explicit, observable, generation-bumping event rather
    // than something that can blend into "normal flow" edges.
    private val edges: Map<State, Set<State>> = mapOf(
        State.OFF to setOf(State.ARMED),
        State.ARMED to setOf(State.CONNECTING, State.LISTENING),
        State.CONNECTING to setOf(State.LISTENING, State.ARMED),
        State.LISTENING to setOf(State.USER_SPEAKING, State.ARMED),
        State.USER_SPEAKING to setOf(State.THINKING, State.LISTENING),
        State.THINKING to setOf(State.ASSISTANT_SPEAKING, State.LISTENING),
        // ASSISTANT_SPEAKING -> USER_SPEAKING is barge-in; see [bargeIn].
        State.ASSISTANT_SPEAKING to setOf(State.LISTENING, State.USER_SPEAKING),
    )

    @Volatile
    var state: State = State.OFF
        private set

    @Volatile private var generation: Int = 0

    /** Fires (from, to) on every applied transition, including resets. */
    var onTransition: ((State, State) -> Unit)? = null

    val currentGeneration: Int get() = generation

    /** Starts a new logical session/turn without changing [state] — use
     * this to mint the generation token to hand to an async op (e.g. a
     * LiveKit connect attempt) before it begins, so a late callback from a
     * superseded attempt can be told apart from the current one. */
    @Synchronized
    fun beginGeneration(): Int {
        generation += 1
        return generation
    }

    @Synchronized
    fun transition(to: State, generation: Int = this.generation): TransitionResult {
        if (generation != this.generation) {
            return TransitionResult.StaleGeneration(generation, this.generation)
        }
        val from = state
        val legal = edges[from].orEmpty()
        if (to !in legal) {
            return TransitionResult.Rejected(from, to, "$from -> $to is not a legal transition")
        }
        state = to
        onTransition?.invoke(from, to)
        return TransitionResult.Applied(from, to)
    }

    /** Barge-in: the user interrupted assistant audio and is now speaking.
     * Only legal from ASSISTANT_SPEAKING — a named alias over [transition]
     * so callers never have to remember which state barge-in applies to. */
    fun bargeIn(generation: Int = this.generation): TransitionResult {
        if (state != State.ASSISTANT_SPEAKING) {
            return TransitionResult.Rejected(
                state, State.USER_SPEAKING,
                "barge-in is only legal from ASSISTANT_SPEAKING (was $state)",
            )
        }
        return transition(State.USER_SPEAKING, generation)
    }

    /** Hard reset: conversational mode off entirely. Always legal, from any
     * state — bumps the generation so any in-flight async work tied to the
     * old session (a pending connect, a pending reply) is invalidated. */
    @Synchronized
    fun stop(): TransitionResult {
        val from = state
        generation += 1
        state = State.OFF
        onTransition?.invoke(from, State.OFF)
        return TransitionResult.Applied(from, State.OFF)
    }

    /** Soft reset: back to ARMED (waiting for the wake word again) without
     * fully disabling conversational mode — e.g. session timeout, or "go to
     * sleep" while voice stays on. Always legal, from any state — bumps the
     * generation for the same reason [stop] does. */
    @Synchronized
    fun endSession(): TransitionResult {
        val from = state
        generation += 1
        state = State.ARMED
        onTransition?.invoke(from, State.ARMED)
        return TransitionResult.Applied(from, State.ARMED)
    }

    fun isActive(): Boolean = state != State.OFF
}
