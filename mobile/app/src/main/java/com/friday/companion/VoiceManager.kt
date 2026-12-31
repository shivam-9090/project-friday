package com.friday.companion

import android.content.Context
import android.content.Intent
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.speech.*
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import java.util.Locale

/**
 * Bluetooth-gated hands-free conversation manager.
 *
 * ARMED: earbuds are connected and only the local wake phrase is accepted.
 * ACTIVE: after "Friday", every follow-up is a turn until sleep/stand-down or
 * the Bluetooth microphone disconnects.
 *
 * SpeechRecognizer is the compatibility engine. A future sherpa-onnx keyword
 * detector can replace only the ARMED stage without changing this state contract.
 */
class VoiceManager(private val ctx: Context) : RecognitionListener, TextToSpeech.OnInitListener {

    var onCommand: ((String) -> Unit)? = null
    var onState: ((String) -> Unit)? = null
    var onPartial: ((String) -> Unit)? = null
    var onHeard: ((String) -> Unit)? = null
    var onLevel: ((Float) -> Unit)? = null
    /** Fires specifically at actual speech onset (onBeginningOfSpeech) —
     * distinct from the "listening"/"armed" strings pushed through
     * [onState], which don't distinguish "mic open, waiting" from "user is
     * now actually speaking." VoiceSessionController needs that
     * distinction to drive USER_SPEAKING (and barge-in) correctly. */
    var onSpeechStarted: (() -> Unit)? = null
    /** Fires when local TTS playback ends, successfully or via error —
     * VoiceSessionController needs this to know when ASSISTANT_SPEAKING is
     * genuinely over (as opposed to interrupted by barge-in, which the
     * controller already tracks separately via [interrupt]). */
    var onSpeechEnded: (() -> Unit)? = null
    var canUseMicrophone: () -> Boolean = { true }

    // Overwritten from Prefs.wakeWord by FridayService.onCreate() before
    // this ever matters at runtime — kept in sync as a sane fallback only.
    var wakeWord = "friday"
    @JvmField var conversational = false
    var requireWakeWord = true

    private var recognizer: SpeechRecognizer? = null
    private var tts: TextToSpeech? = null
    private var ttsReady = false
    private var listening = false
    private var speaking = false
    private var sessionActive = false
    private var oneShot = false
    private var errorStreak = 0
    private var centralMediaActive = false
    private val main = Handler(Looper.getMainLooper())

    fun init() {
        main.post {
            runCatching {
                tts = TextToSpeech(ctx, this)
                if (SpeechRecognizer.isRecognitionAvailable(ctx)) {
                    recognizer = SpeechRecognizer.createSpeechRecognizer(ctx).also {
                        it.setRecognitionListener(this)
                    }
                } else {
                    onState?.invoke("unavailable")
                }
            }.onFailure { onState?.invoke("unavailable") }
        }
    }

    override fun onInit(status: Int) {
        ttsReady = status == TextToSpeech.SUCCESS
        runCatching { tts?.language = Locale.US }
    }

    fun setConversational(on: Boolean) {
        conversational = on
        if (!on) {
            sessionActive = false
            stopListening()
        } else {
            startListening()
        }
    }

    fun setCentralMediaActive(active: Boolean) {
        centralMediaActive = active
        listening = false
        speaking = false
        runCatching { recognizer?.cancel() }
        runCatching { tts?.stop() }
        onState?.invoke(if (active) "listening" else "idle")
    }

    fun onAudioGateChanged(available: Boolean) {
        if (!available) {
            sessionActive = false
            listening = false
            runCatching { recognizer?.cancel() }
            runCatching { tts?.stop() }
            onState?.invoke("waiting_bluetooth")
        } else if (conversational) {
            onState?.invoke(if (sessionActive) "listening" else "armed")
            main.postDelayed({ startListening() }, 250)
        }
    }

    /** Deliberate UI/assistant gesture: accept one turn without a wake phrase. */
    fun talkOnce() {
        oneShot = true
        sessionActive = true
        startListening()
    }

    fun interrupt() {
        runCatching { tts?.stop() }
        speaking = false
        if (conversational) startListening()
    }

    /** A control-plane text fallback is a terminal delivery, even without TTS. */
    fun onReplyDeliveredWithoutAudio() {
        speaking = false
        listening = false
        scheduleRelisten()
    }

    /** Never leave the state machine in THINKING after transport failure. */
    fun onTurnDeliveryFailed(reason: String) {
        speaking = false
        listening = false
        onState?.invoke("failed")
        onPartial?.invoke(reason)
        scheduleRelisten()
    }

    fun endSession() {
        sessionActive = false
        onState?.invoke(if (canUseMicrophone()) "armed" else "waiting_bluetooth")
    }

    fun startListening() {
        if (centralMediaActive) return
        val r = recognizer ?: return
        if (!conversational && !oneShot) return
        if (!canUseMicrophone()) {
            onState?.invoke("waiting_bluetooth")
            return
        }
        if (listening || speaking) return

        listening = true
        onState?.invoke(if (sessionActive) "listening" else "armed")
        val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            putExtra(RecognizerIntent.EXTRA_LANGUAGE, "en-US")
            putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
            putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, true)
            putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_COMPLETE_SILENCE_LENGTH_MILLIS, 700L)
            putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_POSSIBLY_COMPLETE_SILENCE_LENGTH_MILLIS, 550L)
            putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_MINIMUM_LENGTH_MILLIS, 350L)
            putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 3)
        }
        main.post {
            runCatching { r.cancel() }
            runCatching { r.startListening(intent) }.onFailure {
                listening = false
                scheduleRelisten()
            }
        }
    }

    fun stopListening() {
        listening = false
        runCatching { recognizer?.cancel() }
        onState?.invoke("idle")
    }

    fun speak(text: String) {
        if (centralMediaActive) {
            // Normal agent audio arrives as a subscribed LiveKit track. A
            // control-plane text event must never be spoken a second time.
            onReplyDeliveredWithoutAudio()
            return
        }
        if (text.isBlank() || !ttsReady) {
            scheduleRelisten()
            return
        }
        speaking = true
        listening = false
        runCatching { recognizer?.cancel() }
        onState?.invoke("speaking")
        runCatching {
            tts?.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
                override fun onStart(utteranceId: String?) = Unit
                override fun onDone(utteranceId: String?) {
                    speaking = false
                    onSpeechEnded?.invoke()
                    scheduleRelisten()
                }
                @Suppress("OVERRIDE_DEPRECATION")
                override fun onError(utteranceId: String?) {
                    speaking = false
                    onSpeechEnded?.invoke()
                    scheduleRelisten()
                }
            })
            tts?.speak(text, TextToSpeech.QUEUE_FLUSH, null, "baymax")
        }.onFailure {
            speaking = false
            scheduleRelisten()
        }
    }

    private fun scheduleRelisten() {
        val next = when {
            !canUseMicrophone() -> "waiting_bluetooth"
            sessionActive -> "listening"
            else -> "armed"
        }
        onState?.invoke(next)
        if ((conversational || oneShot) && !speaking && canUseMicrophone()) {
            main.postDelayed({ startListening() }, 140)
        }
    }

    override fun onResults(results: Bundle?) {
        listening = false
        errorStreak = 0
        val candidates = results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION).orEmpty()
        handle(candidates.firstOrNull()?.trim().orEmpty())
    }

    override fun onPartialResults(partialResults: Bundle?) {
        val text = partialResults?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
            ?.firstOrNull()?.trim().orEmpty()
        if (text.isNotEmpty()) {
            onPartial?.invoke(text)
            if (!sessionActive && containsWake(text)) onState?.invoke("wake_detected")
        }
    }

    override fun onError(error: Int) {
        listening = false
        if ((conversational || oneShot) && !speaking && canUseMicrophone()) {
            errorStreak = minOf(errorStreak + 1, 6)
            val delay = 220L * (1 shl minOf(errorStreak - 1, 3))
            main.postDelayed({ startListening() }, delay)
        } else {
            scheduleRelisten()
        }
    }

    private fun containsWake(text: String): Boolean =
        WakeWordMatcher.containsWake(text, wakeWord)

    private fun handle(text: String) {
        if (text.isBlank()) {
            scheduleRelisten()
            return
        }
        if (!sessionActive && requireWakeWord) {
            val stripped = WakeWordMatcher.stripWake(text, wakeWord)
            if (stripped == null) {
                scheduleRelisten()
                return
            }
            sessionActive = true
            onState?.invoke("wake_detected")
            val command = stripped.trim().trimStart(',', '.', ':', '-', '!')
            if (command.isBlank()) {
                onHeard?.invoke(wakeWord)
                onState?.invoke("listening")
                scheduleRelisten()
                return
            }
            deliver(command)
            return
        }

        val command = if (WakeWordMatcher.startsWithWake(text, wakeWord)) {
            WakeWordMatcher.dropLeadingWake(text, wakeWord).trim().trimStart(',', '.', ':', '-', '!')
        } else text

        if (command.lowercase(Locale.US) in setOf(
                "go to sleep", "sleep", "stand down", "stop listening", "that's all"
            )) {
            oneShot = false
            endSession()
            scheduleRelisten()
            return
        }
        deliver(command)
    }

    private fun deliver(command: String) {
        if (command.isBlank()) {
            scheduleRelisten()
            return
        }
        onState?.invoke("thinking")
        onHeard?.invoke(command)
        onCommand?.invoke(command)
        if (oneShot) oneShot = false
    }

    override fun onRmsChanged(rmsdB: Float) { onLevel?.invoke(rmsdB) }
    override fun onReadyForSpeech(params: Bundle?) = Unit
    override fun onBeginningOfSpeech() {
        onState?.invoke("listening")
        onSpeechStarted?.invoke()
    }
    override fun onBufferReceived(buffer: ByteArray?) = Unit
    override fun onEndOfSpeech() = Unit
    override fun onEvent(eventType: Int, params: Bundle?) = Unit

    fun shutdown() {
        main.removeCallbacksAndMessages(null)
        runCatching { recognizer?.destroy() }
        runCatching { tts?.stop(); tts?.shutdown() }
    }
}
