package com.friday.companion

import android.Manifest
import android.animation.ObjectAnimator
import android.animation.ValueAnimator
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.os.Build
import android.os.Bundle
import android.os.IBinder
import android.view.View
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch

/**
 * The "call FRIDAY" surface — a translucent voice overlay that appears over
 * WHATEVER you're doing (any app, even the lock screen) and starts listening
 * immediately. This is what makes her feel present everywhere:
 *
 *   • earbuds: the assistant gesture (tap-and-hold / triple-tap, whatever your
 *     buds map to "assistant") fires ACTION_ASSIST → this opens → she's live.
 *     Set FRIDAY as the default assistant app once (Settings → Default apps).
 *   • power-button long-press / corner swipe: same ASSIST route.
 *   • quick-settings tile and the floating bubble land here too.
 *
 * While open it's a full continuous conversation: she listens, you see your
 * words appear live, she answers in your earbuds, and the mic re-opens for the
 * follow-up. Tap anywhere to dismiss. Your normal Talk-mode preference is
 * restored on exit — this is a *session*, not a settings change.
 */
class TalkActivity : AppCompatActivity() {

    private lateinit var orb: View
    private lateinit var ring1: View
    private lateinit var ring2: View
    private lateinit var caption: TextView
    private lateinit var stateLabel: TextView
    private var wasConversational = false
    private var pulse: ObjectAnimator? = null

    private var service: FridayService? = null
    private var bound = false
    private var eventsJob: Job? = null
    private val connection = object : ServiceConnection {
        override fun onServiceConnected(name: ComponentName?, binder: IBinder?) {
            val svc = (binder as? FridayService.LocalBinder)?.getService() ?: return
            service = svc
            observeServiceEvents()
            wasConversational = Prefs(this@TalkActivity).conversational
            svc.setConversational(true)  // session: full back-and-forth while open
            setState("listening")
        }
        override fun onServiceDisconnected(name: ComponentName?) {
            service = null
        }
    }

    private fun observeServiceEvents() {
        eventsJob?.cancel()
        val svc = service ?: return
        eventsJob = lifecycleScope.launch {
            repeatOnLifecycle(Lifecycle.State.STARTED) {
                svc.events.collect { (kind, text) -> onEvent(kind, text) }
            }
        }
    }

    companion object {
        private const val C_IDLE = 0xFF46E6FF.toInt()
        private const val C_LISTEN = 0xFF52F2B6.toInt()
        private const val C_THINK = 0xFFFFC24A.toInt()
        private const val C_SPEAK = 0xFF5B8CFF.toInt()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_talk)
        // usable from the lock screen — she's an assistant, not just an app
        if (Build.VERSION.SDK_INT >= 27) {
            setShowWhenLocked(true); setTurnScreenOn(true)
        }
        orb = findViewById(R.id.talkOrb)
        ring1 = findViewById(R.id.talkRing1)
        ring2 = findViewById(R.id.talkRing2)
        caption = findViewById(R.id.talkCaption)
        stateLabel = findViewById(R.id.talkState)
        findViewById<View>(R.id.talkRoot).setOnClickListener { finish() }

        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            // first run: no mic yet — bounce through the main screen to grant it
            startActivity(Intent(this, MainActivity::class.java))
            finish(); return
        }

        // make sure the always-on service is up, then bind — onServiceConnected
        // is the "ready to talk" signal, replacing the old poll-until-
        // FridayService.instance-is-non-null loop.
        val svcIntent = Intent(this, FridayService::class.java)
        if (Build.VERSION.SDK_INT >= 26) startForegroundService(svcIntent) else startService(svcIntent)
        breathe()
        setState("connecting")
    }

    override fun onStart() {
        super.onStart()
        // BIND_AUTO_CREATE + call-time ownership — see MainActivity.bindToService
        // for why flags=0 silently broke the binding and leaked the connection.
        bound = true
        if (!bindService(Intent(this, FridayService::class.java), connection,
                         Context.BIND_AUTO_CREATE)) {
            runCatching { unbindService(connection) }
            bound = false
        }
    }

    override fun onStop() {
        // Restore whatever Talk-mode the user actually had — this was a
        // session, not a settings change. Must happen HERE, using the
        // still-bound `service`, not in onDestroy(): onStop() always runs
        // before onDestroy() in the normal lifecycle, so by the time
        // onDestroy() ran this reference was already null below and the
        // restore silently never fired.
        if (!isChangingConfigurations) {
            service?.setConversational(wasConversational)
        }
        eventsJob?.cancel()
        eventsJob = null
        if (bound) {
            unbindService(connection)
            bound = false
        }
        service = null
        super.onStop()
    }

    private fun onEvent(kind: String, text: String) {
        when (kind) {
            "partial" -> caption.text = text                     // words appear as you say them
            "heard" -> { caption.text = text; setState("thinking") }
            "state" -> if (text == "thinking") setState("thinking")
            "reply" -> { caption.text = text; setState("speaking") }
            "failure" -> { caption.text = text; setState("failed") }
            "vstate" -> when (text) {
                "listening" -> setState("listening")
                "speaking" -> setState("speaking")
                "idle" -> if (stateLabel.text != "thinking") setState("listening")
            }
        }
    }

    private fun setState(state: String) {
        stateLabel.text = state
        val c = when (state) {
            "listening" -> C_LISTEN
            "thinking" -> C_THINK
            "speaking" -> C_SPEAK
            "failed" -> 0xFFFF6B6B.toInt()
            else -> C_IDLE
        }
        val tint = ColorStateList.valueOf(c)
        orb.backgroundTintList = tint
        ring1.backgroundTintList = tint
        ring2.backgroundTintList = tint
        stateLabel.setTextColor(c)
        if (state == "listening") caption.text = ""
    }

    /** slow breathing pulse on the orb + expanding rings — she's *alive*. */
    private fun breathe() {
        pulse?.cancel()
        pulse = ObjectAnimator.ofFloat(orb, "scaleX", 1f, 1.08f).apply {
            duration = 1400; repeatMode = ValueAnimator.REVERSE
            repeatCount = ValueAnimator.INFINITE
            addUpdateListener { orb.scaleY = orb.scaleX }
            start()
        }
        ripple(ring1, 0)
        ripple(ring2, 900)
    }

    private fun ripple(v: View, delay: Long) {
        v.scaleX = 1f; v.scaleY = 1f; v.alpha = 0.55f
        v.animate().scaleX(1.75f).scaleY(1.75f).alpha(0f)
            .setStartDelay(delay).setDuration(1800)
            .withEndAction { if (!isDestroyed) ripple(v, 0) }.start()
    }
}
