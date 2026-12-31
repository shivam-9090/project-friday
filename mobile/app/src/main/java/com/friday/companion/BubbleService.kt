package com.friday.companion

import android.app.Service
import android.content.Intent
import android.graphics.PixelFormat
import android.os.Build
import android.os.IBinder
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.WindowManager
import android.view.animation.LinearInterpolator
import android.widget.FrameLayout
import android.widget.ImageView
import androidx.core.content.ContextCompat
import java.lang.ref.WeakReference
import kotlin.math.abs

/**
 * A draggable floating FRIDAY bubble (chat-head) shown over every app. Tap it to
 * talk (one hands-free turn); it glows while listening / speaking. Drag to move.
 * Lets boss talk to FRIDAY from anywhere without opening the app.
 */
class BubbleService : Service() {

    companion object {
        private var instance = WeakReference<BubbleService>(null)
        /** Called by FridayService to reflect voice state without leaking the Service. */
        fun setState(state: String) { instance.get()?.applyState(state) }
    }

    private lateinit var wm: WindowManager
    private var bubble: FrameLayout? = null
    private var icon: ImageView? = null
    private lateinit var lp: WindowManager.LayoutParams

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        instance = WeakReference(this)
        if (bubble == null) addBubble()
        return START_STICKY
    }

    private fun dp(v: Int) = (v * resources.displayMetrics.density).toInt()

    private fun addBubble() {
        wm = getSystemService(WINDOW_SERVICE) as WindowManager
        val size = dp(58)
        val container = FrameLayout(this).apply { setBackgroundResource(R.drawable.bubble_fab) }
        val iv = ImageView(this).apply {
            setImageResource(R.drawable.ic_mic)
            val pad = dp(15); setPadding(pad, pad, pad, pad)
        }
        container.addView(iv, FrameLayout.LayoutParams(size, size))
        icon = iv
        bubble = container

        val type = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O)
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
        else @Suppress("DEPRECATION") WindowManager.LayoutParams.TYPE_PHONE

        lp = WindowManager.LayoutParams(
            size, size, type,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE,
            PixelFormat.TRANSLUCENT
        ).apply { gravity = Gravity.TOP or Gravity.START; x = dp(16); y = dp(220) }

        attachTouch(container)
        try { wm.addView(container, lp) } catch (_: Exception) {}
        pulse(container)
    }

    private var downX = 0f; private var downY = 0f
    private var startX = 0; private var startY = 0
    private var moved = false

    private fun attachTouch(v: View) {
        v.setOnTouchListener { _, e ->
            when (e.action) {
                MotionEvent.ACTION_DOWN -> {
                    downX = e.rawX; downY = e.rawY; startX = lp.x; startY = lp.y; moved = false; true
                }
                MotionEvent.ACTION_MOVE -> {
                    val dx = (e.rawX - downX).toInt(); val dy = (e.rawY - downY).toInt()
                    if (abs(dx) > dp(6) || abs(dy) > dp(6)) moved = true
                    lp.x = startX + dx; lp.y = startY + dy
                    try { wm.updateViewLayout(v, lp) } catch (_: Exception) {}
                    true
                }
                MotionEvent.ACTION_UP -> {
                    if (!moved) v.performClick()
                    true
                }
                else -> false
            }
        }
        v.setOnClickListener {
            try {
                startActivity(Intent(this, TalkActivity::class.java)
                    .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
            } catch (_: Exception) {
                FridayService.instance?.toggleConversational()
            }
        }
    }

    private fun pulse(v: View) {
        v.animate().scaleX(1.06f).scaleY(1.06f).setDuration(1200)
            .setInterpolator(LinearInterpolator())
            .withEndAction {
                v.animate().scaleX(1f).scaleY(1f).setDuration(1200).withEndAction { pulse(v) }.start()
            }.start()
    }

    fun applyState(state: String) {
        val c = ContextCompat.getColor(this, when (state) {
            "listening" -> R.color.ok
            "speaking" -> R.color.accent_blue
            else -> R.color.accent
        })
        icon?.post { icon?.setColorFilter(c) }
    }

    override fun onDestroy() {
        try { bubble?.let { wm.removeView(it) } } catch (_: Exception) {}
        bubble = null; instance.clear()
        super.onDestroy()
    }
}
