package com.friday.companion

import android.animation.ValueAnimator
import android.content.Context
import android.graphics.*
import android.util.AttributeSet
import android.view.View
import android.view.animation.LinearInterpolator
import kotlin.math.*

/**
 * FRIDAY's state-reactive presence surface. The core is rendered live so voice
 * energy, listening, thinking and speaking feel like one continuous organism.
 */
class FridaySphereView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    enum class State { OFFLINE, ARMED, LISTENING, THINKING, SPEAKING }

    private val fill = Paint(Paint.ANTI_ALIAS_FLAG)
    private val stroke = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }
    private val clipPath = Path()
    private val fluidPath = Path()
    private var phase = 0f
    private var level = 0f
    private var targetLevel = 0f
    private var state = State.OFFLINE

    private val animator = ValueAnimator.ofFloat(0f, 1f).apply {
        duration = 7200L
        repeatCount = ValueAnimator.INFINITE
        interpolator = LinearInterpolator()
        addUpdateListener {
            phase = it.animatedFraction * TAU
            level += (targetLevel - level) * .16f
            invalidate()
        }
    }

    init {
        setLayerType(LAYER_TYPE_SOFTWARE, null)
        isClickable = true
    }

    fun setState(value: String) {
        state = when (value.lowercase()) {
            "armed", "waiting" -> State.ARMED
            "listening" -> State.LISTENING
            "thinking" -> State.THINKING
            "speaking" -> State.SPEAKING
            else -> State.OFFLINE
        }
        if (state == State.OFFLINE) targetLevel = 0f
        invalidate()
    }

    fun setAudioLevel(rmsDb: Float) {
        targetLevel = ((rmsDb + 2f) / 12f).coerceIn(0f, 1f)
    }

    private fun signalColor(): Int = when (state) {
        State.ARMED -> Color.rgb(118, 150, 255)
        State.LISTENING -> Color.rgb(104, 245, 192)
        State.THINKING -> Color.rgb(255, 196, 106)
        State.SPEAKING -> Color.rgb(117, 233, 255)
        State.OFFLINE -> Color.rgb(75, 95, 106)
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val cx = width * .5f
        val cy = height * .5f
        val size = min(width, height).toFloat()
        val c = signalColor()
        val active = if (state == State.OFFLINE) .25f else 1f
        val breath = sin(phase * .85f) * .018f
        val voice = level * .055f
        val radius = size * .255f * (1f + breath + voice)

        drawAtmosphere(canvas, cx, cy, radius, c, active)
        drawScanField(canvas, cx, cy, radius, c, active)
        drawCore(canvas, cx, cy, radius, c, active)
        drawOrbitNodes(canvas, cx, cy, radius, c, active)
    }

    private fun drawAtmosphere(canvas: Canvas, cx: Float, cy: Float, r: Float, c: Int, active: Float) {
        fill.shader = RadialGradient(
            cx, cy, r * 2.55f,
            intArrayOf(
                withAlpha(c, (72 * active).toInt()),
                withAlpha(c, (25 * active).toInt()),
                Color.TRANSPARENT
            ),
            floatArrayOf(0f, .48f, 1f),
            Shader.TileMode.CLAMP
        )
        canvas.drawCircle(cx, cy, r * 2.55f, fill)
        fill.shader = null

        stroke.strokeWidth = max(1f, width * .0024f)
        stroke.color = withAlpha(c, (34 * active).toInt())
        stroke.pathEffect = DashPathEffect(floatArrayOf(2f, 12f), phase * 22f)
        canvas.drawCircle(cx, cy, r * 1.78f, stroke)
        stroke.pathEffect = null
    }

    private fun drawScanField(canvas: Canvas, cx: Float, cy: Float, r: Float, c: Int, active: Float) {
        repeat(3) { index ->
            val ring = r * (1.28f + index * .19f + level * .025f)
            val oval = RectF(cx - ring, cy - ring * .57f, cx + ring, cy + ring * .57f)
            canvas.save()
            val direction = if (index % 2 == 0) 1f else -1f
            canvas.rotate(phase * 10f * direction + index * 57f, cx, cy)
            stroke.color = withAlpha(c, ((65 - index * 12) * active).toInt())
            stroke.strokeWidth = max(1.2f, width * .0032f)
            canvas.drawArc(oval, 20f + index * 28f, 190f + index * 17f, false, stroke)
            canvas.restore()
        }

        stroke.color = withAlpha(Color.WHITE, (24 * active).toInt())
        stroke.strokeWidth = max(1f, width * .0022f)
        canvas.drawLine(cx - r * 1.62f, cy, cx - r * 1.22f, cy, stroke)
        canvas.drawLine(cx + r * 1.22f, cy, cx + r * 1.62f, cy, stroke)
    }

    private fun drawCore(canvas: Canvas, cx: Float, cy: Float, r: Float, c: Int, active: Float) {
        clipPath.reset()
        clipPath.addCircle(cx, cy, r, Path.Direction.CW)

        fill.shader = RadialGradient(
            cx - r * .32f, cy - r * .38f, r * 1.6f,
            intArrayOf(
                withAlpha(Color.WHITE, (225 * active).toInt()),
                withAlpha(c, (238 * active).toInt()),
                Color.rgb(13, 31, 39),
                Color.rgb(4, 8, 12)
            ),
            floatArrayOf(0f, .18f, .62f, 1f),
            Shader.TileMode.CLAMP
        )
        fill.setShadowLayer(r * .23f, 0f, 0f, withAlpha(c, (120 * active).toInt()))
        canvas.drawCircle(cx, cy, r, fill)
        fill.clearShadowLayer()
        fill.shader = null

        canvas.save()
        canvas.clipPath(clipPath)
        repeat(4) { band ->
            fluidPath.reset()
            val yBase = cy - r * .48f + band * r * .32f
            val amplitude = r * (.055f + level * .075f + band * .008f)
            val steps = 42
            for (i in 0..steps) {
                val x = cx - r + (r * 2f * i / steps)
                val envelope = sin(Math.PI * i / steps).toFloat()
                val y = yBase + sin(phase * (1.6f + band * .11f) + i * .32f + band) * amplitude * envelope
                if (i == 0) fluidPath.moveTo(x, y) else fluidPath.lineTo(x, y)
            }
            stroke.color = withAlpha(if (band == 1) Color.WHITE else c, ((48 + band * 24) * active).toInt())
            stroke.strokeWidth = max(1.2f, width * (.0028f + band * .0007f))
            canvas.drawPath(fluidPath, stroke)
        }

        fill.shader = LinearGradient(
            cx, cy - r, cx, cy + r,
            intArrayOf(Color.TRANSPARENT, withAlpha(Color.BLACK, 120)),
            null,
            Shader.TileMode.CLAMP
        )
        canvas.drawCircle(cx, cy, r, fill)
        fill.shader = null
        canvas.restore()

        stroke.color = withAlpha(Color.WHITE, (88 * active).toInt())
        stroke.strokeWidth = max(1f, width * .0035f)
        canvas.drawCircle(cx, cy, r, stroke)

        stroke.color = withAlpha(c, (54 * active).toInt())
        stroke.strokeWidth = max(1f, width * .0022f)
        canvas.drawOval(RectF(cx - r * .72f, cy - r, cx + r * .72f, cy + r), stroke)
        canvas.drawOval(RectF(cx - r, cy - r * .42f, cx + r, cy + r * .42f), stroke)
    }

    private fun drawOrbitNodes(canvas: Canvas, cx: Float, cy: Float, r: Float, c: Int, active: Float) {
        fill.shader = null
        repeat(6) { i ->
            val direction = if (i % 2 == 0) 1f else -1f
            val angle = phase * direction * (.78f + i * .025f) + i * TAU / 6f
            val orbit = r * (1.32f + (i % 3) * .15f)
            val x = cx + cos(angle) * orbit
            val y = cy + sin(angle) * orbit * .58f
            val nodeR = max(1.8f, width * if (i == 0) .009f else .0052f)
            fill.color = withAlpha(if (i == 0) Color.WHITE else c, ((130 + (i % 2) * 70) * active).toInt())
            fill.setShadowLayer(nodeR * 2.8f, 0f, 0f, withAlpha(c, (140 * active).toInt()))
            canvas.drawCircle(x, y, nodeR, fill)
            fill.clearShadowLayer()
        }
    }

    private fun withAlpha(color: Int, alpha: Int): Int =
        Color.argb(alpha.coerceIn(0, 255), Color.red(color), Color.green(color), Color.blue(color))

    override fun onAttachedToWindow() {
        super.onAttachedToWindow()
        if (!animator.isStarted) animator.start()
    }

    override fun onDetachedFromWindow() {
        animator.cancel()
        super.onDetachedFromWindow()
    }

    override fun performClick(): Boolean {
        super.performClick()
        return true
    }

    companion object {
        private const val TAU = (Math.PI * 2.0).toFloat()
    }
}
