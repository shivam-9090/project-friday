import QtQuick
import "Theme.js" as Theme

// Procedural voice waveform. Energy scales with `mode`; redraws on a timer.
Item {
    id: root
    property string mode: "listening"
    property color accent: Theme.accentIdle
    property real phase: 0
    readonly property real energy: mode === "speaking" ? 1.0
                                 : mode === "thinking" ? 0.55
                                 : mode === "listening" ? 0.3 : 0.08

    Timer {
        interval: 33; running: true; repeat: true
        onTriggered: { root.phase += 0.35; cv.requestPaint() }
    }

    Canvas {
        id: cv
        anchors.fill: parent
        antialiasing: true
        onPaint: {
            var ctx = getContext("2d"); ctx.reset()
            var n = 48, gap = width / n, mid = height / 2
            ctx.fillStyle = root.accent
            for (var i = 0; i < n; i++) {
                var seed = Math.sin(i * 0.7 + root.phase) * Math.cos(i * 0.31 - root.phase * 0.6)
                var h = (0.12 + Math.abs(seed) * root.energy) * height
                ctx.globalAlpha = 0.45 + 0.45 * Math.abs(seed)
                ctx.fillRect(i * gap + 1, mid - h / 2, gap - 2, h)
            }
        }
    }
}
