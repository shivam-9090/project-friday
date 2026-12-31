import QtQuick
import "Theme.js" as Theme

// Scrolling line graph. Samples `value` (0..100) on a timer and draws a filled
// trend line — the little telemetry plots from the reference HUD.
Item {
    id: root
    property real value: 0
    property color accent: Theme.accentIdle
    property int maxN: 64
    property var hist: []

    Timer {
        interval: 700; running: true; repeat: true
        onTriggered: {
            hist.push(Math.max(0, Math.min(100, root.value)))
            if (hist.length > maxN) hist.shift()
            cv.requestPaint()
        }
    }

    Canvas {
        id: cv; anchors.fill: parent; antialiasing: true
        onPaint: {
            var ctx = getContext("2d"); ctx.reset()
            var n = hist.length
            // baseline grid
            ctx.strokeStyle = Qt.rgba(root.accent.r, root.accent.g, root.accent.b, 0.12)
            ctx.lineWidth = 1
            for (var gy = 0.25; gy < 1; gy += 0.25) {
                ctx.beginPath(); ctx.moveTo(0, height * gy); ctx.lineTo(width, height * gy); ctx.stroke()
            }
            if (n < 2) return
            var dx = width / (maxN - 1)
            function px(i) { return i * dx }
            function py(v) { return height - (v / 100) * height }
            // fill
            ctx.beginPath(); ctx.moveTo(px(0), height)
            for (var i = 0; i < n; i++) ctx.lineTo(px(i), py(hist[i]))
            ctx.lineTo(px(n - 1), height); ctx.closePath()
            var grd = ctx.createLinearGradient(0, 0, 0, height)
            grd.addColorStop(0, Qt.rgba(root.accent.r, root.accent.g, root.accent.b, 0.35))
            grd.addColorStop(1, "transparent")
            ctx.fillStyle = grd; ctx.fill()
            // line
            ctx.beginPath()
            for (var j = 0; j < n; j++) { var x = px(j), y = py(hist[j]); j === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y) }
            ctx.strokeStyle = root.accent; ctx.lineWidth = 1.6; ctx.stroke()
        }
        Connections { target: root; function onAccentChanged() { cv.requestPaint() } }
    }
}
