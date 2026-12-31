import QtQuick
import "Theme.js" as Theme

// Premium glowing energy arcs. Built from layered strokes — a wide soft bloom,
// a mid glow, a saturated core, and a hot white inner filament — with round
// caps so the ends taper instead of looking like cut wire. Rotates in a groove.
Item {
    id: root
    property color accent: Theme.accentIdle
    property real rFrac: 0.77        // fraction of unit
    property real thickness: 8
    property int segs: 5
    property real gap: 0.2           // fraction of each slot left as a gap
    property int spinDuration: 16000
    property bool clockwise: true
    readonly property real unit: Math.min(width, height) / 2

    Canvas {
        id: cv; anchors.fill: parent; antialiasing: true
        onPaint: {
            var ctx = getContext("2d"); ctx.reset()
            var cx = width / 2, cy = height / 2, r = unit * root.rFrac
            var span = (Math.PI * 2) / root.segs, g = span * root.gap
            ctx.lineCap = "round"
            var a = root.accent
            var rs = Math.round(a.r * 255), gs = Math.round(a.g * 255), bs = Math.round(a.b * 255)
            function rgba(al) { return "rgba(" + rs + "," + gs + "," + bs + "," + al + ")" }

            for (var i = 0; i < root.segs; i++) {
                var s = i * span + g, e = (i + 1) * span - g
                var lead = (i % 2 === 0)            // alternate brighter "lead" arcs
                var k = lead ? 1.0 : 0.55

                // 1) wide soft outer bloom
                ctx.beginPath(); ctx.arc(cx, cy, r, s, e)
                ctx.lineWidth = root.thickness * 3.4; ctx.strokeStyle = rgba(0.08 * k); ctx.stroke()
                // 2) mid halo
                ctx.beginPath(); ctx.arc(cx, cy, r, s, e)
                ctx.lineWidth = root.thickness * 2.0; ctx.strokeStyle = rgba(0.20 * k); ctx.stroke()
                // 3) saturated core
                ctx.beginPath(); ctx.arc(cx, cy, r, s, e)
                ctx.lineWidth = root.thickness; ctx.strokeStyle = rgba(0.95 * k); ctx.stroke()
                // 4) hot white filament down the centre
                ctx.beginPath(); ctx.arc(cx, cy, r, s + 0.02, e - 0.02)
                ctx.lineWidth = Math.max(1, root.thickness * 0.32)
                ctx.strokeStyle = "rgba(255,255,255," + (0.8 * k) + ")"; ctx.stroke()
            }
        }
        Connections { target: root; function onAccentChanged() { cv.requestPaint() } }
    }

    RotationAnimator on rotation {
        from: root.clockwise ? 0 : 360
        to: root.clockwise ? 360 : 0
        duration: root.spinDuration
        loops: Animation.Infinite
        running: true
    }
}
