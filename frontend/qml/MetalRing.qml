import QtQuick

// A spinning brushed-metal annulus. Spun-metal sheen comes from per-segment
// lightness that varies with angle (two opposing highlights), plus bright/dark
// bevel edges and optional radial notches for a turbine/gear look.
Item {
    id: root
    property real rOuter: 0.9      // fraction of unit (half the min dimension)
    property real rInner: 0.8
    property int segments: 200
    property real brightness: 1.0  // overall metal lightness multiplier
    property real blueTint: 1.0    // >1 = cooler steel
    property int notches: 0        // dark radial grooves
    property real notchWidth: 0.18 // fraction of a notch slot that is groove
    property int spinDuration: 32000
    property bool clockwise: true
    readonly property real unit: Math.min(width, height) / 2

    Canvas {
        id: cv
        anchors.fill: parent
        antialiasing: true
        onPaint: {
            var ctx = getContext("2d"); ctx.reset()
            var cx = width / 2, cy = height / 2
            var ro = unit * root.rOuter, ri = unit * root.rInner
            var n = root.segments, step = Math.PI * 2 / n
            for (var i = 0; i < n; i++) {
                var a0 = i * step, a1 = a0 + step * 1.04, a = a0 + step / 2
                // spun-metal: sharp primary highlight + softer secondary
                var hi = Math.pow(Math.max(0, Math.sin(a * 2 + 0.7)), 3)
                var lo = Math.max(0, Math.sin(a * 2 + 0.7 + Math.PI))
                var l = (0.26 + 0.40 * hi + 0.16 * lo) * root.brightness
                var r = Math.min(255, Math.floor(l * 200))
                var g = Math.min(255, Math.floor(l * 212))
                var b = Math.min(255, Math.floor(l * 232 * root.blueTint))
                ctx.beginPath()
                ctx.arc(cx, cy, ro, a0, a1)
                ctx.arc(cx, cy, ri, a1, a0, true)
                ctx.closePath()
                ctx.fillStyle = "rgb(" + r + "," + g + "," + b + ")"
                ctx.fill()
            }
            // notches (mechanical grooves)
            if (root.notches > 0) {
                var nn = root.notches, ns = Math.PI * 2 / nn
                ctx.fillStyle = "rgba(2,6,12,0.85)"
                for (var k = 0; k < nn; k++) {
                    var c = k * ns
                    ctx.beginPath()
                    ctx.arc(cx, cy, ro + 1, c - ns * root.notchWidth / 2, c + ns * root.notchWidth / 2)
                    ctx.arc(cx, cy, ri - 1, c + ns * root.notchWidth / 2, c - ns * root.notchWidth / 2, true)
                    ctx.closePath(); ctx.fill()
                }
            }
            // bevel edges: bright outer, dark inner (reads as a raised lip)
            var lw = Math.max(1, unit * 0.005)
            ctx.lineWidth = lw; ctx.strokeStyle = "rgba(255,255,255,0.55)"
            ctx.beginPath(); ctx.arc(cx, cy, ro, 0, Math.PI * 2); ctx.stroke()
            ctx.strokeStyle = "rgba(0,0,0,0.65)"
            ctx.beginPath(); ctx.arc(cx, cy, ri, 0, Math.PI * 2); ctx.stroke()
        }
    }

    RotationAnimator on rotation {
        from: root.clockwise ? 0 : 360
        to: root.clockwise ? 360 : 0
        duration: root.spinDuration
        loops: Animation.Infinite
        running: true
    }
}
