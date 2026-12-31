import QtQuick
import "Theme.js" as Theme

// Premium Mark-style arc reactor (2D, richly shaded):
//   • dark machined body with a brushed-metal outer rim, fine ticks and bolts
//   • a ring of glowing crystal panels + copper coils  (ReactorCoils)
//   • a bolted TURBINE hub ring with stator teeth and engraved marks
//   • a swirling blue-white core with bloom and a hot centre
// Energy/glow recolour with `mode`; metal & copper stay real.
Item {
    id: root
    property string mode: "listening"
    readonly property color accent: Theme.accentForMode(mode)
    readonly property real unit: Math.min(width, height) / 2

    // ── soft atmospheric halo ────────────────────────────────────────────────
    Rectangle {
        anchors.centerIn: parent
        width: unit * 2.1; height: width; radius: width / 2
        gradient: Gradient {
            GradientStop { position: 0.0; color: Qt.rgba(root.accent.r, root.accent.g, root.accent.b, 0.20) }
            GradientStop { position: 0.45; color: Qt.rgba(root.accent.r, root.accent.g, root.accent.b, 0.06) }
            GradientStop { position: 1.0; color: "transparent" }
        }
    }

    // ── machined body: base disc + brushed rim + ticks + bolts (static) ───────
    Canvas {
        id: body; anchors.fill: parent; antialiasing: true
        onPaint: {
            var ctx = getContext("2d"); ctx.reset()
            var cx = width / 2, cy = height / 2

            // domed dark-metal base disc
            var bg = ctx.createRadialGradient(cx - unit * 0.2, cy - unit * 0.25, unit * 0.1, cx, cy, unit * 0.99)
            bg.addColorStop(0, "#1c222a"); bg.addColorStop(0.6, "#0e1218"); bg.addColorStop(1, "#05070b")
            ctx.fillStyle = bg
            ctx.beginPath(); ctx.arc(cx, cy, unit * 0.985, 0, Math.PI * 2); ctx.fill()

            // brushed-metal outer rim (segment sheen)
            var ro = unit * 0.985, ri = unit * 0.86, n = 220, step = Math.PI * 2 / n
            for (var i = 0; i < n; i++) {
                var a = i * step
                var hi = Math.pow(Math.max(0, Math.sin(a + 0.6)), 3)        // primary highlight
                var lo = Math.max(0, Math.sin(a + 0.6 + Math.PI))            // opposite softer
                var l = 0.20 + 0.46 * hi + 0.14 * lo
                ctx.beginPath()
                ctx.arc(cx, cy, ro, a, a + step * 1.05); ctx.arc(cx, cy, ri, a + step * 1.05, a, true)
                ctx.closePath()
                ctx.fillStyle = "rgb(" + Math.floor(l * 196) + "," + Math.floor(l * 208) + "," + Math.floor(l * 230) + ")"
                ctx.fill()
            }
            // rim bevels
            ctx.lineWidth = Math.max(1, unit * 0.006); ctx.strokeStyle = "rgba(255,255,255,0.5)"
            ctx.beginPath(); ctx.arc(cx, cy, ro, 0, Math.PI * 2); ctx.stroke()
            ctx.strokeStyle = "rgba(0,0,0,0.7)"
            ctx.beginPath(); ctx.arc(cx, cy, ri, 0, Math.PI * 2); ctx.stroke()

            // engraved ticks on the rim
            for (var t = 0; t < 120; t++) {
                var ta = t / 120 * Math.PI * 2, lng = (t % 5 === 0)
                ctx.globalAlpha = lng ? 0.55 : 0.22; ctx.lineWidth = lng ? 2 : 1
                ctx.strokeStyle = root.accent
                var r1 = unit * (lng ? 0.875 : 0.89), r2 = unit * 0.96
                ctx.beginPath()
                ctx.moveTo(cx + Math.cos(ta) * r1, cy + Math.sin(ta) * r1)
                ctx.lineTo(cx + Math.cos(ta) * r2, cy + Math.sin(ta) * r2); ctx.stroke()
            }
            ctx.globalAlpha = 1

            // ring of bolts on the rim shoulder
            var nb = 24, rb = unit * 0.925
            for (var b = 0; b < nb; b++) {
                var ab = b / nb * Math.PI * 2
                hex(ctx, cx + Math.cos(ab) * rb, cy + Math.sin(ab) * rb, unit * 0.016)
            }
        }
        function hex(ctx, x, y, r) {
            ctx.beginPath()
            for (var i = 0; i < 6; i++) {
                var aa = Math.PI / 6 + i * Math.PI / 3
                var px = x + Math.cos(aa) * r, py = y + Math.sin(aa) * r
                i ? ctx.lineTo(px, py) : ctx.moveTo(px, py)
            }
            ctx.closePath()
            var hg = ctx.createLinearGradient(x - r, y - r, x + r, y + r)
            hg.addColorStop(0, "#e6ecf2"); hg.addColorStop(0.5, "#8c969f"); hg.addColorStop(1, "#3c444d")
            ctx.fillStyle = hg; ctx.fill()
            ctx.lineWidth = 0.6; ctx.strokeStyle = "rgba(0,0,0,0.55)"; ctx.stroke()
        }
        Connections { target: root; function onAccentChanged() { body.requestPaint() } }
    }

    // ── crystal panels + copper coils (slow spin) ────────────────────────────
    ReactorCoils { anchors.fill: parent; accent: root.accent; coils: 10; spinDuration: 150000 }

    // ── turbine hub ring (counter-spin, with stator teeth + marks) ───────────
    Item {
        anchors.fill: parent
        RotationAnimator on rotation { from: 360; to: 0; duration: 120000; loops: Animation.Infinite; running: true }
        Canvas {
            id: hub; anchors.fill: parent; antialiasing: true
            onPaint: {
                var ctx = getContext("2d"); ctx.reset()
                var cx = width / 2, cy = height / 2
                var ro = unit * 0.48, ri = unit * 0.33

                // dark metal annulus
                var ann = ctx.createRadialGradient(cx, cy, ri, cx, cy, ro)
                ann.addColorStop(0, "#161b22"); ann.addColorStop(0.5, "#262d36"); ann.addColorStop(1, "#0c1015")
                ctx.fillStyle = ann
                ctx.beginPath(); ctx.arc(cx, cy, ro, 0, Math.PI * 2)
                ctx.arc(cx, cy, ri, 0, Math.PI * 2, true); ctx.fill()

                // stator teeth — bright radial ribs with dark slots between
                var nt = 48, ts = Math.PI * 2 / nt
                for (var i = 0; i < nt; i++) {
                    var a = i * ts
                    ctx.beginPath()
                    ctx.arc(cx, cy, ro - unit * 0.012, a, a + ts * 0.5)
                    ctx.arc(cx, cy, ri + unit * 0.012, a + ts * 0.5, a, true)
                    ctx.closePath()
                    ctx.fillStyle = "rgba(180,200,225,0.16)"; ctx.fill()
                }

                // bevels
                ctx.lineWidth = Math.max(1, unit * 0.006)
                ctx.strokeStyle = "rgba(255,255,255,0.45)"
                ctx.beginPath(); ctx.arc(cx, cy, ro, 0, Math.PI * 2); ctx.stroke()
                ctx.strokeStyle = "rgba(0,0,0,0.8)"
                ctx.beginPath(); ctx.arc(cx, cy, ri, 0, Math.PI * 2); ctx.stroke()

                // bolts on the hub
                var nb = 16, rb = (ro + ri) / 2
                for (var b = 0; b < nb; b++) {
                    var ab = b / nb * Math.PI * 2
                    hex(ctx, cx + Math.cos(ab) * rb, cy + Math.sin(ab) * rb, unit * 0.014)
                }

                // engraved "II" marks at 4 cardinal points
                ctx.strokeStyle = "rgba(220,235,250,0.8)"; ctx.lineWidth = 2
                for (var m = 0; m < 4; m++) {
                    var am = m * Math.PI / 2
                    ctx.save()
                    ctx.translate(cx + Math.cos(am) * rb, cy + Math.sin(am) * rb)
                    ctx.rotate(am + Math.PI / 2)
                    ctx.beginPath(); ctx.moveTo(-3, -5); ctx.lineTo(-3, 5)
                    ctx.moveTo(3, -5); ctx.lineTo(3, 5); ctx.stroke()
                    ctx.restore()
                }
            }
            function hex(ctx, x, y, r) {
                ctx.beginPath()
                for (var i = 0; i < 6; i++) {
                    var aa = Math.PI / 6 + i * Math.PI / 3
                    var px = x + Math.cos(aa) * r, py = y + Math.sin(aa) * r
                    i ? ctx.lineTo(px, py) : ctx.moveTo(px, py)
                }
                ctx.closePath()
                var hg = ctx.createLinearGradient(x - r, y - r, x + r, y + r)
                hg.addColorStop(0, "#dfe6ec"); hg.addColorStop(0.5, "#828c95"); hg.addColorStop(1, "#363e46")
                ctx.fillStyle = hg; ctx.fill()
            }
            Connections { target: root; function onAccentChanged() { hub.requestPaint() } }
        }
    }

    // ── core ─────────────────────────────────────────────────────────────────
    Item {
        id: core
        anchors.centerIn: parent
        width: unit * 0.62; height: width

        // bloom + swirling spiral (rotates)
        Canvas {
            id: swirl; anchors.fill: parent; antialiasing: true
            onPaint: {
                var ctx = getContext("2d"); ctx.reset()
                var cx = width / 2, cy = height / 2, R = width * 0.5
                // bloom
                var g = ctx.createRadialGradient(cx, cy, 1, cx, cy, R)
                g.addColorStop(0, "white")
                g.addColorStop(0.30, Qt.rgba(Math.min(1, root.accent.r + 0.2), Math.min(1, root.accent.g + 0.25), 1, 0.95))
                g.addColorStop(0.65, Qt.rgba(root.accent.r, root.accent.g, root.accent.b, 0.55))
                g.addColorStop(1, Qt.rgba(root.accent.r, root.accent.g, root.accent.b, 0.0))
                ctx.fillStyle = g
                ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2); ctx.fill()
                // double spiral swirl
                for (var s = 0; s < 2; s++) {
                    ctx.beginPath()
                    var turns = 2.6, steps = 140
                    for (var k = 0; k <= steps; k++) {
                        var th = (k / steps) * turns * Math.PI * 2 + s * Math.PI
                        var rr = R * 0.42 * (k / steps)
                        var x = cx + Math.cos(th) * rr, y = cy + Math.sin(th) * rr
                        k === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)
                    }
                    ctx.strokeStyle = "rgba(255,255,255,0.5)"; ctx.lineWidth = 2; ctx.stroke()
                }
            }
            Connections { target: root; function onAccentChanged() { swirl.requestPaint() } }
            RotationAnimator on rotation {
                from: 0; to: 360
                duration: root.mode === "speaking" ? 8000 : 24000
                loops: Animation.Infinite; running: true
            }
        }

        // crisp ring + hot centre (static)
        Canvas {
            id: detail; anchors.fill: parent; antialiasing: true
            onPaint: {
                var ctx = getContext("2d"); ctx.reset()
                var cx = width / 2, cy = height / 2
                ctx.strokeStyle = "rgba(255,255,255,0.85)"; ctx.lineWidth = 2.5
                ctx.beginPath(); ctx.arc(cx, cy, width * 0.44, 0, Math.PI * 2); ctx.stroke()
                ctx.globalAlpha = 0.4; ctx.lineWidth = 1.4
                ctx.beginPath(); ctx.arc(cx, cy, width * 0.33, 0, Math.PI * 2); ctx.stroke()
                ctx.globalAlpha = 1
                // hot white centre
                var hc = ctx.createRadialGradient(cx, cy, 1, cx, cy, width * 0.20)
                hc.addColorStop(0, "white"); hc.addColorStop(0.6, "rgba(255,255,255,0.9)")
                hc.addColorStop(1, "rgba(255,255,255,0)")
                ctx.fillStyle = hc
                ctx.beginPath(); ctx.arc(cx, cy, width * 0.20, 0, Math.PI * 2); ctx.fill()
            }
            Connections { target: root; function onAccentChanged() { detail.requestPaint() } }
        }

        SequentialAnimation on scale {
            loops: Animation.Infinite
            NumberAnimation { from: 0.97; to: 1.04; duration: root.mode === "speaking" ? 440 : 1900; easing.type: Easing.InOutSine }
            NumberAnimation { from: 1.04; to: 0.97; duration: root.mode === "speaking" ? 440 : 1900; easing.type: Easing.InOutSine }
        }
    }
}
