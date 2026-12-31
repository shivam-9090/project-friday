import QtQuick
import "Theme.js" as Theme

// The signature ring: glowing beveled CRYSTAL panels with copper-wound coils
// mounted over each one, plus hex bolts at the junctions. Everything is shaded
// with real gradients — crystals glow from within, copper reads as round wire
// with a specular sheen, metal cheeks catch a top-left light.
Item {
    id: root
    property color accent: Theme.accentIdle
    property int coils: 10
    property real spinDuration: 140000
    readonly property real unit: Math.min(width, height) / 2

    Canvas {
        id: cv
        anchors.fill: parent
        antialiasing: true
        onPaint: {
            var ctx = getContext("2d"); ctx.reset()
            var cx = width / 2, cy = height / 2
            var n = root.coils, step = Math.PI * 2 / n
            var rIn = unit * 0.50, rOut = unit * 0.84, midR = (rIn + rOut) / 2
            var ac = root.accent

            // 1) glowing crystal panels
            for (var i = 0; i < n; i++)
                drawPanel(ctx, cx, cy, i * step, rIn, rOut, step * 0.42 * 0.74, step * 0.42, ac)

            // 2) copper coils mounted over each panel
            for (var j = 0; j < n; j++) {
                var a = j * step
                ctx.save()
                ctx.translate(cx + Math.cos(a) * midR, cy + Math.sin(a) * midR)
                ctx.rotate(a + Math.PI / 2)
                drawCoil(ctx, (step * midR) * 0.31, (rOut - rIn) * 0.42)
                ctx.restore()
            }

            // 3) hex bolts at the outer junctions between panels
            for (var k = 0; k < n; k++) {
                var ba = k * step + step / 2
                drawHex(ctx, cx + Math.cos(ba) * (rOut - unit * 0.015),
                              cy + Math.sin(ba) * (rOut - unit * 0.015), unit * 0.019)
            }
        }

        // one glowing crystal trapezoid
        function drawPanel(ctx, cx, cy, a, rIn, rOut, ih, oh, ac) {
            var p1x = cx + Math.cos(a - ih) * rIn, p1y = cy + Math.sin(a - ih) * rIn
            var p2x = cx + Math.cos(a - oh) * rOut, p2y = cy + Math.sin(a - oh) * rOut
            var p3x = cx + Math.cos(a + oh) * rOut, p3y = cy + Math.sin(a + oh) * rOut
            var p4x = cx + Math.cos(a + ih) * rIn, p4y = cy + Math.sin(a + ih) * rIn
            ctx.beginPath()
            ctx.moveTo(p1x, p1y); ctx.lineTo(p2x, p2y); ctx.lineTo(p3x, p3y); ctx.lineTo(p4x, p4y)
            ctx.closePath()
            var midR = (rIn + rOut) / 2
            var mx = cx + Math.cos(a) * midR, my = cy + Math.sin(a) * midR
            var g = ctx.createRadialGradient(mx, my, 1, mx, my, (rOut - rIn) * 0.9)
            g.addColorStop(0.0, "rgba(240,253,255,1.0)")
            g.addColorStop(0.22, "rgba(202,245,255,0.98)")
            g.addColorStop(0.45, Qt.rgba(Math.min(1, ac.r + 0.30), Math.min(1, ac.g + 0.32), Math.min(1, ac.b + 0.18), 0.96))
            g.addColorStop(0.78, Qt.rgba(ac.r, ac.g, ac.b, 0.90))
            g.addColorStop(1.0, Qt.rgba(ac.r * 0.14, ac.g * 0.42, ac.b * 0.72, 0.55))
            ctx.fillStyle = g; ctx.fill()
            // bright beveled border
            ctx.lineWidth = Math.max(1, unit * 0.006); ctx.strokeStyle = "rgba(255,255,255,0.5)"; ctx.stroke()
            // dark inner edge for depth
            ctx.lineWidth = 1; ctx.strokeStyle = "rgba(0,18,36,0.55)"
            ctx.beginPath(); ctx.moveTo(p4x, p4y); ctx.lineTo(p1x, p1y); ctx.stroke()
            // specular streak
            ctx.globalAlpha = 0.45; ctx.strokeStyle = "rgba(255,255,255,0.9)"; ctx.lineWidth = 2
            ctx.beginPath()
            ctx.moveTo(cx + Math.cos(a - oh * 0.45) * (rOut - 3), cy + Math.sin(a - oh * 0.45) * (rOut - 3))
            ctx.lineTo(cx + Math.cos(a - ih * 0.45) * (rIn + 3), cy + Math.sin(a - ih * 0.45) * (rIn + 3))
            ctx.stroke(); ctx.globalAlpha = 1
        }

        // one copper-wound coil centred at origin, length 2L (y), width 2w (x)
        function drawCoil(ctx, w, L) {
            // dark metal housing with shaped cheeks
            var g = ctx.createLinearGradient(-w, 0, w, 0)
            g.addColorStop(0, "#080b0f"); g.addColorStop(0.18, "#2b323b")
            g.addColorStop(0.5, "#474f59"); g.addColorStop(0.82, "#222932"); g.addColorStop(1, "#06080c")
            ctx.fillStyle = g; roundRect(ctx, -w, -L, w * 2, L * 2, 3); ctx.fill()
            ctx.lineWidth = 1; ctx.strokeStyle = "rgba(255,255,255,0.22)"
            roundRect(ctx, -w, -L, w * 2, L * 2, 3); ctx.stroke()

            // copper windings — each turn a rounded wire (cylindrical gradient)
            var turns = Math.max(7, Math.floor(L / 3.0)), gap = (L * 2 - 8) / (turns - 1)
            for (var t = 0; t < turns; t++) {
                var y = -L + 4 + t * gap
                var cw = ctx.createLinearGradient(0, y - gap * 0.5, 0, y + gap * 0.5)
                cw.addColorStop(0, "#5c3013"); cw.addColorStop(0.45, "#e9933f")
                cw.addColorStop(0.6, "#ffca7a"); cw.addColorStop(1, "#4f2a12")
                ctx.strokeStyle = cw; ctx.lineWidth = Math.max(2, gap * 0.86); ctx.lineCap = "round"
                ctx.beginPath(); ctx.moveTo(-w + 2.5, y); ctx.lineTo(w - 2.5, y); ctx.stroke()
            }
            ctx.lineCap = "butt"
            // soft specular band across the coil (top-left light)
            var sp = ctx.createLinearGradient(-w, -L, w * 0.3, L * 0.2)
            sp.addColorStop(0, "rgba(255,230,190,0.0)"); sp.addColorStop(0.5, "rgba(255,235,205,0.30)")
            sp.addColorStop(1, "rgba(255,235,205,0.0)")
            ctx.fillStyle = sp; roundRect(ctx, -w, -L, w * 2, L * 2, 3); ctx.fill()
            // dark end caps + bolts
            ctx.fillStyle = "#090b0f"
            roundRect(ctx, -w - 1, -L - 2, w * 2 + 2, 5, 2); ctx.fill()
            roundRect(ctx, -w - 1, L - 3, w * 2 + 2, 5, 2); ctx.fill()
            drawHex(ctx, 0, -L + 1, Math.min(w * 0.55, 3.2))
            drawHex(ctx, 0, L - 1, Math.min(w * 0.55, 3.2))
        }

        // a metal hex bolt with a lit facet
        function drawHex(ctx, x, y, r) {
            ctx.beginPath()
            for (var i = 0; i < 6; i++) {
                var aa = Math.PI / 6 + i * Math.PI / 3
                var px = x + Math.cos(aa) * r, py = y + Math.sin(aa) * r
                i ? ctx.lineTo(px, py) : ctx.moveTo(px, py)
            }
            ctx.closePath()
            var hg = ctx.createLinearGradient(x - r, y - r, x + r, y + r)
            hg.addColorStop(0, "#eef3f8"); hg.addColorStop(0.5, "#98a2ab"); hg.addColorStop(1, "#454d56")
            ctx.fillStyle = hg; ctx.fill()
            ctx.lineWidth = 0.6; ctx.strokeStyle = "rgba(0,0,0,0.5)"; ctx.stroke()
        }

        function roundRect(ctx, x, y, w, h, r) {
            ctx.beginPath(); ctx.moveTo(x + r, y)
            ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r)
            ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath()
        }
        Connections { target: root; function onAccentChanged() { cv.requestPaint() } }
    }

    RotationAnimator on rotation {
        from: 0; to: 360; duration: root.spinDuration; loops: Animation.Infinite; running: true
    }
}
