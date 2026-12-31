import QtQuick
import "Theme.js" as Theme

// Jarvis-style reactive voice orb. `state` drives color + motion:
//   listening (idle) → calm cyan, slow breathe
//   thinking         → amber, fast spin
//   speaking         → green, strong pulse
Item {
    id: root
    property string mode: "listening"
    property real phase: 0

    readonly property color accent: Theme.accentForMode(mode)
    readonly property real energy: mode === "speaking" ? 1.0
                                 : mode === "thinking" ? 0.6 : 0.28

    NumberAnimation on phase {
        from: 0; to: Math.PI * 2; duration: 4200
        loops: Animation.Infinite; running: true
    }
    onPhaseChanged: canvas.requestPaint()
    onModeChanged: canvas.requestPaint()

    Canvas {
        id: canvas
        anchors.fill: parent
        antialiasing: true
        onPaint: {
            var ctx = getContext("2d");
            ctx.reset();
            var cx = width / 2, cy = height / 2;
            var base = Math.min(width, height) * 0.30;
            var rings = 4;
            for (var i = 0; i < rings; i++) {
                var t = root.phase + i * 0.7;
                var wobble = Math.sin(t) * base * 0.12 * root.energy;
                var r = base + i * (base * 0.16) + wobble;
                ctx.beginPath();
                ctx.arc(cx, cy, r, 0, Math.PI * 2);
                ctx.lineWidth = (rings - i) * 2.2;
                ctx.globalAlpha = 0.10 + 0.18 * (1 - i / rings);
                ctx.strokeStyle = root.accent;
                ctx.stroke();
            }
            // glowing core
            var coreR = base * (0.55 + 0.12 * Math.sin(root.phase * 2) * root.energy);
            var g = ctx.createRadialGradient(cx, cy, coreR * 0.1, cx, cy, coreR);
            g.addColorStop(0, root.accent);
            g.addColorStop(1, "transparent");
            ctx.globalAlpha = 0.85;
            ctx.fillStyle = g;
            ctx.beginPath();
            ctx.arc(cx, cy, coreR, 0, Math.PI * 2);
            ctx.fill();
        }
    }
}
