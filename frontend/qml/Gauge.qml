import QtQuick
import "Theme.js" as Theme

// Circular arc gauge: a 270° track with a value arc + numeric readout.
Item {
    id: root
    property real value: 0          // 0..100
    property string label: ""
    property string suffix: "%"
    property color accent: Theme.accentIdle
    property real animated: 0

    Behavior on value { NumberAnimation { duration: 600; easing.type: Easing.OutCubic } }
    onValueChanged: { animated = value; cv.requestPaint() }
    onAccentChanged: cv.requestPaint()

    Canvas {
        id: cv
        anchors.fill: parent
        antialiasing: true
        onPaint: {
            var ctx = getContext("2d"); ctx.reset()
            var cx = width / 2, cy = height / 2
            var r = Math.min(width, height) / 2 - 6
            var start = Math.PI * 0.75, sweep = Math.PI * 1.5
            // track
            ctx.beginPath(); ctx.lineWidth = 5; ctx.lineCap = "round"
            ctx.strokeStyle = Qt.rgba(root.accent.r, root.accent.g, root.accent.b, 0.18)
            ctx.arc(cx, cy, r, start, start + sweep); ctx.stroke()
            // value
            var v = Math.max(0, Math.min(100, root.value)) / 100
            ctx.beginPath(); ctx.lineWidth = 5; ctx.lineCap = "round"
            ctx.strokeStyle = root.accent
            ctx.arc(cx, cy, r, start, start + sweep * v); ctx.stroke()
        }
    }

    Column {
        anchors.centerIn: parent
        spacing: 0
        Text {
            anchors.horizontalCenter: parent.horizontalCenter
            text: Math.round(root.value) + root.suffix
            color: "#e8f4ff"; font.pixelSize: Math.min(root.width, root.height) * 0.22
            font.family: "Consolas"; font.bold: true
        }
        Text {
            anchors.horizontalCenter: parent.horizontalCenter
            text: root.label; color: root.accent
            font.pixelSize: Math.min(root.width, root.height) * 0.12
            font.letterSpacing: 2; font.family: "Consolas"
        }
    }
}
