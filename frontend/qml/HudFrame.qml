import QtQuick
import "Theme.js" as Theme

// A translucent HUD panel with cyan corner brackets and an optional title.
// Put content inside via the default `content` alias.
Item {
    id: root
    property string title: ""
    property color accent: Theme.accentIdle
    default property alias content: body.data

    Rectangle {
        anchors.fill: parent
        radius: 4
        color: "#0a121d"
        opacity: 0.55
        border.color: Qt.rgba(root.accent.r, root.accent.g, root.accent.b, 0.25)
        border.width: 1
    }

    // corner brackets
    Repeater {
        model: [
            { x: 0, y: 0, hx: 1, hy: 1 },
            { x: 1, y: 0, hx: -1, hy: 1 },
            { x: 0, y: 1, hx: 1, hy: -1 },
            { x: 1, y: 1, hx: -1, hy: -1 }
        ]
        Item {
            x: modelData.x * (root.width - 1)
            y: modelData.y * (root.height - 1)
            Rectangle { width: 14; height: 2; color: root.accent
                x: modelData.hx < 0 ? -14 : 0 }
            Rectangle { width: 2; height: 14; color: root.accent
                y: modelData.hy < 0 ? -14 : 0 }
        }
    }

    Text {
        id: titleText
        visible: root.title.length > 0
        text: root.title
        color: root.accent
        font.pixelSize: 11
        font.letterSpacing: 2
        font.family: "Consolas"
        x: 12; y: 8
    }

    Item {
        id: body
        anchors.fill: parent
        anchors.topMargin: root.title.length > 0 ? 28 : 12
        anchors.leftMargin: 12
        anchors.rightMargin: 12
        anchors.bottomMargin: 12
    }
}
