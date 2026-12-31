import QtQuick
import QtQuick.Controls
import QtQuick.Window
import "Theme.js" as Theme

ApplicationWindow {
    id: win
    width: Math.min(1380, Screen.width)
    height: Math.min(916, Screen.height)
    minimumWidth: 720
    minimumHeight: 480
    visible: true
    title: "FRIDAY"
    color: Theme.background

    property string mode: "loading"
    property string operatingMode: "LOCAL"
    property bool ready: false
    property bool use3D: false             // 2D ArcReactor (the good one). 3D Reactor3D.qml kept for reference.
    property color accent: Theme.accentForMode(mode)
    property real cpu: 0
    property real ram: 0
    property real gpu: 0
    property real vramUsed: 0
    property real vramTotal: 0
    property real temp: 0
    // vision / eye
    property bool eyeOn: false
    property string eyeSource: ""
    property bool ambientOn: false
    property string eyeBase: ""
    property bool connected: false        // websocket link to the backend
    property bool mobileConnected: false  // a real phone is on the /ws control plane
    property int mobileDeviceCount: 0
    readonly property string fontMono: "DejaVu Sans Mono"

    property var setup: ({gpu: "", brain: "", voice: "", eyes: ""})

    Component.onCompleted: { eyeBase = bridge.eyeUrl(); setup = JSON.parse(bridge.setup()) }

    Connections {
        target: bridge
        function onEvent(kind, data) {
            if (kind === "heard") { chat.append({who: "you", body: data}); if (win.mode === "loading") win.mode = "listening" }
            else if (kind === "reply") { chat.append({who: "friday", body: data}); win.mode = "speaking" }
            else if (kind === "state") { win.mode = data; if (data === "idle") micBtn.on = false; else if (data !== "loading") micBtn.on = true }
            else if (kind === "ready") { win.connected = true; win.ready = true; win.mode = "listening"; micBtn.on = true; statusText.text = "online — say \"friday …\" or type" }
            else if (kind === "connection") {
                win.connected = (data === "online")
                if (!win.connected) {
                    win.ready = false
                    win.mode = "loading"
                    micBtn.on = false
                    statusText.text = "voice backend offline — start run_backend.sh"
                }
            }
            else if (kind === "error") { statusText.text = "⚠ " + data; chat.append({who: "system", body: data}) }
            else if (kind === "info") {
                statusText.text = data
            }
            else if (kind === "eye") { win.eyeOn = (data !== "off"); win.eyeSource = (data === "off" ? "" : data) }
            else if (kind === "ambient") win.ambientOn = (data === "1")
            else if (kind === "operating_mode") win.operatingMode = data
            else if (kind === "device_status") {
                try {
                    var status = JSON.parse(data)
                    win.mobileConnected = !!status.connected
                    win.mobileDeviceCount = status.count || 0
                } catch (error) {
                    win.mobileConnected = false
                    win.mobileDeviceCount = 0
                }
            }
        }
        function onMetrics(c, r, g, vu, vt, t) {
            win.cpu = c; win.ram = r; win.gpu = g; win.vramUsed = vu; win.vramTotal = vt; win.temp = t
        }
        function onGlobeUpdated(text) {
            globeText.text = text
        }
    }
    function send() { var t = input.text.trim(); if (t.length) { bridge.sendText(t); input.text = "" } }

    // Design coordinates stay at 1380x916, then the complete surface scales
    // as one unit for smaller monitors, resizing and display scaling.
    Item {
        id: stage
        width: 1380; height: 916
        transformOrigin: Item.TopLeft   // x and y below count from the corner, not the middle
        scale: Math.min(win.width / width, win.height / height)
        x: (win.width - width * scale) / 2
        y: (win.height - height * scale) / 2
    // ── background: grid + scanline ────────────────────────────────────────
    Rectangle {
        anchors.fill: parent
        gradient: Gradient {
            GradientStop { position: 0.0; color: Theme.background }
            GradientStop { position: 1.0; color: Theme.backgroundRaised }
        }
    }
    Canvas {
        id: grid; anchors.fill: parent; opacity: 0.12
        onPaint: {
            var ctx = getContext("2d"); ctx.reset()
            ctx.strokeStyle = win.accent; ctx.lineWidth = 1
            for (var x = 0; x < width; x += 44) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, height); ctx.stroke() }
            for (var y = 0; y < height; y += 44) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(width, y); ctx.stroke() }
        }
        Connections { target: win; function onAccentChanged() { grid.requestPaint() } }
    }
    Rectangle { width: parent.width; height: 2; color: win.accent; opacity: 0.06
        NumberAnimation on y { from: 0; to: stage.height; duration: 7000; loops: Animation.Infinite; running: true } }

    // ── center reactor ─────────────────────────────────────────────────────
    Loader {
        id: reactor
        width: 540; height: 540
        x: (stage.width - width) / 2
        y: (stage.height - height) / 2 - 16
        source: win.use3D ? "Reactor3D.qml" : "ArcReactor.qml"
        onStatusChanged: if (status === Loader.Error && win.use3D) {  // 3D failed → fall back to 2D
            console.log("Reactor3D failed to load, falling back to 2D")
            win.use3D = false
        }
        Binding { target: reactor.item; property: "mode"; value: win.mode; when: reactor.item !== null }
    }
    Text {
        anchors.horizontalCenter: reactor.horizontalCenter
        y: reactor.y + reactor.height + 24   // clear gap below the reactor rings
        text: win.mode === "speaking" ? "S P E A K I N G" : win.mode === "thinking" ? "P R O C E S S I N G"
            : win.mode === "listening" ? "L I S T E N I N G" : win.mode === "loading" ? "I N I T I A L I Z I N G" : "S T A N D B Y"
        color: win.accent; font.pixelSize: 15; font.letterSpacing: 4; font.family: win.fontMono; font.bold: true
    }

    // ── top bar ────────────────────────────────────────────────────────────
    Row { x: 26; y: 18; spacing: 14
        Text { text: "F R I D A Y"; color: win.accent; font.pixelSize: 26; font.letterSpacing: 8; font.bold: true; font.family: win.fontMono }
        Text { anchors.verticalCenter: parent.verticalCenter; text: "// local assistant"; color: Theme.textMuted; font.pixelSize: 12; font.family: win.fontMono }
        // backend link indicator
        Row { anchors.verticalCenter: parent.verticalCenter; spacing: 5
            Rectangle { width: 9; height: 9; radius: 5; anchors.verticalCenter: parent.verticalCenter
                color: win.connected ? Theme.accentSpeaking : Theme.danger }
            Text { anchors.verticalCenter: parent.verticalCenter
                text: win.connected ? "backend online" : "backend offline — start run_backend.sh"
                color: win.connected ? Theme.accentSpeaking : Theme.danger; font.pixelSize: 11; font.family: win.fontMono }
        }
        // mobile companion app link indicator — a real phone on the /ws
        // control plane, distinct from this HUD's own connection above.
        Row { anchors.verticalCenter: parent.verticalCenter; spacing: 5
            Rectangle { width: 9; height: 9; radius: 5; anchors.verticalCenter: parent.verticalCenter
                color: win.mobileConnected ? Theme.accentIdle : Theme.textMuted }
            Text { anchors.verticalCenter: parent.verticalCenter
                text: win.mobileConnected
                    ? (win.mobileDeviceCount > 1 ? "mobile linked (" + win.mobileDeviceCount + ")" : "mobile linked")
                    : "mobile not connected"
                color: win.mobileConnected ? Theme.accentIdle : Theme.textMuted; font.pixelSize: 11; font.family: win.fontMono }
        }
    }
    Column { anchors.right: parent.right; anchors.rightMargin: 26; y: 16
        Text { id: clock; anchors.right: parent.right; color: Theme.textPrimary; font.pixelSize: 22; font.family: win.fontMono
            Timer { interval: 1000; running: true; repeat: true; triggeredOnStart: true
                onTriggered: { var d = new Date(); clock.text = Qt.formatTime(d, "hh:mm:ss"); dateText.text = Qt.formatDate(d, "ddd dd MMM yyyy").toLowerCase() } } }
        Text { id: dateText; anchors.right: parent.right; color: Theme.textMuted; font.pixelSize: 12; font.family: win.fontMono }
    }

    // ── LEFT COLUMN ────────────────────────────────────────────────────────
    HudFrame {
        title: "SYSTEM"; accent: win.accent
        x: 24; y: 92; width: 300; height: 150
        Row { anchors.centerIn: parent; spacing: 10
            Gauge { width: 84; height: 84; label: "CPU"; value: win.cpu; accent: win.accent }
            Gauge { width: 84; height: 84; label: "RAM"; value: win.ram; accent: win.accent }
            Gauge { width: 84; height: 84; label: "GPU"; value: win.gpu; accent: win.accent }
        }
    }
    HudFrame {
        title: "GPU // " + win.setup.gpu; accent: win.accent
        x: 24; y: 256; width: 300; height: 104
        Column { anchors.fill: parent; spacing: 10
            Row { spacing: 8
                Text { text: "VRAM"; color: win.accent; font.pixelSize: 12; font.family: win.fontMono; width: 52 }
                Text { color: Theme.textSecondary; font.pixelSize: 12; font.family: win.fontMono
                    text: win.vramTotal > 0 ? (win.vramUsed/1024).toFixed(1) + " / " + (win.vramTotal/1024).toFixed(0) + " GB   " + Math.round(win.temp) + "°C" : "n/a" } }
            Rectangle { width: parent.width; height: 8; radius: 4; color: Qt.rgba(win.accent.r, win.accent.g, win.accent.b, 0.15)
                Rectangle { height: parent.height; radius: 4; color: win.accent
                    width: parent.width * (win.vramTotal > 0 ? win.vramUsed / win.vramTotal : 0)
                    Behavior on width { NumberAnimation { duration: 600 } } } }
            Text { color: Theme.textMuted; font.pixelSize: 11; font.family: win.fontMono
                text: "util " + Math.round(win.gpu) + "%   temp " + Math.round(win.temp) + " celsius" }
        }
    }
    HudFrame {
        title: "TELEMETRY"; accent: win.accent
        x: 24; y: 374; width: 300; height: 124
        Column { anchors.fill: parent; spacing: 3
            Text { text: "cpu load"; color: Theme.textMuted; font.pixelSize: 10; font.family: win.fontMono }
            MiniGraph { width: parent.width; height: 24; value: win.cpu; accent: win.accent }
            Text { text: "gpu load"; color: Theme.textMuted; font.pixelSize: 10; font.family: win.fontMono }
            MiniGraph { width: parent.width; height: 24; value: win.gpu; accent: win.accent }
        }
    }
    HudFrame {
        title: "AGENT"; accent: win.accent
        x: 24; y: 512; width: 300; height: 140
        Column { anchors.fill: parent; spacing: 6
            Repeater {
                model: [["brain",win.setup.brain],["voice",win.setup.voice],["memory","notes + profile"],["eyes",win.setup.eyes],["mode",win.operatingMode],["state",win.mode]]
                Row { spacing: 8
                    Text { text: modelData[0]; color: win.accent; font.pixelSize: 11; font.family: win.fontMono; width: 56 }
                    Text { text: modelData[1]; color: Theme.textSecondary; font.pixelSize: 11; font.family: win.fontMono } }
            }
        }
    }

    // ── EYE / VISION panel (live camera + screen preview) ───────────────────
    HudFrame {
        title: "EYE // VISION"; accent: win.accent
        x: 24; y: 666; width: 300; height: 230
        Column {
            anchors.fill: parent; spacing: 7
            Rectangle {
                id: eyeBox
                width: parent.width; height: 150; radius: 4; color: Theme.panel
                border.color: Qt.rgba(win.accent.r, win.accent.g, win.accent.b, 0.3); clip: true
                property bool hasFrame: false
                property int front: 0   // which buffer is currently shown

                // double-buffered: load the next frame into the hidden Image, then
                // swap — so the feed never blanks to "connecting" between frames.
                Image {
                    id: eyeA; anchors.fill: parent; anchors.margins: 2
                    fillMode: Image.PreserveAspectFit; cache: false; asynchronous: true
                    opacity: eyeBox.front === 0 ? 1 : 0
                    onStatusChanged: if (status === Image.Ready) { eyeBox.front = 0; eyeBox.hasFrame = true }
                }
                Image {
                    id: eyeB; anchors.fill: parent; anchors.margins: 2
                    fillMode: Image.PreserveAspectFit; cache: false; asynchronous: true
                    opacity: eyeBox.front === 1 ? 1 : 0
                    onStatusChanged: if (status === Image.Ready) { eyeBox.front = 1; eyeBox.hasFrame = true }
                }
                Rectangle {  // live dot
                    visible: win.eyeOn && eyeBox.hasFrame; width: 8; height: 8; radius: 4; color: Theme.recording; x: 8; y: 8
                    SequentialAnimation on opacity { loops: Animation.Infinite
                        NumberAnimation { from: 1; to: 0.2; duration: 700 }
                        NumberAnimation { from: 0.2; to: 1; duration: 700 } }
                }
                Text {
                    visible: !win.eyeOn || !eyeBox.hasFrame
                    anchors.centerIn: parent
                    text: win.eyeOn ? "connecting…" : "eye closed"
                    color: Theme.textMuted; font.pixelSize: 12; font.family: win.fontMono
                }
                Timer {  // load next frame into the back buffer
                    interval: 90; running: win.eyeOn; repeat: true
                    onTriggered: {
                        var u = win.eyeBase + "?t=" + Date.now()
                        if (eyeBox.front === 0) eyeB.source = u; else eyeA.source = u
                    }
                }
                Connections {
                    target: win
                    function onEyeOnChanged() { if (!win.eyeOn) { eyeBox.hasFrame = false; eyeA.source=""; eyeB.source="" } }
                }
            }
            Row {
                spacing: 6
                Repeater {
                    model: [["CAMERA","camera"],["SCREEN","screen"]]
                    Rectangle {
                        width: 84; height: 26; radius: 13
                        property bool sel: win.eyeOn && win.eyeSource === modelData[1]
                        color: sel ? win.accent : "transparent"; border.color: win.accent; border.width: 1
                        Text { anchors.centerIn: parent; text: modelData[0]; font.pixelSize: 10; font.bold: true
                            font.family: win.fontMono; color: sel ? Theme.background : win.accent }
                        MouseArea { anchors.fill: parent; enabled: win.ready
                            onClicked: { if (parent.sel) bridge.setEye("off"); else bridge.setEye(modelData[1]) } }
                    }
                }
                Rectangle {
                    width: 92; height: 26; radius: 13
                    color: win.ambientOn ? win.accent : "transparent"; border.color: win.accent; border.width: 1
                    Text { anchors.centerIn: parent; text: win.ambientOn ? "● WATCHING" : "○ WATCH"; font.pixelSize: 10; font.bold: true
                        font.family: win.fontMono; color: win.ambientOn ? Theme.background : win.accent }
                    MouseArea { anchors.fill: parent; enabled: win.ready
                        onClicked: bridge.setAmbient(!win.ambientOn) }
                }
            }
        }
    }

    // ── RIGHT COLUMN ───────────────────────────────────────────────────────
    HudFrame {
        id: globePanel
        visible: bridge.hasGlobe()   // optional extra: without it the chat takes the space
        title: "GLOBE // EARTH"; accent: win.accent
        anchors.right: parent.right; anchors.rightMargin: 24
        y: 92; width: 320; height: 230
        Text {
            id: globeText
            anchors.centerIn: parent
            text: "Initializing globe..."
            textFormat: Text.PlainText
            color: win.accent
            font.family: "Courier"
            font.pixelSize: 7
            horizontalAlignment: Text.AlignLeft
            verticalAlignment: Text.AlignVCenter
            lineHeight: 0.85
        }
    }

    HudFrame {
        title: "CONVERSATION"; accent: win.accent
        anchors.right: parent.right; anchors.rightMargin: 24
        y: globePanel.visible ? 336 : 92; width: 320; height: 896 - y
        Column {
            anchors.fill: parent; spacing: 8
            Text {
                id: statusText
                width: parent.width
                text: "booting…"
                color: Theme.textSubtle
                font.pixelSize: 11
                font.family: win.fontMono
                wrapMode: Text.Wrap
            }
            Rectangle {
                width: parent.width; height: 1; color: win.accent; opacity: 0.12
            }
            ListView {
                id: chatView
                width: parent.width; height: parent.height - statusText.height - 30
                clip: true; spacing: 9
                model: ListModel { id: chat }
                onCountChanged: positionViewAtEnd()
                delegate: Item {
                    width: chatView.width; height: bubble.height + 2
                    Rectangle {
                        id: bubble
                        anchors.right: who === "you" ? parent.right : undefined
                        anchors.left: who === "you" ? undefined : parent.left
                        width: col.width + 20; height: col.height + 14; radius: 7
                        color: who === "you" ? Theme.userBubble : who === "system" ? Theme.systemBubble : Theme.assistantBubble
                        border.width: 1
                        border.color: who === "friday" ? win.accent : who === "you" ? Theme.userBorder : Theme.systemBorder
                        Column {
                            id: col; x: 10; y: 7; spacing: 2
                            width: Math.max(whoLbl.implicitWidth, Math.min(txt.implicitWidth, chatView.width * 0.72))
                            Text { id: whoLbl; text: who; color: who === "you" ? Theme.userLabel : win.accent; font.pixelSize: 9; font.bold: true; font.family: win.fontMono }
                            Text { id: txt; text: body; color: Theme.textBody; width: parent.width; wrapMode: Text.Wrap; font.pixelSize: 13 }
                        }
                    }
                }
            }
        }
    }

    // ── BOTTOM: input bar (centered, clear of reactor) ─────────────────────
    Row {
        x: 340; width: stage.width - 340 - 360
        anchors.bottom: parent.bottom; anchors.bottomMargin: 26; height: 48; spacing: 10
        Rectangle {
            id: micBtn; width: 120; height: 48; radius: 24
            property bool on: false
            color: on ? win.accent : "transparent"; border.color: win.accent; border.width: 1.5
            enabled: win.ready; opacity: win.ready ? 1 : 0.4
            Text { anchors.centerIn: parent; text: micBtn.on ? "● MIC ON" : "○ MIC"; color: micBtn.on ? Theme.background : win.accent; font.bold: true; font.pixelSize: 13; font.family: win.fontMono }
            MouseArea { anchors.fill: parent; enabled: win.ready; onClicked: { micBtn.on = !micBtn.on; bridge.setListening(micBtn.on) } }
        }
        Rectangle {
            width: parent.width - 120 - 96 - 20; height: 48; radius: 24
            color: Theme.input; border.color: Qt.rgba(win.accent.r, win.accent.g, win.accent.b, 0.4)
            TextField {
                id: input; anchors.fill: parent; anchors.leftMargin: 10; anchors.rightMargin: 10
                enabled: win.ready; verticalAlignment: Text.AlignVCenter
                placeholderText: win.ready ? "type a command…" : "booting friday…"
                color: Theme.textPrimary; font.pixelSize: 14; font.family: win.fontMono
                background: Item {}
                onAccepted: win.send()
            }
        }
        Rectangle {
            width: 96; height: 48; radius: 24; color: win.accent
            enabled: win.ready; opacity: win.ready ? 1 : 0.4
            Text { anchors.centerIn: parent; text: "SEND"; color: Theme.background; font.bold: true; font.pixelSize: 13; font.family: win.fontMono }
            MouseArea { anchors.fill: parent; enabled: win.ready; onClicked: win.send() }
        }
    }
    }
}
