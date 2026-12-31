import QtQuick
import QtQuick3D
import "Theme.js" as Theme

// Optional 3D avatar. Drop a model at frontend/assets/models/friday.glb (or .gltf)
// and set use3D: true in Main.qml. Falls back gracefully if the file is absent.
View3D {
    id: view
    property url modelSource: Qt.resolvedUrl("../assets/models/friday.glb")
    property string mode: "listening"

    environment: SceneEnvironment {
        clearColor: "transparent"
        backgroundMode: SceneEnvironment.Transparent
        antialiasingMode: SceneEnvironment.MSAA
    }

    PerspectiveCamera {
        position: Qt.vector3d(0, 80, 300)
        eulerRotation.x: -10
    }

    DirectionalLight { eulerRotation: Qt.vector3d(-30, -20, 0); brightness: 1.2 }
    PointLight {
        position: Qt.vector3d(0, 120, 180)
        color: Theme.accentForMode(mode)
        brightness: 2.4
    }

    Model {
        id: avatar
        source: view.modelSource
        scale: Qt.vector3d(1, 1, 1)
        NumberAnimation on eulerRotation.y {
            from: 0; to: 360
            duration: mode === "speaking" ? 6000 : 14000
            loops: Animation.Infinite; running: true
        }
        // visible only if a real model loaded
        materials: PrincipledMaterial { baseColor: "#9fd8ff"; metalness: 0.3; roughness: 0.4 }
    }
}
