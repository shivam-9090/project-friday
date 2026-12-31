import QtQuick
import QtQuick3D
import "Theme.js" as Theme

// A real 3D arc reactor (QtQuick3D): dark housing disc, a ring of 12 copper-wound
// coil blocks with actual depth, a bolted metal inner ring, and a glowing core.
// Tilted so you see the 3D depth (like the CAD render); slow spin.
Item {
    id: root
    property string mode: "listening"
    readonly property color accent: Theme.accentForMode(mode)

    View3D {
        anchors.fill: parent
        environment: SceneEnvironment {
            clearColor: "transparent"
            backgroundMode: SceneEnvironment.Transparent
            antialiasingMode: SceneEnvironment.MSAA
            antialiasingQuality: SceneEnvironment.High
        }

        PerspectiveCamera { position: Qt.vector3d(0, 50, 470); eulerRotation.x: -6; fieldOfView: 50 }

        DirectionalLight { eulerRotation: Qt.vector3d(-35, -25, 0); brightness: 1.25 }
        DirectionalLight { eulerRotation: Qt.vector3d(20, 165, 0); brightness: 0.45 }
        PointLight {       // the core's own glow lighting the coils
            position: Qt.vector3d(0, 0, 120); brightness: 90
            color: root.accent; quadraticFade: 0.0009
        }

        Node {
            id: tilt
            eulerRotation.x: 22                       // tilt to reveal depth

            // ── spinning assembly (housing + coils + rings) ──
            Node {
                id: spin
                NumberAnimation on eulerRotation.z {
                    from: 0; to: 360
                    duration: root.mode === "speaking" ? 28000 : 75000
                    loops: Animation.Infinite; running: true
                }

                // base dark disc
                Model {
                    source: "#Cylinder"; eulerRotation.x: 90
                    scale: Qt.vector3d(3.4, 0.16, 3.4); position: Qt.vector3d(0, 0, -10)
                    materials: PrincipledMaterial { baseColor: "#13161b"; metalness: 0.85; roughness: 0.55 }
                }
                // outer brushed-metal rim
                Model {
                    source: "#Cylinder"; eulerRotation.x: 90
                    scale: Qt.vector3d(3.74, 0.30, 3.74); position: Qt.vector3d(0, 0, -6)
                    materials: PrincipledMaterial {
                        baseColorMap: Texture { source: "../assets/textures/metal.png" }
                        baseColor: "#474e57"; metalness: 0.96; roughness: 0.3
                    }
                }
                // inner metal hub ring
                Model {
                    source: "#Cylinder"; eulerRotation.x: 90
                    scale: Qt.vector3d(1.55, 0.36, 1.55); position: Qt.vector3d(0, 0, 6)
                    materials: PrincipledMaterial { baseColor: "#5a626b"; metalness: 0.96; roughness: 0.26 }
                }

                // 12 copper coils (real boxes with depth)
                Repeater3D {
                    model: 12
                    Node {
                        eulerRotation.z: index * 30
                        // dark housing
                        Model {
                            source: "#Cube"; position: Qt.vector3d(120, 0, 10)
                            scale: Qt.vector3d(0.74, 0.5, 0.52)
                            materials: PrincipledMaterial { baseColor: "#0f1216"; metalness: 0.8; roughness: 0.55 }
                        }
                        // copper winding block on the front
                        Model {
                            source: "#Cube"; position: Qt.vector3d(120, 0, 30)
                            scale: Qt.vector3d(0.66, 0.42, 0.2)
                            materials: PrincipledMaterial {
                                baseColorMap: Texture { source: "../assets/textures/copper.png" }
                                metalness: 0.85; roughness: 0.42
                            }
                        }
                        // outer bolt
                        Model {
                            source: "#Sphere"; position: Qt.vector3d(152, 0, 34); scale: Qt.vector3d(0.075, 0.075, 0.075)
                            materials: PrincipledMaterial { baseColor: "#cfd6dd"; metalness: 1.0; roughness: 0.2 }
                        }
                    }
                }

                // bolts around the hub ring
                Repeater3D {
                    model: 24
                    Model {
                        source: "#Sphere"
                        position: Qt.vector3d(Math.cos(index * Math.PI / 12) * 72,
                                              Math.sin(index * Math.PI / 12) * 72, 18)
                        scale: Qt.vector3d(0.045, 0.045, 0.045)
                        materials: PrincipledMaterial { baseColor: "#0a0c10"; metalness: 0.9; roughness: 0.45 }
                    }
                }
            }

            // ── glowing core (steady, doesn't spin) ──
            Model {       // outer glow disc
                source: "#Cylinder"; eulerRotation.x: 90
                scale: Qt.vector3d(1.05, 0.12, 1.05); position: Qt.vector3d(0, 0, 14)
                materials: PrincipledMaterial {
                    baseColor: root.accent; lighting: PrincipledMaterial.NoLighting
                    emissiveFactor: Qt.vector3d(root.accent.r * 0.8, root.accent.g * 0.8, root.accent.b * 0.8)
                }
            }
            Model {       // hot white center
                source: "#Cylinder"; eulerRotation.x: 90
                scale: Qt.vector3d(0.6, 0.14, 0.6); position: Qt.vector3d(0, 0, 18)
                materials: PrincipledMaterial {
                    baseColor: "#ffffff"; lighting: PrincipledMaterial.NoLighting
                    emissiveFactor: Qt.vector3d(0.95, 0.98, 1.0)
                }
            }
            // gentle breathing
            SequentialAnimation on scale {
                loops: Animation.Infinite
                Vector3dAnimation { from: Qt.vector3d(0.99,0.99,0.99); to: Qt.vector3d(1.025,1.025,1.025)
                    duration: root.mode === "speaking" ? 500 : 2000; easing.type: Easing.InOutSine }
                Vector3dAnimation { from: Qt.vector3d(1.025,1.025,1.025); to: Qt.vector3d(0.99,0.99,0.99)
                    duration: root.mode === "speaking" ? 500 : 2000; easing.type: Easing.InOutSine }
            }
        }
    }
}
