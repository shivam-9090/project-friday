# The desktop window

A thin client made with PySide6 and QML. It loads no AI model. It connects to the
backend on `ws://127.0.0.1:8766`, shows what happens, and sends what you type.
You can close and open it while FRIDAY keeps running.

```bash
./run_backend.sh     # the brain, start this first
./run_frontend.sh    # this window
```

| File | What it draws |
|---|---|
| `main.py` | The connection to the backend and the CPU, RAM and GPU numbers |
| `qml/Main.qml` | The whole window |
| `qml/ArcReactor.qml` | The centerpiece: cyan when listening, amber when thinking, green when speaking |
| `qml/MetalRing.qml`, `EnergyArcs.qml`, `ReactorCoils.qml` | Its parts |
| `qml/Gauge.qml`, `MiniGraph.qml`, `Waveform.qml`, `HudFrame.qml` | Gauges, graphs and frames |
| `qml/Theme.js` | All colors. See [docs/colors.md](../docs/colors.md) |

**The spinning globe** is optional. Install it with `cargo install globe-cli`.
Without it the conversation uses the full height.
