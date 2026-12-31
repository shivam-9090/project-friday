"""The interface has to sit in the middle of the window at every size.

It is drawn at 1380x916 and scaled as one piece. It used to scale around its
middle while its position was worked out from its corner, so any other window
size pushed it out of view: on a full screen the right side was missing.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SIZES = [(900, 600), (1380, 916), (1920, 1080), (2760, 1832)]

SCRIPT = """
import json, os, sys
sys.path[:0] = [sys.argv[1] + "/frontend", sys.argv[1]]
import main
from PySide6.QtCore import QRectF, QTimer, QUrl
from PySide6.QtGui import QGuiApplication
from PySide6.QtQml import QQmlApplicationEngine
from PySide6.QtQuick import QQuickWindow

app = QGuiApplication([])
bridge = main.Bridge("ws://127.0.0.1:9")
engine = QQmlApplicationEngine()
engine.rootContext().setContextProperty("bridge", bridge)
engine.load(QUrl.fromLocalFile(sys.argv[1] + "/frontend/qml/Main.qml"))
window = engine.rootObjects()[0]
def inside(item):
    for child in item.childItems():
        yield child
        yield from inside(child)
stage = next(i for i in inside(window.contentItem()) if (round(i.width()), round(i.height())) == (1380, 916))
out = []
for w, h in json.loads(sys.argv[2]):
    window.setWidth(w); window.setHeight(h); app.processEvents()
    r = stage.mapRectToScene(QRectF(0, 0, 1380, 916))
    out.append([r.left(), r.top(), w - r.right(), h - r.bottom()])
print("MARGINS" + json.dumps(out), flush=True)
os._exit(0)
"""


def test_the_interface_is_centred_and_complete():
    pytest.importorskip("PySide6.QtQuick")
    done = subprocess.run(
        [sys.executable, "-c", SCRIPT, str(ROOT), json.dumps(SIZES)],
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
        capture_output=True, text=True, timeout=60)
    line = next((x for x in done.stdout.splitlines() if x.startswith("MARGINS")), None)
    assert line, done.stderr[-1500:]
    for size, (left, top, right, bottom) in zip(SIZES, json.loads(line[7:])):
        assert min(left, top, right, bottom) >= -1, f"cut off at {size}"
        assert abs(left - right) <= 1 and abs(top - bottom) <= 1, f"off-centre at {size}"
