"""FRIDAY's eyes.

Three sight sources, all answered by a local multimodal model (gemma4:12b via
Ollama — gpt-oss is text-only, so it calls these as tools):

  * NDI camera  — your laptop webcam streamed over NDI (no OBS needed).
  * screen(s)   — grab a monitor with mss.
  * everything  — camera + every monitor in one look.

gpt-oss stays the orchestrator; gemma is the visual cortex. Each method returns
a plain-text description gpt-oss can reason about and speak.
"""
from __future__ import annotations

import base64
import os
import threading
import time

import numpy as np
import requests


class Vision:
    def __init__(self, cfg):
        v = cfg.vision
        self.enabled = bool(v.enabled)
        self.model = v.model
        self.host = cfg.llm.host.rstrip("/")
        self.ndi_source = None if getattr(v, "ndi_source", None) in (None, "null") else v.ndi_source
        self.max_width = int(getattr(v, "max_width", 1280))
        # let gemma unload after being idle so it stops hogging VRAM from gpt-oss
        self.keep_alive = str(getattr(v, "keep_alive", "60s"))
        self._recv = None
        self._find = None
        self._ndi_inited = False
        self._ndi_lock = threading.Lock()
        self._last_frame = None       # newest camera frame (shared w/ preview)
        self._last_frame_t = 0.0
        print(f"[vision] eyes online — model={self.model}, ndi_source={self.ndi_source or 'auto'}")

    # ── the visual cortex ───────────────────────────────────────────────────
    def _describe(self, images_bgr: list[np.ndarray], prompt: str) -> str:
        imgs = [self._jpg_b64(im) for im in images_bgr if im is not None]
        if not imgs:
            return "nothing to look at."
        try:
            r = requests.post(
                f"{self.host}/api/chat",
                json={
                    "model": self.model,
                    "stream": False,
                    "messages": [{"role": "user", "content": prompt, "images": imgs}],
                    "keep_alive": self.keep_alive,
                    # cap context so the vision model doesn't reserve a 64k KV cache
                    "options": {"num_ctx": 8192},
                },
                timeout=180,
            )
            r.raise_for_status()
            return r.json()["message"]["content"].strip()
        except Exception as e:  # noqa: BLE001
            return f"vision model failed: {e}"

    def _jpg_b64(self, bgr: np.ndarray) -> str:
        import cv2

        h, w = bgr.shape[:2]
        if w > self.max_width:
            s = self.max_width / w
            bgr = cv2.resize(bgr, (self.max_width, int(h * s)))
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return base64.b64encode(buf).decode()

    # ── camera over NDI ─────────────────────────────────────────────────────
    def _ensure_ndi(self) -> bool:
        # never permanently disable — the cam may start after FRIDAY does, so we
        # retry discovery on each call until a source appears.
        if self._recv is not None:
            return True
        try:
            import NDIlib as ndi

            if not self._ndi_inited:
                if not ndi.initialize():
                    return False
                self._ndi_inited = True
            if self._find is None:
                self._find = ndi.find_create_v2()
            ndi.find_wait_for_sources(self._find, 3000)
            sources = ndi.find_get_current_sources(self._find)
            if not sources:
                print("[vision] no NDI source yet (is the laptop NDI cam running?)")
                return False
            src = sources[0]
            if self.ndi_source:
                for s in sources:
                    if self.ndi_source.lower() in s.ndi_name.lower():
                        src = s
                        break
            # force a clean BGRA image buffer (default 'fastest' can be UYVY,
            # which decodes to garbage). this is why the camera box was empty.
            try:
                rs = ndi.RecvCreateV3()
                rs.color_format = ndi.RECV_COLOR_FORMAT_BGRX_BGRA
                recv = ndi.recv_create_v3(rs)
            except Exception:  # noqa: BLE001
                recv = ndi.recv_create_v3()
            ndi.recv_connect(recv, src)
            self._recv = recv
            print(f"[vision] NDI camera connected: {src.ndi_name}")
            return True
        except Exception as e:  # noqa: BLE001
            print(f"[vision] NDI unavailable: {e}")
            return False

    @staticmethod
    def _to_bgr(v) -> np.ndarray | None:
        import cv2

        try:
            h, w = int(v.yres), int(v.xres)
            data = np.array(v.data, copy=True)
            if data.ndim == 1:
                data = data.reshape((h, w, data.size // (h * w)))
            if data.shape[-1] == 4:
                return cv2.cvtColor(data, cv2.COLOR_BGRA2BGR)
            return data
        except Exception:  # noqa: BLE001
            return None

    def _grab_camera(self) -> np.ndarray | None:
        """Return the NEWEST camera frame. NDI buffers frames, so we drain the
        queue and keep the last one — otherwise the preview lags seconds behind."""
        if not self._ensure_ndi():
            return None
        import time as _t

        import NDIlib as ndi

        # recv_capture is NOT thread-safe; the preview thread and tool calls share
        # one receiver, so serialize access with a lock.
        with self._ndi_lock:
            latest = None
            deadline = _t.time() + 1.2
            while _t.time() < deadline and latest is None:
                ft, v, a, m = ndi.recv_capture_v2(self._recv, 150)
                if ft == ndi.FRAME_TYPE_VIDEO and v is not None:
                    latest = self._to_bgr(v)
                    ndi.recv_free_video_v2(self._recv, v)
                elif ft == ndi.FRAME_TYPE_AUDIO and a is not None:
                    ndi.recv_free_audio_v2(self._recv, a)
            # drain anything else buffered (timeout 0) -> newest frame
            for _ in range(16):
                ft, v, a, m = ndi.recv_capture_v2(self._recv, 0)
                if ft == ndi.FRAME_TYPE_VIDEO and v is not None:
                    got = self._to_bgr(v)
                    ndi.recv_free_video_v2(self._recv, v)
                    if got is not None:
                        latest = got
                elif ft == ndi.FRAME_TYPE_AUDIO and a is not None:
                    ndi.recv_free_audio_v2(self._recv, a)
                else:
                    break
        if latest is not None:
            self._last_frame = latest          # share with see_camera
            self._last_frame_t = _t.time()
        return latest

    # ── cheap change detection (gates the expensive vision model) ────────────
    @staticmethod
    def _sig(bgr: np.ndarray) -> np.ndarray | None:
        """A tiny grayscale thumbnail used to cheaply tell if the screen changed —
        no model, just a 32x18 downscale we can diff in microseconds."""
        try:
            import cv2

            g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            return cv2.resize(g, (32, 18)).astype("float32")
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _diff(a: np.ndarray | None, b: np.ndarray | None) -> float:
        """Fraction (0..1) of how much two signatures differ."""
        if a is None or b is None or a.shape != b.shape:
            return 1.0
        return float(np.mean(np.abs(a - b)) / 255.0)

    # ── screen capture ──────────────────────────────────────────────────────
    @staticmethod
    def _grab_screen(monitor: int = 0) -> np.ndarray | None:
        try:
            import mss

            with mss.mss() as sct:
                mons = sct.monitors  # [0]=all monitors combined, [1]=first, ...
                idx = monitor if 0 <= monitor < len(mons) else 0
                shot = sct.grab(mons[idx])
                arr = np.array(shot)  # BGRA
                return arr[:, :, :3]  # -> BGR
        except Exception:  # noqa: BLE001
            return None

    # ── public "looks" (called as tools) ────────────────────────────────────
    def warmup(self) -> None:
        """Pre-connect the NDI camera at startup so the FIRST 'see me' works first
        try (the receiver is otherwise cold and the first grab can miss/lag)."""
        try:
            if self._ensure_ndi():
                self._grab_camera()   # prime one frame so the next call is instant
                print("[vision] camera warmed up")
        except Exception:  # noqa: BLE001
            pass

    def see_camera(self, question: str = "", context: str = "") -> str:
        import time as _t

        # reuse a frame ONLY if it's genuinely fresh (live preview actively feeding
        # the camera) — otherwise grab a NEW one so "check now" never sees an old
        # frame. retry once: a just-started receiver can miss the very first grab.
        if self._last_frame is not None and _t.time() - self._last_frame_t < 1.0:
            frame = self._last_frame
        else:
            frame = self._grab_camera()
            if frame is None:
                _t.sleep(0.4)
                frame = self._grab_camera()
        if frame is None:
            return "i can't see the camera — no NDI source. is the laptop NDI camera running?"
        prompt = question or (
            "you are FRIDAY looking at boss through his webcam." + context +
            " describe in one natural sentence what he's doing / how he looks right now."
        )
        return self._describe([frame], prompt)

    def read_mood(self) -> str:
        """Read boss's apparent mood/energy from the camera in one or two words —
        for affective awareness (so she can adapt her tone). Returns 'unknown' if
        she can't see him."""
        import time as _t

        if self._last_frame is not None and _t.time() - self._last_frame_t < 2.0:
            frame = self._last_frame
        else:
            frame = self._grab_camera()
            if frame is None:
                _t.sleep(0.3)
                frame = self._grab_camera()
        if frame is None:
            return "unknown"
        out = self._describe([frame],
            "look at the person's face and posture. in ONE or TWO words, what's their apparent "
            "mood/energy right now? (e.g. focused, tired, frustrated, relaxed, stressed, happy, "
            "neutral). reply with JUST the word(s), nothing else.")
        return (out or "unknown").strip().lower().strip(".")[:30] or "unknown"

    def see_screen(self, question: str = "", monitor: int = 1, context: str = "") -> str:
        img = self._grab_screen(monitor)
        if img is None:
            return "i couldn't capture the screen."
        prompt = question or (
            "you are FRIDAY looking at boss's screen." + context +
            " describe concisely and specifically what he's actively doing / working on right "
            "now — name the app, file, error, or content, not a generic description."
        )
        return self._describe([img], prompt)

    # ── live preview (for the HUD eye panel) ─────────────────────────────────
    def _fit(self, bgr: np.ndarray, width: int = 480) -> np.ndarray:
        import cv2

        h, w = bgr.shape[:2]
        if w != width:
            bgr = cv2.resize(bgr, (width, max(1, int(h * width / w))))
        return bgr

    def _label(self, frame: np.ndarray, text: str) -> np.ndarray:
        import cv2

        cv2.rectangle(frame, (0, 0), (frame.shape[1], 26), (12, 12, 14), -1)
        cv2.putText(frame, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 230, 70), 1, cv2.LINE_AA)
        return frame

    def grab(self, source: str):
        """Return (frame_bgr, label). source = 'camera' | 'screen'."""
        if source == "camera":
            f = self._grab_camera()
            return (f, "CAMERA") if f is not None else (None, "NO CAMERA - START NDI")
        f = self._grab_screen(1)
        return (f, "SCREEN 1") if f is not None else (None, "NO SCREEN")

    def start_preview(self, path: str, source: str = "camera", fps: int = 14):
        self._preview_path = path
        self._preview_src = source
        # write a placeholder frame immediately so the GUI never errors on a
        # missing file in the gap before the first real frame arrives.
        try:
            import cv2

            ph = np.full((270, 480, 3), 16, np.uint8)
            self._label(ph, "connecting…")
            ok, buf = cv2.imencode(".jpg", ph)
            if ok:
                with open(path, "wb") as f:
                    f.write(buf.tobytes())
        except Exception:  # noqa: BLE001
            pass
        if getattr(self, "_preview_on", False):
            return  # already running; source updated above
        self._preview_on = True
        threading.Thread(target=self._preview_loop, args=(path, fps), daemon=True).start()

    def set_preview_source(self, source: str):
        self._preview_src = source

    def stop_preview(self):
        self._preview_on = False

    def _preview_loop(self, path: str, fps: int):
        import cv2

        while getattr(self, "_preview_on", False):
            frame, label = self.grab(self._preview_src)
            if frame is None:
                frame = np.full((180, 320, 3), 18, np.uint8)
            frame = self._fit(frame, 480)
            self._label(frame, label)
            try:
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    tmp = path + ".tmp"
                    with open(tmp, "wb") as f:
                        f.write(buf.tobytes())
                    os.replace(tmp, path)  # atomic — GUI never reads a half file
            except Exception:  # noqa: BLE001
                pass
            time.sleep(1.0 / max(1, fps))

    # ── ambient awareness (proactive glances) ────────────────────────────────
    def glance(self, focus_hint: str = "") -> str:
        """Quietly look at the main screen; return a short alert or 'NOTHING'."""
        img = self._grab_screen(1)
        if img is None:
            return "NOTHING"
        focus = f" boss is supposed to be working on: {focus_hint}." if focus_hint else ""
        prompt = (
            "you are FRIDAY, quietly watching boss's main screen as his assistant." + focus +
            " if there is something he would clearly want to be told RIGHT NOW — a build or test "
            "error, a failed/finished long task, a warning or popup, he seems stuck, OR he is "
            "clearly distracted (youtube, instagram, etc.) instead of his focus — say it in ONE "
            "short friendly sentence to boss. otherwise reply with exactly: NOTHING"
        )
        return self._describe([img], prompt)

    def look_around(self, question: str = "", context: str = "") -> str:
        """Camera + every monitor in one look — the full picture, so 'what am i
        doing' is answered from his ACTUAL activity, not just his face."""
        import mss

        images, labels = [], []
        cam = self._grab_camera()
        if cam is not None:
            images.append(cam)
            labels.append("the camera (boss's face/room)")
        try:
            with mss.mss() as sct:
                n = len(sct.monitors)
        except Exception:  # noqa: BLE001
            n = 1
        for i in range(1, n):
            s = self._grab_screen(i)
            if s is not None:
                images.append(s)
                labels.append(f"monitor {i}")
        if not images:
            return "i can't see anything right now (no camera, no screen)."
        img_note = "you are given these images in order: " + ", ".join(labels) + "." + context
        return self._describe(images, img_note + " " + (question or
            "what is boss actually working on right now — be concise and specific, naming the "
            "app/content on screen, not just describing his posture."))
