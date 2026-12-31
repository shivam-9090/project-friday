"""Central log book — everything FRIDAY does goes to logs/ so you can track how
she works, catch hallucinations, and see exactly where time is spent.

Files (under PROJECT-FRIDAY/logs/, rotating):
  • friday.log     — the full running log (events, tool calls, timings, errors)
  • hallucinations.log — only the misheard / echo utterances she ignored

Usage:
    from . import logbook
    log = logbook.setup(project_dir)     # once, at startup
    log.info("...")
    logbook.event("heard", text)         # structured one-liners
    logbook.halluc(text, reason)         # misheard/echo
    with logbook.timer("brain"):         # logs "[timing] brain 842ms"
        ...
"""
from __future__ import annotations

import logging
import logging.handlers
import time
from contextlib import contextmanager
from pathlib import Path

_LOG: logging.Logger | None = None
_HALLUC: logging.Logger | None = None


def setup(project_dir: Path | str | None = None) -> logging.Logger:
    global _LOG, _HALLUC
    if _LOG is not None:
        return _LOG

    base = Path(project_dir) if project_dir else Path.cwd()
    logs = base / "logs"
    try:
        logs.mkdir(parents=True, exist_ok=True)
    except Exception:  # noqa: BLE001
        logs = Path.cwd()

    fmt = logging.Formatter("%(asctime)s  %(message)s", "%Y-%m-%d %H:%M:%S")

    lg = logging.getLogger("baymax")
    lg.setLevel(logging.INFO)
    lg.propagate = False
    if not lg.handlers:
        fh = logging.handlers.RotatingFileHandler(
            logs / "friday.log", maxBytes=3_000_000, backupCount=7, encoding="utf-8")
        fh.setFormatter(fmt)
        lg.addHandler(fh)
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        lg.addHandler(sh)

    hl = logging.getLogger("baymax.hallucinations")
    hl.setLevel(logging.INFO)
    hl.propagate = False
    if not hl.handlers:
        hh = logging.handlers.RotatingFileHandler(
            logs / "hallucinations.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8")
        hh.setFormatter(fmt)
        hl.addHandler(hh)

    _LOG, _HALLUC = lg, hl
    lg.info("──────── friday log start ────────")
    return lg


def get() -> logging.Logger:
    return _LOG or setup()


def event(kind: str, data: str = "") -> None:
    get().info(f"[{kind}] {data}".rstrip())


def halluc(text: str, reason: str = "") -> None:
    msg = f"[ignored] {text!r}" + (f"  ({reason})" if reason else "")
    get().info(msg)
    if _HALLUC is not None:
        _HALLUC.info(msg)


@contextmanager
def timer(label: str):
    """Time a block and log it: '[timing] <label> 842ms'. Yields a dict you can
    stash extra info in; logged on exit."""
    t0 = time.perf_counter()
    info: dict = {}
    try:
        yield info
    finally:
        ms = (time.perf_counter() - t0) * 1000
        extra = (" " + " ".join(f"{k}={v}" for k, v in info.items())) if info else ""
        get().info(f"[timing] {label} {ms:.0f}ms{extra}")
