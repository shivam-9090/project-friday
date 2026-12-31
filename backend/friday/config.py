"""Load config.yaml into a simple attribute-accessible structure."""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config.yaml"
# personal overrides, git-ignored (*.local.yaml). install.sh writes the first one.
LOCAL_CONFIG = ROOT / "config.local.yaml"


def _merge(base: dict, over: dict) -> dict:
    """Lay `over` on top of `base`; nested sections merge, everything else replaces."""
    out = dict(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _to_namespace(obj):
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _to_namespace(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_namespace(v) for v in obj]
    return obj


def load(path: str | os.PathLike | None = None) -> SimpleNamespace:
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if path.resolve() == DEFAULT_CONFIG and LOCAL_CONFIG.exists():
        with open(LOCAL_CONFIG, "r", encoding="utf-8") as f:
            data = _merge(data, yaml.safe_load(f) or {})
    cfg = _to_namespace(data)
    cfg._root = ROOT  # type: ignore[attr-defined]
    return cfg
