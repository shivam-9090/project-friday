#!/usr/bin/env python3
"""FRIDAY Preflight Doctor — checks system health and prerequisites.

Checks GPU, Ollama, audio input/output, model files, Tailscale, SQLite DB,
and MCP server executables. Prints a structured report with suggestions.
"""
from __future__ import annotations

import os
import sys
import shutil
import socket
import subprocess
from pathlib import Path

# Color helper functions for clean terminal output
def _cyan(text: str) -> str: return f"\033[36m{text}\033[0m"
def _green(text: str) -> str: return f"\033[32m{text}\033[0m"
def _yellow(text: str) -> str: return f"\033[33m{text}\033[0m"
def _red(text: str) -> str: return f"\033[31m{text}\033[0m"
def _bold(text: str) -> str: return f"\033[1m{text}\033[0m"


class Doctor:
    def __init__(self):
        self.root = Path(__file__).resolve().parent.parent
        self.issues = []

    def check_all(self) -> bool:
        print(_bold("\n═══ FRIDAY System Health & Preflight Diagnostics ═══\n"))

        self._check_os_and_python()
        self._check_gpu()
        self._check_audio()
        self._check_ollama()
        self._check_model_files()
        self._check_sqlite()
        self._check_tailscale()
        self._check_mcp_prereqs()
        self._check_secrets()
        
        print(_bold("\n═══ Diagnostic Summary ═══"))
        if not self.issues:
            print(_green("\n[✓] All checks passed! FRIDAY is healthy and ready to run."))
            print()
            return True
        else:
            print(_red(f"\n[✗] Found {len(self.issues)} issue(s) that need attention:\n"))
            for idx, issue in enumerate(self.issues, 1):
                print(f"  {idx}. {issue}")
            print()
            return False

    def _check_os_and_python(self):
        print(_bold("[1] Operating System & Python"))
        import platform
        print(f"  Platform: {platform.system()} ({platform.release()})")
        print(f"  Python version: {sys.version.split()[0]} ({sys.executable})")
        if platform.system().lower() != "linux":
            # The user plan specifically ports everything to Linux/Ubuntu
            self.issues.append("Platform is not Linux. FRIDAY is developed and tested on Ubuntu; other systems are untested.")

    def _check_gpu(self):
        print(_bold("\n[2] GPU & PyTorch CUDA Acceleration"))
        try:
            import torch
            cuda_ok = torch.cuda.is_available()
            print(f"  PyTorch CUDA available: {cuda_ok}")
            if cuda_ok:
                device_name = torch.cuda.get_device_name(0)
                vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                print(f"  Active GPU Device: {device_name} ({vram_gb:.1f} GB VRAM)")
                if "5090" in device_name:
                    print(_green("  [✓] RTX 5090 detected. Maximum VRAM capability active."))
            else:
                print(_yellow("  [!] CUDA is not available. STT/Whisper will fall back to CPU (slower)."))
                self.issues.append("CUDA is not available in PyTorch. STT will fall back to CPU.")
        except ImportError:
            print(_red("  [✗] torch is not installed."))
            self.issues.append("PyTorch is not installed. Run ./install.sh.")

    def _check_audio(self):
        print(_bold("\n[3] Audio Devices (sounddevice)"))
        try:
            import sounddevice as sd
            devices = sd.query_devices()
            default_in = sd.default.device[0]
            default_out = sd.default.device[1]
            
            # Print default devices
            if default_in is not None and default_in >= 0:
                print(f"  Default Input Device: {devices[default_in]['name']}")
            else:
                print(_yellow("  [!] No default audio input device found."))
                self.issues.append("No default audio input device found. Friday won't be able to hear you.")
                
            if default_out is not None and default_out >= 0:
                print(f"  Default Output Device: {devices[default_out]['name']}")
            else:
                print(_yellow("  [!] No default audio output device found."))
                self.issues.append("No default audio output device found. Friday won't be able to speak.")
        except Exception as e:
            print(_red(f"  [✗] sounddevice error: {e}"))
            self.issues.append(f"Failed to initialize PortAudio/sounddevice: {e}")

    def _check_ollama(self):
        print(_bold("\n[4] Ollama Service & Models"))
        # Check port 11434
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(2.0)
        try:
            s.connect(("127.0.0.1", 11434))
            print("  Ollama daemon: Running on http://localhost:11434")
            s.close()
            
            # Check model list using HTTP API to avoid CLI dependency
            import requests
            try:
                r = requests.get("http://localhost:11434/api/tags", timeout=3.0)
                if r.status_code == 200:
                    models = [m["name"] for m in r.json().get("models", [])]
                    print(f"  Available Ollama Models: {models}")
                    
                    # Look for gpt-oss:20b (standard configured model)
                    expected = "gpt-oss:20b"
                    try:
                        from friday import config as _cfg
                        expected = _cfg.load().llm.model
                    except Exception:  # noqa: BLE001 — fall back to the shipped default
                        pass
                    found_expected = any(expected in m for m in models)
                    if found_expected:
                        print(_green(f"  [✓] Found target model: {expected}"))
                    else:
                        print(_yellow(f"  [!] Model '{expected}' not found in Ollama."))
                        self.issues.append(f"Model '{expected}' not pulled in Ollama. Run: ollama pull {expected}")
                else:
                    print(_red(f"  [✗] Ollama API returned status {r.status_code}"))
                    self.issues.append("Ollama API is not responding correctly.")
            except Exception as e:
                print(_red(f"  [✗] Failed to list Ollama models: {e}"))
                self.issues.append(f"Failed to query Ollama API: {e}")
        except Exception:
            print(_red("  [✗] Ollama daemon: Not reachable on port 11434."))
            self.issues.append("Ollama is not running. Start it with 'ollama serve' or check 'run_backend.sh'.")

    def _check_model_files(self):
        print(_bold("\n[5] Local Voice Model Binaries"))
        kokoro_onnx = self.root / "voices" / "kokoro-v1.0.onnx"
        kokoro_bin = self.root / "voices" / "voices-v1.0.bin"
        
        # Checking Kokoro
        if kokoro_onnx.exists() and kokoro_bin.exists():
            print(_green(f"  [✓] Kokoro models exist: {kokoro_onnx.name}, {kokoro_bin.name}"))
        else:
            print(_yellow("  [!] Kokoro model files are missing (will auto-download on first TTS run)."))
            # Not a critical blocker since it auto-downloads, but nice to know

    def _check_sqlite(self):
        print(_bold("\n[6] SQLite Workspace Database"))
        db_dir = self.root / "workspace"
        db_path = db_dir / "friday.db"
        
        try:
            db_dir.mkdir(parents=True, exist_ok=True)
            import sqlite3
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()
            cursor.execute("CREATE TABLE IF NOT EXISTS doctor_test (id INTEGER PRIMARY KEY)")
            cursor.execute("DROP TABLE doctor_test")
            conn.commit()
            conn.close()
            print(_green(f"  [✓] Database writable at: {db_path}"))
        except Exception as e:
            print(_red(f"  [✗] Database test failed: {e}"))
            self.issues.append(f"Workspace database is not writable at {db_path}: {e}")

    def _check_tailscale(self):
        print(_bold("\n[7] Tailscale Private Connectivity"))
        if shutil.which("tailscale"):
            try:
                res = subprocess.run(["tailscale", "status"], capture_output=True, text=True, timeout=3.0)
                if res.returncode == 0:
                    first_line = res.stdout.strip().split("\n")[0] if res.stdout else "unknown status"
                    print(f"  Tailscale status: Connected ({first_line})")
                else:
                    print(_yellow("  [!] Tailscale command failed. Are you logged in?"))
                    self.issues.append("Tailscale is installed but not active. Friday relies on it for private multi-device connections.")
            except Exception as e:
                print(_yellow(f"  [!] Failed to get Tailscale status: {e}"))
                self.issues.append(f"Failed to query Tailscale: {e}")
        else:
            print(_yellow("  [!] tailscale executable not found in PATH."))
            self.issues.append("Tailscale is not installed. Recommended for secure Tailnet private routing.")

    def _check_secrets(self):
        """Fail loud on weak/missing secrets — the class of bug that once
        shipped silently: a blank committed config.yaml phone.token disabled
        the phone hub's auth check entirely, because friday.config.load()
        never merges in the PHONE_HUB_TOKEN environment variable on its own,
        and nothing printed anything louder than a one-line runtime warning
        that scrolls by in a terminal. A preflight check that actually FAILS
        is much harder to miss than a warning.
        """
        print(_bold("\n[9] Secrets & Auth Tokens"))
        try:
            from friday_core.config import settings
            from friday_core.security import is_weak_secret
        except Exception as e:  # noqa: BLE001
            print(_yellow(f"  [!] could not import friday_core.config/security: {e}"))
            self.issues.append(f"Could not check secrets — friday_core import failed: {e}")
            return

        checks = (
            ("JWT_SECRET", settings.security.jwt_secret,
             "device pairing JWTs are forgeable by anyone who knows this default"),
            ("PHONE_HUB_TOKEN", settings.phone.token,
             "anyone on the network can connect to the phone hub as your phone"),
            ("POSTGRES_PASSWORD", settings.db.password,
             "anyone who can reach Postgres can read/write your entire database"),
        )
        any_weak = False
        for name, value, impact in checks:
            if is_weak_secret(value):
                any_weak = True
                print(_red(f"  [✗] {name} is missing or a shipped default — {impact}."))
                self.issues.append(
                    f"{name} is weak or unset. Run ./scripts/rotate-secrets.sh, "
                    f"then set it in .env."
                )
            else:
                print(_green(f"  [✓] {name} is set to a non-default value."))

        # backend/config.yaml's phone.token is committed to git and MUST stay
        # blank — a real value there would be public. Warn (don't fail) if
        # someone has put a real secret in the committed file instead of .env.
        try:
            from friday import config as _friday_config
            yaml_cfg = _friday_config.load()
            yaml_token = getattr(getattr(yaml_cfg, "phone", None), "token", None)
            if yaml_token not in (None, "", "null"):
                print(_yellow(f"  [!] backend/config.yaml has phone.token set to a real "
                              f"value — that file is committed to git. Move it to "
                              f".env's PHONE_HUB_TOKEN instead."))
                self.issues.append(
                    "backend/config.yaml commits a real phone.token — move it to .env."
                )
        except Exception:  # noqa: BLE001
            pass

        if not any_weak:
            print(_green("  [✓] No known-weak secrets detected."))

    def _check_mcp_prereqs(self):
        print(_bold("\n[8] MCP Server Pre-requisite Executables"))
        prereqs = ["npx", "uvx", "docker"]
        for p in prereqs:
            path = shutil.which(p)
            if path:
                print(f"  {p}: Found at {path}")
            else:
                print(_yellow(f"  [!] {p} is missing in PATH."))
                if p == "npx":
                    self.issues.append("NodeJS ('npx') is not installed. npx-based MCP servers (browser, sequential-thinking, context7) will fail.")
                elif p == "uvx":
                    self.issues.append("uv ('uvx') is not installed. uvx-based MCP servers (fetch, time, sqlite, docker) will fail.")
                elif p == "docker":
                    self.issues.append("Docker ('docker') is not installed. Docker-based MCP servers (github) will fail.")


if __name__ == "__main__":
    doc = Doctor()
    success = doc.check_all()
    sys.exit(0 if success else 1)
