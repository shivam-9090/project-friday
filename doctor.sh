#!/usr/bin/env bash
# ── FRIDAY Preflight Doctor Diagnostics ───────────────────────────────────────
# Runs automated checks for GPU, Ollama, audio, models, Tailscale, DB, and MCP.

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

exec ./run_backend.sh doctor "$@"
