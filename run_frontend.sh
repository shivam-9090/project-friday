#!/usr/bin/env bash
# ── FRIDAY desktop GUI (thin client — connects to the backend) ───────────
# Run run_backend.sh FIRST, then this. The GUI just displays + sends commands.

set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

# ── Find the Python interpreter (same logic as run_backend.sh) ─────────────
find_python() {
    local candidates=(
        "$DIR/.venv/bin/python"
        "$HOME/miniconda3/envs/friday/bin/python"
        "$HOME/anaconda3/envs/friday/bin/python"
        "$HOME/miniforge3/envs/friday/bin/python"
        "$DIR/backend/.venv/bin/python"
    )
    for p in "${candidates[@]}"; do
        if [ -x "$p" ]; then echo "$p"; return 0; fi
    done
    if command -v python3 &>/dev/null; then echo "$(command -v python3)"; return 0; fi
    return 1
}

PYTHON_PATH="$(find_python || true)"
if [ -z "$PYTHON_PATH" ]; then
    echo "[friday] ERROR: no Python interpreter found."
    echo "  Run ./install.sh first."
    exit 1
fi

echo "Launching FRIDAY GUI (connecting to backend)..."
exec env PYTHONPATH="$DIR" "$PYTHON_PATH" frontend/main.py "$@"
