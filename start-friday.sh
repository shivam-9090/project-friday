#!/usr/bin/env bash
# ── Start ALL of FRIDAY with one command ─────────────────────────────────────
# Launches the backend (brains) in the background, waits for it to load, then the GUI.

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

echo "Starting FRIDAY backend..."
./run_backend.sh &
BACKEND_PID=$!

# Traps to clean up backend process if this launcher is interrupted
cleanup() {
    echo "Shutting down backend (PID: $BACKEND_PID)..."
    kill $BACKEND_PID 2>/dev/null || true
    exit 0
}
trap cleanup SIGINT SIGTERM EXIT

READY_FILE="${TMPDIR:-/tmp}/friday_ready"
rm -f "$READY_FILE"

echo "Waiting for the backend to come online..."
MAX_WAIT=120
for i in $(seq 1 $MAX_WAIT); do
    sleep 1
    if [ -f "$READY_FILE" ]; then
        echo "Backend is online!"
        break
    fi
    if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
        echo "Error: Backend exited prematurely."
        exit 1
    fi
    if [ "$i" -eq $MAX_WAIT ]; then
        echo "Error: Backend timed out."
        exit 1
    fi
done

echo "Starting FRIDAY GUI..."
./run_frontend.sh


# Let trap clean up when script finishes
