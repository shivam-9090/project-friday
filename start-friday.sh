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
    local code=$?
    trap - EXIT
    echo "Shutting down backend (PID: $BACKEND_PID)..."
    kill $BACKEND_PID 2>/dev/null || true
    wait $BACKEND_PID 2>/dev/null || true
    exit "$code"          # so whoever started this can tell a failure from a normal close
}
trap cleanup SIGINT SIGTERM EXIT

READY_FILE="${TMPDIR:-/tmp}/friday_ready"
rm -f "$READY_FILE"

# The first start downloads the hearing model (up to 3 GB) and the voice (340 MB).
# That can take long on a slow connection, so give up only after an hour, and
# at once when the backend stops.
echo "Waiting for the backend to come online..."
MAX_WAIT=3600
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
    if [ $((i % 60)) -eq 0 ]; then
        echo "  Still loading after $((i / 60)) min. A first start downloads up to 3.4 GB."
    fi
done

echo "Starting FRIDAY GUI..."
./run_frontend.sh


# Let trap clean up when script finishes
