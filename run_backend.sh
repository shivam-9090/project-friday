#!/usr/bin/env bash
# ── FRIDAY BACKEND server (the brain: models, voice, vision, phone, MCP) ───
# Run THIS first. It serves the GUI on a websocket; then run run_frontend.sh.

set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR/backend"

# ── 1. Find the Python interpreter ─────────────────────────────────────────
# Priority: .venv from install.sh → conda "friday" env → system python3.
# Never hard-codes a home folder, so it works on any machine.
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
echo "[friday] using python: $PYTHON_PATH"
export PYTHONUNBUFFERED=1      # logs show each line at once, also when sent to a file

# ── 1b. Make sure Node/npx is actually reachable ────────────────────────────
# Several MCP servers (filesystem, memory-graph, browser, sequential-thinking,
# context7) are launched via `npx`. NVM does not add itself to PATH globally —
# it only works if the CALLING shell happens to have sourced ~/.nvm/nvm.sh
# (e.g. via .bashrc). That's fragile: this script inherits whatever PATH the
# terminal it was launched from happens to have, and some terminals (verified:
# an IDE's integrated terminal) never source nvm.sh at all — so `npx` silently
# resolves to nothing and every npx-based MCP server fails with
# "[Errno 2] No such file or directory: 'npx'" in a reconnect loop forever.
# Source nvm here so PATH is correct regardless of which terminal launched us.
if ! command -v npx &>/dev/null; then
    if [ -s "$HOME/.nvm/nvm.sh" ]; then
        set +u   # nvm.sh references unset vars internally; don't let -u kill us
        # shellcheck disable=SC1091
        source "$HOME/.nvm/nvm.sh" >/dev/null 2>&1 || true
        set -u
    fi
fi
if command -v npx &>/dev/null; then
    echo "  [✓] npx found: $(command -v npx)"
else
    echo "  [!] npx not found — MCP servers that need it (filesystem, memory-graph,"
    echo "      browser, sequential-thinking, context7) will fail to connect."
fi

# ── 2. Verify Ollama is up — poll instead of fixed sleep ───────────────────
echo "Checking Ollama..."
if ! ollama list >/dev/null 2>&1; then
    echo "  [!] Ollama not running — starting it in the background..."
    ollama serve >/dev/null 2>&1 &
    # Poll until Ollama responds (up to 15 s)
    for i in $(seq 1 15); do
        sleep 1
        if ollama list >/dev/null 2>&1; then
            echo "  [✓] Ollama ready (${i}s)"
            break
        fi
        if [ "$i" -eq 15 ]; then
            echo "  [!] Ollama did not respond in 15 s — continuing anyway."
        fi
    done
else
    echo "  [✓] Ollama already running"
fi

# ── 3. Doctor subcommand bypass ────────────────────────────────────────────
if [[ "${1:-}" == "doctor" || "${1:-}" == "--doctor" || "${1:-}" == "-d" ]]; then
    exec env PYTHONPATH="$DIR" "$PYTHON_PATH" server.py "$@"
fi

# ── 4. Clear any stale ready-file from a previous crash ────────────────────
# Must match backend/server.py's READY_FILE. It previously said "ak_ready"
# while the server wrote "friday_ready", so this loop always timed out.
READY_FILE="${TMPDIR:-/tmp}/friday_ready"
rm -f "$READY_FILE"

# API_HOST / API_PORT: the environment wins, then .env, then this computer only.
env_value() { { grep -E "^$1=" "$DIR/.env" 2>/dev/null || true; } | tail -1 | cut -d= -f2-; }
API_PORT="${API_PORT:-$(env_value API_PORT)}"; API_PORT="${API_PORT:-8000}"
API_HOST="${API_HOST:-$(env_value API_HOST)}"; API_HOST="${API_HOST:-127.0.0.1}"

# Clean up BOTH background services on exit/interrupt — without this trap,
# Ctrl+C only reliably stopped whichever process the terminal's foreground
# process group happened to signal, leaving the other running orphaned.
cleanup() {
    [ -n "${API_PID:-}" ] && kill "$API_PID" 2>/dev/null || true
    [ -n "${SERVER_PID:-}" ] && kill "$SERVER_PID" 2>/dev/null || true
}
trap cleanup SIGINT SIGTERM EXIT

# ── 5. Start the API control-plane (port 8000) ──────────────────────────────
# frontend/main.py's _api_port() connects here — NOT to the voice server's
# GuiHub websocket (port 8766) below. Without this, run_backend.sh (and
# start-friday.sh, which just chains this + run_frontend.sh) would bring up
# the voice loop fine, but the GUI would sit on "backend offline — connect
# call failed (127.0.0.1, 8000)" forever, because nothing had ever started
# the service it actually talks to.
echo "Starting FRIDAY API control-plane (port $API_PORT)..."
(cd "$DIR" && env PYTHONPATH="$DIR" "$PYTHON_PATH" -m uvicorn apps.api.main:app \
    --host "$API_HOST" --port "$API_PORT" --log-level warning) &
API_PID=$!

echo "  Waiting for the API to come up..."
API_MAX_WAIT=60
for i in $(seq 1 $API_MAX_WAIT); do
    sleep 1
    # Check the process is still alive BEFORE trusting curl. curl only proves
    # SOMETHING answers on $API_PORT — if a stale process from an earlier run
    # is still bound to it, our new uvicorn dies on bind (address already in
    # use) but curl against the OLD process still succeeds, which used to
    # print a false "[✓] API ready" while silently masking the bind failure.
    if ! kill -0 "$API_PID" 2>/dev/null; then
        if curl -sf "http://127.0.0.1:$API_PORT/health/live" >/dev/null 2>&1; then
            echo "  [!] Our API process died, but something else is already answering on port $API_PORT."
            echo "      Likely a stale instance from an earlier run — stop it first (check: lsof -i :$API_PORT)."
        else
            echo "  [!] API process exited unexpectedly — the GUI will not be able to connect."
        fi
        break
    fi
    if curl -sf "http://127.0.0.1:$API_PORT/health/live" >/dev/null 2>&1; then
        echo "  [✓] API ready (${i}s)"
        break
    fi
    if [ "$i" -eq $API_MAX_WAIT ]; then
        echo "  [!] API did not respond in ${API_MAX_WAIT}s — continuing anyway."
    fi
done

# ── 6. Start the voice backend, then wait until it's ready ──────────────────
echo "Starting FRIDAY backend server..."
# The voice/vision process is a media adapter. All reasoning, tools, memory,
# policy and approvals must go through the API's one authoritative runtime;
# strict mode prevents a silent second local brain if that runtime is down.
env PYTHONPATH="$DIR" \
    FRIDAY_RUNTIME_CLIENT=true \
    FRIDAY_RUNTIME_STRICT=true \
    FRIDAY_RUNTIME_URL="http://127.0.0.1:$API_PORT" \
    "$PYTHON_PATH" server.py "$@" &
SERVER_PID=$!

# Poll for the ready-file that server.py writes once models + MCP are loaded.
# After 120 s it only stops reporting: a first start may still be downloading.
echo "  Waiting for backend to finish loading..."
MAX_WAIT=120
for i in $(seq 1 $MAX_WAIT); do
    sleep 1
    if [ -f "$READY_FILE" ]; then
        echo "  [✓] Backend ready (${i}s)"
        break
    fi
    # If the server process died unexpectedly, stop waiting
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "  [!] Backend process exited unexpectedly."
        exit 1
    fi
    if [ "$i" -eq $MAX_WAIT ]; then
        echo "  [!] Backend did not signal ready in ${MAX_WAIT}s — it may still be loading."
    fi
done

# Hand control back to the server process (wait keeps the terminal attached)
echo "[friday] backend is live. Press Ctrl+C to stop."
wait "$SERVER_PID"
