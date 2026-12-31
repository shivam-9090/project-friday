#!/usr/bin/env bash
# ── Install FRIDAY ───────────────────────────────────────────────────────────
#   ./install.sh                  check, install, pick a model that fits your GPU
#   ./install.sh --check          only report what is missing, change nothing
#   ./install.sh --model NAME     use this Ollama model instead
#   ./install.sh --skip-models    do not download any model
#
# It never uses sudo and never installs system software by itself. When something
# is missing it prints the exact command and stops. Safe to run again.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

CHECK=0; MODEL=""; SKIP_MODELS=0
while [ $# -gt 0 ]; do
    case "$1" in
        --check) CHECK=1 ;;
        --model) MODEL="${2:?--model needs a name}"; shift ;;
        --skip-models) SKIP_MODELS=1 ;;
        -h|--help) sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option: $1 (try --help)"; exit 2 ;;
    esac
    shift
done

ok()   { printf '  \033[32m✓\033[0m %s\n' "$*"; }
warn() { printf '  \033[33m!\033[0m %s\n' "$*"; }
MISSING=0
need() { printf '  \033[31m✗\033[0m %s\n      %s\n' "$1" "$2"; MISSING=1; }
step() { printf '\n\033[1m%s\033[0m\n' "$*"; }
has()  { command -v "$1" >/dev/null 2>&1; }

# ── 1. what this computer has ────────────────────────────────────────────────
step "1/5  Checking your computer"
[ "$(uname -s)" = Linux ] && ok "Linux" || need "Linux is required" "macOS and Windows are not supported yet."
has curl && ok "curl" || need "curl is missing" "sudo apt install curl"
has uv && ok "uv" || need "uv is missing (it installs Python and the packages)" "curl -LsSf https://astral.sh/uv/install.sh | sh"
if has ollama; then
    curl -sf http://localhost:11434/api/version >/dev/null && ok "Ollama is running" || need "Ollama is installed but not running" "ollama serve    (in another terminal)"
else
    need "Ollama is missing (it runs the AI model)" "curl -fsSL https://ollama.com/install.sh | sh"
fi
if has docker; then
    docker info >/dev/null 2>&1 && ok "Docker" || need "Docker is not usable by your user" "sudo systemctl start docker; sudo usermod -aG docker \$USER    (then log out and in)"
    docker compose version >/dev/null 2>&1 && ok "Docker Compose" || need "Docker Compose is missing" "https://docs.docker.com/compose/install/linux/"
else
    need "Docker is missing (it runs the memory database)" "https://docs.docker.com/engine/install/"
fi
LIBS="$( (ldconfig -p 2>/dev/null || /sbin/ldconfig -p) || true)"
APT=()
grep -q 'libportaudio\.so'   <<<"$LIBS" || APT+=(libportaudio2)
grep -q 'libxcb-cursor\.so'  <<<"$LIBS" || APT+=(libxcb-cursor0)
{ has espeak-ng || grep -q 'libespeak-ng\.so' <<<"$LIBS"; } || APT+=(espeak-ng)
[ ${#APT[@]} -eq 0 ] && ok "sound and window libraries" || need "system libraries are missing" "sudo apt install ${APT[*]}"
has npx && ok "Node.js" || warn "Node.js is missing. FRIDAY works, but the optional browser and file add-ons need it."

VRAM=0
if has nvidia-smi; then
    VRAM="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | sort -nr | head -1 | tr -dc 0-9 || true)"
    VRAM="${VRAM:-0}"
fi
# size of the brain, by graphics memory (MiB)
if   [ "$VRAM" -ge 20000 ]; then TIER=full;  AUTO=gpt-oss:20b
elif [ "$VRAM" -ge 10000 ]; then TIER=mid;   AUTO=qwen3.5:9b
else                             TIER=small; AUTO=qwen3.5:4b
fi
MODEL="${MODEL:-$AUTO}"
if [ "$VRAM" -gt 0 ]; then ok "NVIDIA GPU with $((VRAM / 1024)) GB: '$TIER' setup, model $MODEL"
else warn "no NVIDIA GPU found: '$TIER' setup, model $MODEL. Replies will be slow."; fi
FREE_GB="$(df -Pk . | awk 'NR==2 {print int($4/1048576)}')"
case $TIER in full) WANT=35;; mid) WANT=25;; *) WANT=18;; esac
[ "$FREE_GB" -ge "$WANT" ] && ok "$FREE_GB GB of free disk" || warn "only $FREE_GB GB of free disk; a first install can use about $WANT GB"

if [ "$MISSING" -eq 1 ]; then
    printf '\nInstall the items marked ✗, then run this again.\n'; exit 1
fi
if [ "$CHECK" -eq 1 ]; then
    printf '\nEverything needed is here.\n'
    [ -n "${FRIDAY_START:-}" ] || echo 'Run ./install.sh to install.'
    exit 0
fi

# ── 2. python packages, inside this folder (.venv) ───────────────────────────
step "2/5  Installing Python packages into .venv"
uv sync --frozen --no-dev --inexact
ok "packages installed"

# ── 3. private keys and database ─────────────────────────────────────────────
step "3/5  Private keys and memory database"
if [ -f .env ]; then
    ok ".env already exists, keeping your keys"
else
    if docker volume inspect friday_postgres_data >/dev/null 2>&1; then
        echo "  An older FRIDAY database exists on this computer, but its password (.env) is not here."
        echo "  Copy your old .env into this folder and run this again. Nothing was changed."
        exit 1
    fi
    ( umask 077
      gen() { .venv/bin/python -c 'import secrets; print(secrets.token_urlsafe(36))'; }
      sed -e "s|^JWT_SECRET=.*|JWT_SECRET=$(gen)|" \
          -e "s|^PHONE_HUB_TOKEN=.*|PHONE_HUB_TOKEN=$(gen)|" \
          -e "s|^POSTGRES_PASSWORD=.*|POSTGRES_PASSWORD=$(gen)|" .env.example > .env )
    ok "created .env with new random keys (only on this computer)"
fi
docker compose --env-file .env -f infra/compose/docker-compose.yaml up -d --wait postgres redis
ok "database is running"

# ── 4. your settings ─────────────────────────────────────────────────────────
step "4/5  Settings for this computer"
LOCAL=backend/config.local.yaml
if [ -f "$LOCAL" ]; then
    ok "$LOCAL already exists, keeping it"
else
    {
        echo "# Your own settings. They override backend/config.yaml, and git ignores this file."
        echo "llm:"
        echo "  model: $MODEL"
        case "$MODEL" in gpt-oss*) ;; *) echo "  think: false          # low/medium/high only works with gpt-oss" ;; esac
        if [ "$TIER" = mid ]; then
            printf 'stt:\n  model: small\n'
        elif [ "$TIER" = small ]; then
            printf 'stt:\n  model: base\n'
            [ "$VRAM" -eq 0 ] && printf '  device: cpu\n  compute_type: int8\n'
            printf 'vision:\n  enabled: false\nmcp:\n  enabled: false\n'
        fi
        printf 'phone:\n  enabled: false        # turn on when you set up the Android app\n'
    } > "$LOCAL"
    ok "wrote $LOCAL"
fi

# ── 5. models ────────────────────────────────────────────────────────────────
step "5/5  AI models"
if [ "$SKIP_MODELS" -eq 1 ]; then
    warn "skipped. Later: ollama pull $MODEL"
else
    ollama pull "$MODEL"
    [ "$TIER" = small ] || ollama pull qwen2.5vl:3b
    ok "models ready (the voice and hearing models download on first start)"
fi

printf '\n\033[1mDone.\033[0m Start her with:  %s\nThen say "hey friday", or type in the window.\n' "${FRIDAY_START:-./start-friday.sh}"
