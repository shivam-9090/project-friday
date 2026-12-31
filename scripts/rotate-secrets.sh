#!/usr/bin/env bash
# ── Rotate FRIDAY's secrets ───────────────────────────────────────────────────
# Generates fresh values for JWT_SECRET, PHONE_HUB_TOKEN and POSTGRES_PASSWORD,
# writes them into .env and infra/systemd/friday.env, and syncs the Postgres
# role password so the existing data volume keeps working.
#
# Secrets are never echoed to stdout — read them out of .env if you need one.
#
#   ./scripts/rotate-secrets.sh            rotate everything
#   ./scripts/rotate-secrets.sh --app-only rotate JWT + phone token, leave the DB
#
# Run this after any git history leak, and once on a fresh checkout.
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$DIR"

APP_ONLY=0
[[ "${1:-}" == "--app-only" ]] && APP_ONLY=1

ENV_FILE="$DIR/.env"
SYSTEMD_ENV="$DIR/infra/systemd/friday.env"

if [ ! -f "$ENV_FILE" ]; then
    echo "[rotate] no .env found — copying from .env.example first"
    cp "$DIR/.env.example" "$ENV_FILE"
fi
if [ ! -f "$SYSTEMD_ENV" ] && [ -f "$SYSTEMD_ENV.example" ]; then
    echo "[rotate] no infra/systemd/friday.env — copying from the template"
    cp "$SYSTEMD_ENV.example" "$SYSTEMD_ENV"
fi

# Refuse to write live secrets into a file git is tracking.
for f in "$ENV_FILE" "$SYSTEMD_ENV"; do
    if git -C "$DIR" ls-files --error-unmatch "$f" >/dev/null 2>&1; then
        echo "[rotate] ABORT: $f is tracked by git. Run:"
        echo "           git rm --cached $(realpath --relative-to="$DIR" "$f")"
        echo "         and make sure it is listed in .gitignore first."
        exit 1
    fi
done

BACKUP="$ENV_FILE.bak.$(date +%Y%m%d%H%M%S)"
cp "$ENV_FILE" "$BACKUP"
chmod 600 "$BACKUP"
echo "[rotate] backed up current .env -> $(basename "$BACKUP")"

gen() { python3 -c "import secrets;print(secrets.token_urlsafe($1))"; }

NEW_JWT="$(gen 48)"
NEW_PHONE="$(gen 32)"
NEW_PG="$(gen 24)"

# set_kv <file> <key> <value> — replace in place, append if absent.
set_kv() {
    local file="$1" key="$2" val="$3"
    [ -f "$file" ] || return 0
    if grep -q "^${key}=" "$file"; then
        python3 - "$file" "$key" "$val" <<'PY'
import sys
path, key, val = sys.argv[1], sys.argv[2], sys.argv[3]
lines = open(path, encoding="utf-8").read().splitlines(keepends=True)
out = []
for line in lines:
    if line.startswith(key + "="):
        nl = "\n" if line.endswith("\n") else ""
        out.append(f"{key}={val}{nl}")
    else:
        out.append(line)
open(path, "w", encoding="utf-8").write("".join(out))
PY
    else
        printf '%s=%s\n' "$key" "$val" >> "$file"
    fi
}

set_kv "$ENV_FILE" JWT_SECRET       "$NEW_JWT"
set_kv "$ENV_FILE" PHONE_HUB_TOKEN  "$NEW_PHONE"
set_kv "$SYSTEMD_ENV" JWT_SECRET      "$NEW_JWT"
set_kv "$SYSTEMD_ENV" PHONE_HUB_TOKEN "$NEW_PHONE"
echo "[rotate] JWT_SECRET and PHONE_HUB_TOKEN rotated"

if [ "$APP_ONLY" -eq 0 ]; then
    # The Postgres data volume was initialised with the OLD password, so the
    # role must be altered inside the running container — changing .env alone
    # locks you out of your own database.
    if docker ps --format '{{.Names}}' | grep -q '^friday-postgres$'; then
        PGUSER_NAME="$(grep '^POSTGRES_USER=' "$ENV_FILE" | cut -d= -f2-)"
        PGDB_NAME="$(grep '^POSTGRES_DB=' "$ENV_FILE" | cut -d= -f2-)"
        docker exec -e NEWPG="$NEW_PG" friday-postgres \
            psql -v ON_ERROR_STOP=1 -U "$PGUSER_NAME" -d "$PGDB_NAME" \
            -c "ALTER ROLE \"$PGUSER_NAME\" WITH PASSWORD '$NEW_PG';" >/dev/null
        set_kv "$ENV_FILE" POSTGRES_PASSWORD "$NEW_PG"
        set_kv "$SYSTEMD_ENV" POSTGRES_PASSWORD "$NEW_PG"
        echo "[rotate] POSTGRES_PASSWORD rotated and applied to friday-postgres"
    else
        echo "[rotate] SKIPPED POSTGRES_PASSWORD — friday-postgres is not running."
        echo "         Start it (docker compose -f infra/compose/docker-compose.yaml up -d postgres)"
        echo "         then re-run this script, or the .env password and the volume will diverge."
    fi
fi

chmod 600 "$ENV_FILE"
[ -f "$SYSTEMD_ENV" ] && chmod 600 "$SYSTEMD_ENV"

echo "[rotate] done. Re-pair any phone/device — old JWTs are now invalid."
