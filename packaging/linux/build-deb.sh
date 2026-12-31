#!/usr/bin/env bash
# ── Build the Linux package ──────────────────────────────────────────────────
#   ./packaging/linux/build-deb.sh     writes dist/project-friday_<version>_all.deb
#
# Only files that git tracks go in, so nothing private can slip into a release.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
cd "$ROOT"

VERSION="$(sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml | head -1)"
WORK="$(mktemp -d)"; trap 'rm -rf "$WORK"' EXIT
PKG="$WORK/pkg"; SHARE="$PKG/usr/share/project-friday"
export SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-$(git log -1 --format=%ct)}"

# ── the program ──────────────────────────────────────────────────────────────
mkdir -p "$SHARE" "$PKG/usr/bin" "$PKG/DEBIAN" dist
git ls-files -z -- . ':!mobile' ':!tests' ':!docs' ':!packaging' ':!.gitignore' \
    ':!CLAUDE.md' ':!allow-phone-firewall.sh' ':!infra/systemd' |
    xargs -0 cp --parents -t "$SHARE"
( cd "$SHARE" && find . -type f -printf '%P\n' | LC_ALL=C sort | xargs -d '\n' sha256sum | sed 's/  / /' ) > "$WORK/files"
mv "$WORK/files" "$SHARE/.package-files"
echo "$VERSION" > "$SHARE/VERSION"

# ── menu entry, icon, licence ────────────────────────────────────────────────
install -m 755 "$HERE/project-friday" "$PKG/usr/bin/project-friday"
install -Dm 644 "$HERE/project-friday.desktop" "$PKG/usr/share/applications/project-friday.desktop"
install -Dm 644 app-logo.png "$PKG/usr/share/icons/hicolor/512x512/apps/project-friday.png"
install -Dm 644 LICENSE "$PKG/usr/share/doc/project-friday/copyright"

# ── package description ──────────────────────────────────────────────────────
cat > "$PKG/DEBIAN/control" <<CONTROL
Package: project-friday
Version: $VERSION
Architecture: all
Maintainer: shivam-9090 <173567273+shivam-9090@users.noreply.github.com>
Installed-Size: $(du -sk "$PKG/usr" | cut -f1)
Depends: bash, coreutils, curl, util-linux, libportaudio2, espeak-ng, libxcb-cursor0, libxcb-icccm4, libxcb-keysyms1, libxcb-shape0, libxcb-xkb1, libxkbcommon-x11-0, libegl1, libgl1, libopengl0, libdbus-1-3, libfontconfig1
Recommends: libnotify-bin
Suggests: docker-ce | docker.io, nodejs
Section: utils
Priority: optional
Homepage: https://github.com/shivam-9090/project-friday
Description: FRIDAY, a voice assistant that lives on your own computer
 Say "hey friday". She listens, answers out loud, remembers you and gets
 things done, with an AI model that runs on your own graphics card.
 .
 The first start checks your computer and downloads the AI model. She also
 needs Docker, Ollama and uv, and tells you how to install what is missing.
CONTROL

find "$PKG" -type d -exec chmod 755 {} +
find "$SHARE" -type f ! -name '*.sh' -exec chmod 644 {} +
find "$SHARE" -type f -name '*.sh' -exec chmod 755 {} +
OUT="dist/project-friday_${VERSION}_all.deb"
dpkg-deb --root-owner-group --build "$PKG" "$OUT" >/dev/null
echo "$OUT  $(du -h "$OUT" | cut -f1)"
