#!/usr/bin/env bash
# ── Let the Friday Companion phone app reach this PC (Ubuntu/ufw) ───────────
# Opens the phone hub (8765) and GUI (8766) websockets to your LOCAL network
# only — not the internet. Run once:  sudo ./allow-phone-firewall.sh
set -e

if ! command -v ufw >/dev/null 2>&1; then
    echo "ufw not installed — no firewall to open (the phone should already connect)."
    exit 0
fi

if ! sudo ufw status | grep -q "Status: active"; then
    echo "ufw is installed but inactive — no firewall is blocking (nothing to do)."
    exit 0
fi

# restrict to RFC1918 LAN ranges so these ports are never internet-exposed
for NET in 192.168.0.0/16 10.0.0.0/8 172.16.0.0/12; do
    sudo ufw allow from "$NET" to any port 8765 proto tcp comment 'friday phone hub'
    sudo ufw allow from "$NET" to any port 8766 proto tcp comment 'friday gui ws'
done

echo
echo "done. the phone app can now reach FRIDAY on this machine's LAN IP:"
hostname -I | awk '{print "    ws://" $1 ":8765   (set this + your token in the app)"}'
