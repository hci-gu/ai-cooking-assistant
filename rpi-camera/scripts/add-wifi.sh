#!/usr/bin/env bash
# Runs on the Pi (as root). Saves an additional Wi-Fi network WITHOUT switching to it now;
# NetworkManager joins it automatically whenever it's in range.
#   sudo ./add-wifi.sh "SSID" "password" [priority]
# Higher priority wins when several known networks are in range (default 0).
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "usage: sudo $0 <ssid> <password> [priority]" >&2
  exit 1
fi

SSID="$1"
PASS="$2"
PRIORITY="${3:-0}"

nmcli connection delete "$SSID" >/dev/null 2>&1 || true
nmcli connection add type wifi con-name "$SSID" ifname wlan0 ssid "$SSID" \
  wifi-sec.key-mgmt wpa-psk wifi-sec.psk "$PASS" \
  connection.autoconnect yes connection.autoconnect-priority "$PRIORITY" \
  802-11-wireless.powersave 2

echo "Saved '$SSID'. Known networks:"
nmcli -f NAME,TYPE,AUTOCONNECT,AUTOCONNECT-PRIORITY connection show
