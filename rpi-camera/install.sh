#!/usr/bin/env bash
# Runs ON the Pi (as root). Installs ustreamer and the cookcam systemd service.
# Usually invoked by ./deploy.sh from your laptop; safe to re-run.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"

if [[ $EUID -ne 0 ]]; then
  echo "Run as root: sudo $0" >&2
  exit 1
fi

echo "==> Installing packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq ustreamer v4l-utils avahi-daemon

echo "==> Installing config to /etc/cookcam/camera.env"
install -d -m 755 /etc/cookcam
install -m 644 "$HERE/camera.env" /etc/cookcam/camera.env

echo "==> Disabling Wi-Fi power saving (prevents stream stalls)"
install -d -m 755 /etc/NetworkManager/conf.d
cat > /etc/NetworkManager/conf.d/cookcam-wifi-powersave-off.conf <<'EOF'
[connection]
# 2 = disable power saving
wifi.powersave = 2
EOF
if systemctl is-active --quiet NetworkManager; then
  systemctl reload NetworkManager || true
fi

echo "==> Installing systemd service"
install -m 644 "$HERE/cookcam.service" /etc/systemd/system/cookcam.service
systemctl daemon-reload
systemctl enable cookcam.service >/dev/null
systemctl restart cookcam.service

# shellcheck disable=SC1091
source /etc/cookcam/camera.env
sleep 2
if systemctl is-active --quiet cookcam.service; then
  echo "==> cookcam is running: http://$(hostname).local:${STREAM_PORT}/stream"
else
  echo "!! cookcam failed to start. Last log lines:" >&2
  journalctl -u cookcam.service -n 30 --no-pager >&2
  exit 1
fi
