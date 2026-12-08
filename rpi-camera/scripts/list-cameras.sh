#!/usr/bin/env bash
# Runs on the Pi. Lists video devices, their stable paths and supported MJPEG modes.
set -euo pipefail

echo "== Devices"
v4l2-ctl --list-devices || true

echo
echo "== Stable paths (use one of these as CAMERA_DEVICE)"
ls -l /dev/v4l/by-id/ 2>/dev/null || echo "(none)"

for dev in /dev/video*; do
  # Only capture devices that actually list formats
  if formats="$(v4l2-ctl -d "$dev" --list-formats-ext 2>/dev/null)" && grep -q "Size" <<<"$formats"; then
    echo
    echo "== $dev"
    echo "$formats"
  fi
done
