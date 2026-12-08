#!/usr/bin/env bash
# Runs on your LAPTOP. Copies this folder to the Pi and runs install.sh there.
#   ./deploy.sh                    # defaults to pi@cookcam.local
#   ./deploy.sh user@192.168.1.42
set -euo pipefail

TARGET="${1:-pi@cookcam.local}"
HERE="$(cd "$(dirname "$0")" && pwd)"

echo "==> Copying files to $TARGET:~/cookcam"
rsync -az --delete --exclude README.md "$HERE/" "$TARGET:cookcam/"

echo "==> Running install.sh on $TARGET"
ssh -t "$TARGET" 'sudo ~/cookcam/install.sh'

HOST="${TARGET#*@}"
PORT="$(grep -E '^STREAM_PORT=' "$HERE/camera.env" | cut -d= -f2)"
echo
echo "Stream:  http://$HOST:${PORT:-8080}/stream"
echo "Test it: open http://$HOST:${PORT:-8080}/ in a browser"
