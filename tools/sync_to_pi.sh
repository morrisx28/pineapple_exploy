#!/usr/bin/env bash
# Copy the controller sources, configs and exported models to the Pi.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/tools/pi_env.sh"

rsync -az --delete -e "$RSYNC_RSH" \
  --exclude '.git' --exclude 'build/' --exclude '__pycache__/' --exclude 'debug/' \
  --exclude 'export/.venv*/' \
  "$ROOT/controller" "$ROOT/models" "$ROOT/tools" "$ROOT/README.md" \
  "$PI:$PI_DIR/"
echo "synced to $PI:$PI_DIR"
