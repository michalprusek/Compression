#!/bin/bash
# Push local code to kajman (data/, runs/ and venv stay server-side).
set -euo pipefail
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
rsync -avz --delete \
  --exclude '.git/' --exclude '.venv/' --exclude 'data/' --exclude 'runs/' \
  --exclude '__pycache__/' --exclude '*.egg-info/' \
  "$REPO_DIR/" kajman:/data/prusek/compression-bench/
