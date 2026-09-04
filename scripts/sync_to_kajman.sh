#!/bin/bash
# Push local code to kajman (data/, runs/ and the venv stay server-side).
#
# Two things here were wrong and cost real work to notice:
#
# 1. The destination was /data/prusek/compression-bench, which does not exist -- the tree is
#    /data/prusek/SUJBOT_benchmarks. A sync to the old path silently created an empty repo
#    beside the real one, and every chain script that cd'd there ran against no data. A
#    compatibility symlink now points the old name at the new one, but the canonical path
#    belongs here.
#
# 2. It ran with --delete. The server tree is NOT a subset of this repo: it holds ~40 model
#    configs behind published numbers (the nemotron-colembed-v2-8b-t*/-f*/-fp16 truncation
#    ladder that Table 2's dose-response is built from, among others) which never made it
#    back into git. A --delete sync would have deleted them, and the loss would have surfaced
#    only when someone tried to reproduce the figure. Deletion is therefore OPT-IN, and the
#    dry run it prints first is the point, not a formality.
#
#   ./scripts/sync_to_kajman.sh              # additive: never removes anything server-side
#   ./scripts/sync_to_kajman.sh --with-delete  # shows what would go, then asks
set -euo pipefail
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DEST=${KAJMAN_DEST:-kajman:/data/prusek/SUJBOT_benchmarks/}
EXCLUDES=(--exclude '.git/' --exclude '.venv/' --exclude 'data/' --exclude 'runs/' --exclude 'dist/'
          --exclude '__pycache__/' --exclude '*.egg-info/')

if [ "${1:-}" = "--with-delete" ]; then
  echo "Files that would be DELETED on $DEST:"
  rsync -avzn --delete "${EXCLUDES[@]}" "$REPO_DIR/" "$DEST" | grep '^deleting ' || echo "  (none)"
  read -r -p "Proceed with deletion? [y/N] " reply
  [ "$reply" = "y" ] || { echo "aborted"; exit 1; }
  exec rsync -avz --delete "${EXCLUDES[@]}" "$REPO_DIR/" "$DEST"
fi

exec rsync -avz "${EXCLUDES[@]}" "$REPO_DIR/" "$DEST"
