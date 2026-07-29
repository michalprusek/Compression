#!/bin/bash
# C15: the retrieval half of the truncation dose-response, after C13 finishes slicing.
#
# C13 built the sliced caches and measured their spectra, but its retrieval step failed at 2048
# (the sliced widths had no model config; r1_grid loads one for the model name) and at 1024 and
# 512 (KeyError 'pca_dims': the minimal grid families it added lacked keys expand_grid indexes
# unconditionally). 256 SUCCEEDED, once C13's own PCA step had rewritten the grid -- the 256
# rung in the ledger comes from that C13 run dir, not from this script.
#
# Only `full` and `bin` are needed. Binarization is fit-free, so no basis has to be refitted per
# width, and the comparison is exactly the one the paper already reports for the native encoder
# (-0.001) and the 128-d truncation (+0.047) -- an 8x operator applied inside each representation.
set -u
# pipefail is load-bearing here: every stage is written `cmd ... | grep ... || log FAILED`,
# and without it the guard reads grep's or tail's exit status, not python's. tail always
# exits 0, so those guards could never fire at all -- including the ones around the
# battery and ledger rebuilds, which produce every certificate the paper cites.
set -o pipefail
cd /data/prusek/SUJBOT_benchmarks
E="HF_HOME=/data/prusek/SUJBOT_benchmarks/data/hf_cache PYTHONPATH=src:scripts"
VENV=.venv/bin/python
CE=nemotron-colembed-v2-8b
ORDER=(finance_fr finance_en computer_science hr energy industrial pharmaceuticals physics)
log() { echo "$(date '+%m-%d %H:%M:%S') $*"; }

log "waiting for C13 to finish slicing"
for i in $(seq 1 240); do
  grep -q "C13_DONE" data/logs/c13_width.log 2>/dev/null && { log "C13 done"; break; }
  sleep 60
done

for W in 2048 1024 512 256; do
  M=$CE-t$W
  [ -d "data/index/vidore_v3/$M/image" ] || { log "no cache for $W, skipping"; continue; }
  CACHE=()
  for s in "${ORDER[@]}"; do CACHE+=(--cache-dir "data/index/vidore_v3/$M/image/mv_subset_$s"); done
  log "=== retrieval at width $W"
  env $E $VENV -u scripts/r1_grid.py --transform-workers 12 \
    --model "$M" --dataset vidore_v3 --point all --seed s0 \
    --fit-tag vidore19000s0-colembed --device cuda --only full,bin \
    --queries-npz "data/index/vidore_v3/$M/_queries_english.npz" \
    "${CACHE[@]}" 2>&1 | grep -E "^\[ok\]|error|Error" || log "!! FAILED $W"
done

log "=== C15_DONE"
