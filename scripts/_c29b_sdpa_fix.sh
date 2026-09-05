#!/bin/bash
# C29b: the published ColEmbed PCA->PQ rows cite fit tag vidore19000s0-colembed, whose pca.npz was
# overwritten on 2026-07-29 with a 192-component file; the 1,641-component fit (k1641, 2026-08-04)
# is the only wide basis left. Stage 1 asks whether k1641 IS the published basis by re-scoring the
# published pcapq256m64 cell on the ORIGINAL int8 index under it (ledger: 0.62486). Stage 2 scores
# the SDPA index with the same fits. Both on GPU 0.
set -u -o pipefail
cd /data/prusek/SUJBOT_benchmarks
export HF_HOME=/data/prusek/SUJBOT_benchmarks/data/hf_cache BENCH_DATA_ROOT=/data/prusek/SUJBOT_benchmarks/data PYTHONPATH=src:scripts
export CUDA_VISIBLE_DEVICES=0
PY=/data/prusek/venvs/colnomic/bin/python
CE=nemotron-colembed-v2-8b; S=nemotron-colembed-v2-8b-sdpa
log () { echo "$(date "+%m-%d %H:%M:%S") [C29b] $*"; }
C=""; for s in finance_fr finance_en computer_science hr energy industrial pharmaceuticals physics; do C="$C --cache-dir data/index/vidore_v3/$CE/image/mv_subset_$s"; done
log "=== 1/2 reproduce the published pcapq256m64 cell under the k1641 basis (original int8 index)"
$PY -u scripts/r1_grid.py --transform-workers 12 --model $CE --dataset vidore_v3 --point all --seed s0 \
  --fit-tag vidore19000s0-colembed-k1641 --tag-suffix repro-k1641 --device cuda --only pcapq256m64 \
  --queries-npz data/index/vidore_v3/$CE/_queries_english.npz $C 2>&1 | grep -E "^\[ok\]|Error" || { log "FAILED repro"; exit 1; }
log "=== 2/2 SDPA index: bin, pcapq256m64, stack under k1641"
$PY -u scripts/r1_grid.py --transform-workers 12 --model $S --dataset vidore_v3 --point all --seed s0 \
  --fit-tag vidore19000s0-colembed-k1641 --device cuda --only bin,pcapq256m64,stack-pool50-pca256-m64 \
  --queries-npz data/index/vidore_v3/$S/_queries_english.npz --cache-dir data/index/vidore_v3/$S/image/mv_pooled_all 2>&1 | grep -E "^\[ok\]|Error" || { log "FAILED sdpa"; exit 1; }
log "C29B_DONE"
