#!/bin/bash
# E1 (runs/r1_cert/PREREGISTRATION_matched_width_heads.md, OpenTimestamped before this ran):
# an UNTRAINED 320-d bottleneck (uncentered PCA) on the head-less ColEmbed and 4b-v2, to set
# against the TRAINED 320-d heads of Tomoro-8B/4B. Scoring only, on the cached int8 embeddings.
#
# CPU, not GPU: on 2026-09-30 both L40S were held by another user's training sweep (the
# _c19_gpu_gate would wait indefinitely, and starting underneath it would slow their queue).
# 2,419 queries x 19,252 pages at d <= 320 is minutes per cell on 96 cores.
#
# --family mw320 + --tag-suffix mwidth: one basis per checkpoint for all seven cells, and no
# unsuffixed ledger row (which every count in the paper filters on) can change.
set -u
cd /data/prusek/SUJBOT_benchmarks
export HF_HOME=/data/prusek/SUJBOT_benchmarks/data/hf_cache HF_HUB_OFFLINE=1
export BENCH_DATA_ROOT=/data/prusek/SUJBOT_benchmarks/data
export PYTHONPATH=src:scripts
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${THREADS:-48} MKL_NUM_THREADS=${THREADS:-48}
log () { echo "$(date '+%m-%d %H:%M:%S') [E1] $*"; }
echo $$ > data/logs/e1.pid

M4=nemotron-colembed-v2-4b
log "=== 4b-v2: mw320 family, basis vidore19000s0-colembed4b"
/data/prusek/venvs/colnomic/bin/python -u scripts/r1_grid.py --transform-workers 12 --model $M4 \
  --dataset vidore_v3 --point all --seed s0 --family mw320 --fit-tag vidore19000s0-colembed4b \
  --tag-suffix mwidth --device cpu \
  --queries-npz data/index/vidore_v3/$M4/_queries_english.npz \
  --cache-dir data/index/vidore_v3/$M4/image/mv_pooled_all || exit 1

M8=nemotron-colembed-v2-8b
# Per-subset cache, and the ORDER is load-bearing (positional page indices) -- same as _c19f.
ORDER=(finance_fr finance_en computer_science hr energy industrial pharmaceuticals physics)
VCARGS=(); for s in "${ORDER[@]}"; do VCARGS+=(--cache-dir "data/index/vidore_v3/$M8/image/mv_subset_$s"); done
log "=== ColEmbed: mw320 family, basis vidore19000s0-colembed-k1641"
/data/prusek/venvs/nemoret/bin/python -u scripts/r1_grid.py --transform-workers 12 --model $M8 \
  --dataset vidore_v3 --point all --seed s0 --family mw320 --fit-tag vidore19000s0-colembed-k1641 \
  --tag-suffix mwidth --device cpu \
  --queries-npz data/index/vidore_v3/$M8/_queries_english.npz "${VCARGS[@]}" || exit 1

log "=== E1_DONE"
