#!/bin/bash
# E2 (runs/r1_cert/PREREGISTRATION_head_vs_untrained_128.md, OpenTimestamped before this ran):
# on the cached PRE-HEAD states of the three head-bypassed checkpoints, three 128-d projections
# -- the published head W (offline), PCA-128, Haar-128 -- each scored at full precision and
# binarized. Arm H (the shipped index) is already in the battery.
#
# The head extraction loads each checkpoint once on GPU ${GPU:-1} for a few seconds (the adapter
# hard-codes cuda:0); that is the only GPU use. Fits and scoring run on CPU, because on
# 2026-09-30 both L40S were held by another user's training sweep.
set -u
cd /data/prusek/SUJBOT_benchmarks
export HF_HOME=/data/prusek/SUJBOT_benchmarks/data/hf_cache  # online: the HF cache was deleted 2026-09-09, heads must re-download
export BENCH_DATA_ROOT=/data/prusek/SUJBOT_benchmarks/data
export PYTHONPATH=src:scripts
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${THREADS:-32} MKL_NUM_THREADS=${THREADS:-32}
PY=/data/prusek/venvs/colnomic/bin/python
CPU=/data/prusek/SUJBOT_benchmarks/.venv/bin/python
log () { echo "$(date '+%m-%d %H:%M:%S') [E2] $*"; }
echo $$ > data/logs/e2.pid

for M in colmodernvbert-pre colsmol-500m-pre colpali-v1.3-pre; do
  C=data/index/vidore_v3/$M/image/mv_pooled_all
  Q=data/index/vidore_v3/$M/_queries_english.npz
  log "=== $M: projections (head W via GPU ${GPU:-1}, Haar)"
  CUDA_VISIBLE_DEVICES=${GPU:-1} $PY -u scripts/_e2_make_projections.py --model $M || exit 1
  log "=== $M: PCA-128 fit (ladder 19000/s0, the paper's fit convention)"
  $CPU -u scripts/r1_fit.py --cache-dir "$C" --dataset vidore_v3 \
    --pages-json data/index/vidore_v3/_r1_ladder.json --point 19000 --seed s0 \
    --fit-tag "vidore19000s0-$M-pca" --pca-dims 128 || exit 1
  for ARM in headW pca haar; do
    log "=== $M: arm $ARM -- pca128 + bin-pca128, CPU"
    $PY -u scripts/r1_grid.py --transform-workers 12 --model $M --dataset vidore_v3 \
      --point all --seed s0 --family pre128 --fit-tag "vidore19000s0-$M-$ARM" \
      --tag-suffix "e2$ARM" --only pca128,bin-pca128 --device cpu \
      --queries-npz "$Q" --cache-dir "$C" || exit 1
  done
done
log "=== E2_DONE"
