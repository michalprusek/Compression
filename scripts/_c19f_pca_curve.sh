#!/bin/bash
# C19f: a full PCA-k trajectory beside the prefix-truncation curve of Fig. 1.
#
# What this fixes. Sec. 5 admits the weakest link in the width argument: a prefix moves usable
# width and d together, so the truncation sweep alone cannot separate the spectral descriptor
# from the 1/sqrt(d) behaviour of sign codes. Four points (native, PCA-1641, PCA-128,
# prefix-256) currently do the separating, and the paper says so -- "the dissociation rests on
# the ordering of four points rather than an orthogonal manipulation".
#
# A second full trajectory is the cheap way to strengthen that. PCA-k and prefix-k reach the
# same d by different routes and land at DIFFERENT usable widths, so plotting both against
# usable width and against d answers the question directly: if the deficits collapse onto one
# curve in usable width and onto two in d, the descriptor is doing the work and d is not.
#
# No GPU embedding and no refit: every k below is <= 1641, the width of the components already
# in the vidore19000s0-colembed-k1641 fit. Scoring 2,419 queries against 19,252 pages at six
# widths is the whole cost.
#
# --family 4096f, not the native-dim dispatch: these specs must NOT become part of what a
# normal ColEmbed grid run expands to, or every future ledger rebuild -- and the counts the
# paper quotes from it -- would move.
set -u
cd /data/prusek/SUJBOT_benchmarks
source scripts/_c19_gpu_gate.sh
export HF_HOME=/data/prusek/SUJBOT_benchmarks/data/hf_cache
export BENCH_DATA_ROOT=/data/prusek/SUJBOT_benchmarks/data
export PYTHONPATH=src:scripts
export TOKENIZERS_PARALLELISM=false
PY=/data/prusek/venvs/nemoret/bin/python
CPU=/data/prusek/SUJBOT_benchmarks/.venv/bin/python
M=nemotron-colembed-v2-8b
VC=data/index/vidore_v3/$M/image/mv_pooled_all
VQ=data/index/vidore_v3/$M/_queries_english.npz
FIT=data/index/_r1_fits/vidore19000s0-colembed-k1641
log () { echo "$(date '+%m-%d %H:%M:%S') [F] $*"; }
echo $$ > data/logs/c19f.pid

wait_for_gpus
export CUDA_VISIBLE_DEVICES=${GPU:-1}

log "=== usable width of each PCA-k representation (CPU, no model)"
# The descriptor reading for the projected representation, not for the native one: this is the
# x-axis of the new trajectory, and it is read the same way as every row of Table 1.
for k in 1641 1024 512 256 192 128; do
  $CPU -u scripts/r1_usable_width.py --cache-dir "$VC" --label "$M-pca$k" \
    --pca-path "$FIT/pca.npz" --pca-dims "$k" \
    --out runs/r1_cert/usable_width.json || exit 1
done

log "=== score the PCA-k curve at high power (2,419 queries, 19,252 pages)"
$PY -u scripts/r1_grid.py --transform-workers 12 --model $M --dataset vidore_v3 \
  --point all --seed s0 --family 4096f --fit-tag vidore19000s0-colembed-k1641 \
  --device cuda --queries-npz "$VQ" --cache-dir "$VC" || exit 1

log "=== C19F_DONE"
