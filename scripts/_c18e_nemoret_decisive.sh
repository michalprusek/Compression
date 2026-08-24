#!/bin/bash
# C18e: the stages that decide the pre-registered prediction, pulled out of lane A onto the
# free GPU.
#
# Lane A was ordered sweep-then-high-power, which put 276 descriptive 92-query runs ahead of
# the seven 2,419-query runs the prediction actually turns on. That was the wrong order and
# cost about a day: a result that can falsify the paper's descriptor should not queue behind a
# trajectory that cannot. Lane B finished and left a GPU idle, so these run there now.
#
# No collision with lane A. Run dirs are keyed by (model, dataset, point, seed, method) and
# r1_grid skips any spec whose completed dir already exists, so whichever of the two reaches a
# stage second simply skips it. Same reason this is safe to relaunch.
set -u
cd /data/prusek/SUJBOT_benchmarks
export HF_HOME=/data/prusek/SUJBOT_benchmarks/data/hf_cache
export BENCH_DATA_ROOT=/data/prusek/SUJBOT_benchmarks/data
export PYTHONPATH=src:scripts
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=1
PY=/data/prusek/venvs/nemoret/bin/python
M=nemoret-colembed-3b-v1
VC=data/index/vidore_v3/$M/image/mv_pooled_all
FC=data/index/vidore_v3/$M-fp16/image/mv_pooled_all
VQ=data/index/vidore_v3/$M/_queries_english.npz
ONLY=full,bin,bin-pca256,pca384,pcapq256m64,stack-pool50-pca256-m64,pool50
log () { echo "$(date '+%m-%d %H:%M:%S') [E] $*"; }
echo $$ > data/logs/c18e.pid

if [ ! -f runs/r1_cert/PREREGISTRATION_nemoret.md ]; then
  log "REFUSING TO RUN: the prediction is not on file."
  exit 2
fi

log "=== ViDoRe high-power point: all 2,419 EN queries at 19,252 pages"
log "    this is the stage the pre-registered prediction is about"
$PY -u scripts/r1_grid.py --transform-workers 12 --model $M --dataset vidore_v3 \
  --point all --seed s0 --fit-tag vidore19000s0-nemoret --device cuda \
  --only $ONLY --queries-npz "$VQ" --cache-dir "$VC" || exit 1

log "=== ViDoRe EigQ family at high power"
$PY -u scripts/r1_spectral.py --model $M --dataset vidore_v3 --point all --seed s0 \
  --eq 3,2,1 --with-baselines --device cuda --transform-workers 12 \
  --queries-npz "$VQ" || exit 1

log "=== substrate: full and binarization on the fp16 twin, same queries"
$PY -u scripts/r1_grid.py --transform-workers 12 --model $M-fp16 --dataset vidore_v3 \
  --point all --seed s0 --fit-tag vidore19000s0-nemoret --device cuda \
  --only full,bin --queries-npz "$VQ" --cache-dir "$FC" || exit 1

log "=== substrate: pre-registered int8-vs-fp32 Spearman gate"
$PY -u scripts/r1_int8_check.py --model $M --dataset vidore_v3 --languages english \
  --n-pages 120 --out-json runs/r1_int8_check_nemoret.json || exit 1

log "=== C18E_DONE"
