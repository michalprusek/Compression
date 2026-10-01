#!/bin/bash
# C51 (2026-10-01): the three Qwen2.5-VL projected checkpoints at their SHIPPED resolution.
# Pre-registered in runs/r1_cert/PREREGISTRATION_defres.md (+ .ots); refuses to run without it.
# Per model: embed ViDoRe 19k straight to int8 -> English queries -> fit -> full,bin,pool50 -> eq3.
#
#   GPU=1 bash scripts/_c51_defres.sh
set -u -o pipefail
cd /data/prusek/SUJBOT_benchmarks
export HF_HOME=/data/prusek/SUJBOT_benchmarks/data/hf_cache
export BENCH_DATA_ROOT=/data/prusek/SUJBOT_benchmarks/data
export PYTHONPATH=src:scripts
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=${GPU:-1}
export TMPDIR=/data/prusek/tmp; mkdir -p "$TMPDIR"
PY=/data/prusek/venvs/colnomic/bin/python
CPU=/data/prusek/SUJBOT_benchmarks/.venv/bin/python
PRED=runs/r1_cert/PREREGISTRATION_defres.md
log () { echo "$(date '+%m-%d %H:%M:%S') [C51] $*"; }
mkdir -p data/logs; echo $$ > data/logs/c51_defres.pid
{ [ -f "$PRED" ] && [ -f "$PRED.ots" ]; } || { log "REFUSING: $PRED(.ots) missing"; exit 2; }
for pair in colnomic-multimodal-3b-defres:cn3bd colqwen25-3b-defres:cqd colnomic-multimodal-7b-defres:cn7d; do
  M=${pair%%:*}; S=${pair##*:}
  VC=data/index/vidore_v3/$M/image/mv_pooled_all; VQ=data/index/vidore_v3/$M/_queries_english.npz
  log "=== $M: embed"
  if [ -z "$(ls $VC/mv_*.npz 2>/dev/null)" ]; then
    $PY -u scripts/r1_embed_corpus.py --model $M --dataset vidore_v3 || { log "FAILED embed $M"; exit 1; }
  else log "cache present"; fi
  [ -f "$VQ" ] || $PY -u scripts/r1_dump_queries.py --model $M --dataset vidore_v3 --languages english || { log "FAILED queries $M"; exit 1; }
  TAG=vidore19000s0-$S
  log "=== $M: fit"
  [ -f "data/index/_r1_fits/$TAG/pca.npz" ] || $CPU -u scripts/r1_fit.py --cache-dir "$VC" --dataset vidore_v3 \
    --pages-json data/index/vidore_v3/_r1_ladder.json --point 19000 --seed s0 \
    --fit-tag "$TAG" --pca-dims 64 32 16 --pq "64:32,16" "32:8" || { log "FAILED fit $M"; exit 1; }
  log "=== $M: grid full,bin,pool50"
  $PY -u scripts/r1_grid.py --transform-workers 12 --model $M --dataset vidore_v3 --point all --seed s0 \
    --fit-tag "$TAG" --device cuda --only "full,bin,pool50" --queries-npz "$VQ" --cache-dir "$VC" || { log "FAILED grid $M"; exit 1; }
  log "=== $M: eq3"
  $PY -u scripts/r1_spectral.py --model $M --dataset vidore_v3 --point all --seed s0 \
    --eq 3 --device cuda --transform-workers 12 --queries-npz "$VQ" || log "!! eq3 failed for $M (non-fatal)"
  log "=== $M done"
done
log "C51_DONE"
