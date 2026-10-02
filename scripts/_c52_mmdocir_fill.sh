#!/bin/bash
# C52: MMDocIR cells for the three projected checkpoints Table 2 lacks there (Tomoro-8B, Tomoro-4B,
# ColNomic-3B), OUTSIDE the 344-test family, under PREREGISTRATION_mmdocir_fill.md. Same stages as
# _c24b_colsmol_mmdocir.sh. The probe cells (full, bin) are scored first.
#
#   GPU=0 bash scripts/_c52_mmdocir_fill.sh tomoro-colqwen3-8b
set -u -o pipefail
cd /data/prusek/SUJBOT_benchmarks
export HF_HOME=/data/prusek/SUJBOT_benchmarks/data/hf_cache
export BENCH_DATA_ROOT=/data/prusek/SUJBOT_benchmarks/data
export PYTHONPATH=src:scripts
export TOKENIZERS_PARALLELISM=false
export TMPDIR=/data2/prusek/tmp
export CUDA_VISIBLE_DEVICES=${GPU:-1}
unset HF_HUB_OFFLINE
PY=/data/prusek/venvs/colnomic/bin/python
CPU=/data/prusek/SUJBOT_benchmarks/.venv/bin/python
PRE=runs/r1_cert/PREREGISTRATION_mmdocir_fill.md
log () { echo "$(date '+%m-%d %H:%M:%S') [C52 ${M:-}] $*"; }
[ -f "$PRE" ] || { echo "REFUSING: $PRE missing"; exit 2; }
for M in "$@"; do
  case "$M" in
    tomoro-colqwen3-8b) TAG=mmdocir-tomoro8b; REST="pca160,pcapq128m32,pool50,pool33,pool25"; FIT='--pca-dims 160 128 64 --pq 128:32 64:16' ;;
    tomoro-colqwen3-4b) TAG=mmdocir-tomoro4b; REST="pca160,pcapq128m32,pool50,pool33,pool25"; FIT='--pca-dims 160 128 64 --pq 128:32 64:16' ;;
    colnomic-multimodal-3b) TAG=mmdocir-cn3b; REST="pca64,pcapq64m16,pool50,pool33,pool25"; FIT='--pca-dims 64 32 16 --pq 64:32,16 32:8' ;;
    *) log "unknown model"; continue ;;
  esac
  MC=data/index/mmdocir/$M/image/mv_pooled_all; MQ=data/index/mmdocir/$M/_queries_english.npz
  log "=== 1/4 embed MMDocIR straight to int8"
  if [ -z "$(ls $MC/mv_*.npz 2>/dev/null)" ]; then
    $PY -u scripts/r1_embed_corpus.py --model $M --dataset mmdocir || { log "!! FAILED embed"; continue; }
  else log "cache present ($(ls $MC/mv_*.npz | wc -l) chunks)"; fi
  [ -f "$MQ" ] || $PY -u scripts/r1_dump_queries.py --model $M --dataset mmdocir --languages english || { log "!! FAILED queries"; continue; }
  log "=== 2/4 fit"
  [ -f "data/index/_r1_fits/$TAG/pca.npz" ] || $CPU -u scripts/r1_fit.py --cache-dir "$MC" --fit-tag "$TAG" $FIT || { log "!! FAILED fit"; continue; }
  log "=== 3/4 probe cells: full, bin"
  $PY -u scripts/r1_grid.py --transform-workers 12 --model $M --dataset mmdocir --point all --seed s0 \
    --fit-tag "$TAG" --device cuda --only "full,bin" --queries-npz "$MQ" --cache-dir "$MC" || { log "!! FAILED probe grid"; continue; }
  log "PROBE_DONE $M"
  log "=== 4/4 remaining grid + EigQ family"
  $PY -u scripts/r1_grid.py --transform-workers 12 --model $M --dataset mmdocir --point all --seed s0 \
    --fit-tag "$TAG" --device cuda --only "$REST" --queries-npz "$MQ" --cache-dir "$MC" || log "!! FAILED rest grid"
  $PY -u scripts/r1_spectral.py --model $M --dataset mmdocir --point all --seed s0 \
    --eq 3,2,1 --with-baselines --device cuda --transform-workers 12 --queries-npz "$MQ" || log "!! FAILED spectral"
  log "MODEL_DONE $M"
done
log "C52_LANE_DONE"
