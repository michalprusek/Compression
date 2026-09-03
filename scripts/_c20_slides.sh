#!/bin/bash
# C20: the third corpus -- REAL-MM-RAG slides (FinSlides + TechSlides), every encoder.
#
#   GPU=1 bash scripts/_c20_slides.sh smoke  colnomic-multimodal-7b colqwen25-3b ...
#   GPU=1 bash scripts/_c20_slides.sh run    colnomic-multimodal-7b colqwen25-3b ...
#
# REFUSES TO SCORE until runs/r1_cert/PREREGISTRATION_slides_corpus.md exists: the corpus
# claim is only a tested prediction if the predictions were on disk before the first score.
#
# Modelled on _c6_mmdocir_lane.sh (a pooled corpus, point "all", one fit tag per encoder), with
# three things it did not have. A SMOKE stage runs the real call path on eight slides per
# encoder before any multi-hour embed, because the per-unit properties (token width, padding,
# byte accounting) have each been wrong before in ways that scored as a number rather than
# raising. The venv is chosen PER ENCODER, since no single environment loads every checkpoint
# any more (the 8B needs transformers 5 + SDPA; NemoRet needs flash-attn; see the -sdpa config).
# And every stage is idempotent -- an existing cache, dump, fit or run dir is skipped -- so the
# script can be relaunched at any point and on either GPU without redoing work.
#
# Stage order per encoder: embed -> query dump -> fits -> classic grid -> EigQ family. The
# cross-fit (ViDoRe basis on slides, slides basis on ViDoRe) is a separate `crossfit` mode so
# it can wait for the environment-equivalence verdict on ColEmbed.
set -u
cd /data/prusek/SUJBOT_benchmarks
source scripts/_c19_gpu_gate.sh
export HF_HOME=/data/prusek/SUJBOT_benchmarks/data/hf_cache
export BENCH_DATA_ROOT=/data/prusek/SUJBOT_benchmarks/data
export PYTHONPATH=src:scripts
export TOKENIZERS_PARALLELISM=false
DS=realmmrag_slides
PREREG=runs/r1_cert/PREREGISTRATION_slides_corpus.md
CPU=/data/prusek/SUJBOT_benchmarks/.venv/bin/python
COLNOMIC=/data/prusek/venvs/colnomic/bin/python
NEMORET=/data/prusek/venvs/nemoret/bin/python
MODE=${1:?usage: _c20_slides.sh <smoke|run|crossfit|crossfit-reverse> <model> [model ...]}; shift
log () { echo "$(date '+%m-%d %H:%M:%S') [C20-$MODE] $*"; }
echo $$ > "data/logs/c20_${MODE}_gpu${GPU:-x}.pid"

# model -> (short fit tag, venv, family, grid --only, r1_fit dims, r1_fit pq specs, expected dim)
declare -A SHORT VENV FAM ONLY DIMS PQ DIM
def () { SHORT[$1]=$2; VENV[$1]=$3; FAM[$1]=$4; ONLY[$1]=$5; DIMS[$1]=$6; PQ[$1]=$7; DIM[$1]=$8; }
N_ONLY="full,bin,pca64,pcapq64m16,pool50,pool33,pool25"
def colnomic-multimodal-7b     colnomic   $COLNOMIC 128  "$N_ONLY" "64 32 16" "64:32,16 32:8" 128
def colqwen25-3b               colqwen    $COLNOMIC 128  "$N_ONLY" "64 32 16" "64:32,16 32:8" 128
def colpali-v1.3               colpali    $COLNOMIC 128  "$N_ONLY" "64 32 16" "64:32,16 32:8" 128
def colmodernvbert             cmvb       $COLNOMIC 128  "$N_ONLY" "64 32 16" "64:32,16 32:8" 128
def nemotron-colembed-v2-4b    colembed4b $COLNOMIC 2560 "full,bin,bin-pca256,pca320,pcapq256m64,stack-pool50-pca256-m64,pool50,pool33,pool25" "512 384 320 256 128" "256:128,64 128:32" 2560
def nemoret-colembed-3b-v1     nemoret    $NEMORET  3072 "full,bin,pca384,pcapq256m64,stack-pool50-pca256-m64,pool50,pool33,pool25" "512 384 256 128" "256:128,64 128:32" 3072
def nemotron-colembed-v2-8b-sdpa colembed $COLNOMIC 4096 "full,bin,bin-pca256,pca512,pcapq256m64,stack-pool50-pca256-m64,pool50,pool33,pool25" "512 256 128" "256:128,64 128:32" 4096

for M in "$@"; do
  [ -n "${SHORT[$M]:-}" ] || { log "unknown model $M"; exit 2; }
done

if [ "$MODE" != smoke ] && [ ! -f "$PREREG" ]; then
  log "REFUSING: $PREREG missing. File the predictions before scoring."; exit 2
fi
FREE_GB=$(df -BG --output=avail /data | tail -1 | tr -dc 0-9)
[ "$FREE_GB" -ge 80 ] || { log "REFUSING: only ${FREE_GB}G free on /data"; exit 2; }

GATE_GPU=${GPU:-1}
wait_for_gpus
export CUDA_VISIBLE_DEVICES=${GPU:-1}

for M in "$@"; do
  PY=${VENV[$M]}; TAG=slides-${SHORT[$M]}
  CACHE=data/index/$DS/$M/image/mv_pooled_all
  QNPZ=data/index/$DS/$M/_queries_english.npz
  log "=== $M  (venv $(basename $(dirname $(dirname $PY))), family ${FAM[$M]}, fit $TAG)"

  if [ "$MODE" = smoke ]; then
    $PY -u scripts/_c19_smoke.py --model "$M" --expect-dim "${DIM[$M]}" --dataset $DS \
      || { log "!! SMOKE FAILED $M"; exit 1; }
    log "smoke OK $M"; continue
  fi

  # Cross-fit, pre-registered in both directions. Suffixes follow the ledger's convention
  # (ft-<where the basis was fitted>), so `tag_suffix == ""` filters keep excluding them and no
  # count the paper quotes can move. ColEmbed is excluded from both directions by the caller:
  # its ViDoRe basis was fitted on flash-attention embeddings and its slides index is SDPA,
  # so a cross-fit would confound basis transfer with the environment change.
  PCA_ONLY="$(echo "${ONLY[$M]}" | tr , '\n' | grep -E 'pca|stack' | paste -sd,)"
  if [ "$MODE" = crossfit ]; then           # ViDoRe basis -> slides
    VTAG=vidore19000s0-${SHORT[$M]}
    [ -f "data/index/_r1_fits/$VTAG/pca.npz" ] || { log "skip crossfit $M: no $VTAG fit"; continue; }
    [ -f "$QNPZ" ] || { log "skip crossfit $M: no query dump yet"; continue; }
    $PY -u scripts/r1_grid.py --transform-workers 8 --model "$M" --dataset $DS --point all \
      --seed s0 --fit-tag "$VTAG" --tag-suffix ft-vid19k --device cuda \
      --only "$PCA_ONLY" --queries-npz "$QNPZ" || log "!! crossfit grid failed $M"
    continue
  fi
  if [ "$MODE" = crossfit-reverse ]; then   # slides basis -> ViDoRe at 19k (point all)
    [ -f "data/index/_r1_fits/$TAG/pca.npz" ] || { log "skip reverse $M: no $TAG fit yet"; continue; }
    VQ=data/index/vidore_v3/$M/_queries_english.npz
    [ -f "$VQ" ] || { log "skip reverse $M: no ViDoRe query dump"; continue; }
    # r1_grid resolves the ViDoRe cache itself (pooled, else the per-subset dirs in block order)
    $PY -u scripts/r1_grid.py --transform-workers 8 --model "$M" --dataset vidore_v3 --point all \
      --seed s0 --fit-tag "$TAG" --tag-suffix ft-slides --device cuda \
      --only "$PCA_ONLY" --queries-npz "$VQ" || log "!! reverse crossfit failed $M"
    continue
  fi

  # ---- run ----
  if [ ! -d "$CACHE" ] || [ -z "$(ls $CACHE/mv_*.npz 2>/dev/null)" ]; then
    log "embed 4,243 slides"
    $PY -u scripts/r1_embed_corpus.py --model "$M" --dataset $DS || { log "!! embed failed $M"; continue; }
  else
    log "cache present, skipping embed ($(ls $CACHE/mv_*.npz | wc -l) chunks)"
  fi
  if [ ! -f "$QNPZ" ]; then
    $PY -u scripts/r1_dump_queries.py --model "$M" --dataset $DS --languages english \
      || { log "!! query dump failed $M"; continue; }
  fi
  if [ ! -f "data/index/_r1_fits/$TAG/pca.npz" ]; then
    log "fit PCA/PQ (dims ${DIMS[$M]})"
    # shellcheck disable=SC2086
    $CPU -u scripts/r1_fit.py --cache-dir "$CACHE" --fit-tag "$TAG" \
      --pca-dims ${DIMS[$M]} --pq ${PQ[$M]} || { log "!! fit failed $M"; continue; }
  fi
  log "classic grid: ${ONLY[$M]}"
  $PY -u scripts/r1_grid.py --transform-workers 12 --model "$M" --dataset $DS --point all \
    --seed s0 --fit-tag "$TAG" --device cuda --only "${ONLY[$M]}" --queries-npz "$QNPZ" \
    || log "!! grid failed $M"
  log "EigQ family + spectral baselines"
  $PY -u scripts/r1_spectral.py --model "$M" --dataset $DS --point all --seed s0 \
    --eq 3,2,1 --with-baselines --device cuda --transform-workers 12 --queries-npz "$QNPZ" \
    || log "!! spectral failed $M"
  log "=== $M done"
done
log "C20_${MODE^^}_DONE"
