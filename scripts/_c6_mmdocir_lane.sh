#!/bin/bash
# C6: certify the three ViDoRe-only encoders on MMDocIR as well, so the corpus-invariance claim
# rests on four encoders instead of two.
#
# Why this matters more than anything else outstanding: the paper's headline is that tolerance
# does not depend on the corpus, but MMDocIR currently holds only ColEmbed and ColNomic, so every
# cross-corpus statement rests on two checkpoints while the encoder table advertises four. A
# reviewer meets that gap in the certification table before reaching the limitations section.
#
# Called as: _c6_mmdocir_lane.sh <gpu> <model>...   (one lane per GPU, models run in sequence)
#
# Env is assigned INLINE on every command, never via a preceding export: an ssh command inherits
# HF_HOME=/data2/prusek/.cache/huggingface from the login profile, and that cache holds none of
# these models. HF_HUB_OFFLINE is deliberately NOT set -- it breaks the ColQwen and ColPali
# processor load, which resolves a tokenizer config through the base repo, and the box has
# connectivity.
set -u
cd /data/prusek/SUJBOT_benchmarks
GPU="$1"; shift

E="HF_HOME=/data/prusek/SUJBOT_benchmarks/data/hf_cache PYTHONPATH=src:scripts BENCH_STORE_FP16=1"
VENV=.venv/bin/python
CQVENV=/data/prusek/venvs/colnomic/bin/python

log() { echo "$(date '+%m-%d %H:%M:%S') [gpu$GPU] $*"; }

for MODEL in "$@"; do
  # ColQwen and ColPali need the colpali/pylate stack; the truncated ColEmbed uses the repo venv.
  case "$MODEL" in
    colqwen25-3b|colpali-v1.3) PY=$CQVENV ;;
    *)                          PY=$VENV   ;;
  esac
  # Fit tags carry a short model suffix, matching mmdocir-colembed / mmdocir-colnomic.
  case "$MODEL" in
    colqwen25-3b)                    TAG=mmdocir-colqwen ;;
    colpali-v1.3)                    TAG=mmdocir-colpali ;;
    nemotron-colembed-v2-8b-d128)    TAG=mmdocir-d128    ;;
    *)                               TAG=mmdocir-$MODEL  ;;
  esac
  CACHE=data/index/mmdocir/$MODEL/image/mv_pooled_all
  QNPZ=data/index/mmdocir/$MODEL/_queries_english.npz

  log "=== $MODEL -> $TAG"

  if [ ! -d "$CACHE" ] || [ -z "$(ls $CACHE/*.npz 2>/dev/null)" ]; then
    log "embedding MMDocIR (20,395 pages)"
    env CUDA_VISIBLE_DEVICES="$GPU" $E $PY -u scripts/r1_embed_corpus.py \
      --model "$MODEL" --dataset mmdocir || { log "!! FAILED embed $MODEL"; continue; }
  else
    log "cache already present, skipping embed"
  fi

  if [ ! -f "$QNPZ" ]; then
    log "query dump"
    env CUDA_VISIBLE_DEVICES="$GPU" $E $PY -u scripts/r1_dump_queries.py \
      --model "$MODEL" --dataset mmdocir --languages english \
      || { log "!! FAILED qdump $MODEL"; continue; }
  fi

  # All three are 128-dimensional, so they get the same fit grid the native 128-d encoders get.
  # That matching is deliberate: a wider grid would not be comparable across the corpus axis.
  if [ ! -f "data/index/_r1_fits/$TAG/pqpca64_m16.npz" ]; then
    log "fitting PCA/PQ bases (128-d grid)"
    env $E $VENV -u scripts/r1_fit.py --cache-dir "$CACHE" --fit-tag "$TAG" \
      --pca-dims 64 32 16 --pq "64:32,16" "32:8" || { log "!! FAILED fit $MODEL"; continue; }
  fi

  log "certifying classic operators"
  env CUDA_VISIBLE_DEVICES="$GPU" $E $PY -u scripts/r1_grid.py --transform-workers 8 \
    --model "$MODEL" --dataset mmdocir --point all --seed s0 \
    --fit-tag "$TAG" --device cuda --only full,pool50,pool33,pool25,bin,pcapq64m16 \
    --queries-npz "$QNPZ" || log "!! FAILED grid $MODEL"

  # r1_spectral fits its own spectral basis and evaluates the eq family in one pass.
  log "certifying eq family"
  env CUDA_VISIBLE_DEVICES="$GPU" $E $PY -u scripts/r1_spectral.py \
    --model "$MODEL" --dataset mmdocir --point all --seed s0 \
    --eq 3,2,1 || log "!! FAILED eq $MODEL"

  log "=== $MODEL done"
done

log "=== C6_LANE_DONE"
