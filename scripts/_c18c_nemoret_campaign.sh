#!/bin/bash
# C18c CAMPAIGN: every retrieval score for nemoret-colembed-3b-v1, mirroring what the three
# full-scope encoders already carry -- the 92-query ViDoRe size sweep at full grid, the
# 2,419-query high-power point, the 40k extended point, MMDocIR, and the EigQ family -- plus
# the int8-vs-fp16 substrate check that the fp16 twin exists to make possible.
#
# REFUSES TO START until the pre-registration exists. The descriptor claim this checkpoint
# tests is only evidence if the prediction was written down first, and a chain that scores
# before the prediction is filed destroys that regardless of what anyone intended.
#
# Also refuses to start on an incomplete cache. r1_grid does check that the cache spans the
# corpus, but it checks when it gets there: launching lane B while MMDocIR is still embedding
# buys a loud failure an hour later instead of a wait now.
#
# Not run: points past 40k. wide75k/wide150k draw from the govdocs distractor pool, and at
# 1,802 tokens x 3,072 dims that pool is ~720 GB against ~830 GB free -- a physical limit, not
# a scope choice, and reported as one.
#
# Two lanes, one GPU each. Lane A carries ViDoRe and the substrate check, lane B MMDocIR and
# the extended point (which needs both corpora's caches, hence last).
set -u
cd /data/prusek/SUJBOT_benchmarks
export HF_HOME=/data/prusek/SUJBOT_benchmarks/data/hf_cache
export BENCH_DATA_ROOT=/data/prusek/SUJBOT_benchmarks/data
export PYTHONPATH=src:scripts
export TOKENIZERS_PARALLELISM=false
PY=/data/prusek/venvs/nemoret/bin/python
M=nemoret-colembed-3b-v1
VC=data/index/vidore_v3/$M/image/mv_pooled_all
FC=data/index/vidore_v3/$M-fp16/image/mv_pooled_all
MC=data/index/mmdocir/$M/image/mv_pooled_all
VQ=data/index/vidore_v3/$M/_queries_english.npz
MQ=data/index/mmdocir/$M/_queries_english.npz

LANE=${1:?usage: _c18c_nemoret_campaign.sh <A|B>}
log () { echo "$(date '+%m-%d %H:%M:%S') [$LANE] $*"; }

# The frontier-relevant specs, matching the list ColEmbed's high-power runs use, plus PCA-384
# -- exactly 8x at d=3072, so the two wide encoders meet at a matched ratio under PCA as well
# as under binarization.
ONLY=full,bin,bin-pca256,pca384,pcapq256m64,stack-pool50-pca256-m64,pool50

PREREG=runs/r1_cert/PREREGISTRATION_nemoret.md
echo $$ > "data/logs/c18c_$LANE.pid"

if [ ! -f "$PREREG" ]; then
  log "REFUSING TO RUN: $PREREG does not exist. File the prediction before scoring."
  exit 2
fi
log "pre-registration present ($(wc -l < "$PREREG") lines, last modified $(date -r "$PREREG" '+%F %T'))"

need () {  # <dir> <expected chunks>
  local d=$1 n=$2 have
  while :; do
    have=$(ls "$d"/mv_*.npz 2>/dev/null | wc -l)
    [ "$have" -ge "$n" ] && { log "$d complete ($have/$n chunks)"; return 0; }
    log "waiting for $d ($have/$n chunks)"
    sleep 120
  done
}

if [ "$LANE" = "A" ]; then
  export CUDA_VISIBLE_DEVICES=0
  need "$VC" 301

  log "=== ViDoRe size sweep, full grid, 92 queries"
  for pt in 500 2000 8000 19000; do
    for sd in s0 s1 s2; do
      $PY -u scripts/r1_grid.py --transform-workers 12 --model $M --dataset vidore_v3 \
        --point "$pt" --seed "$sd" --fit-tag "vidore${pt}${sd}-nemoret" --device cuda \
        --queries-npz "$VQ" --cache-dir "$VC" || exit 1
    done
  done

  log "=== ViDoRe high-power point (all 2,419 EN queries at 19,252 pages)"
  $PY -u scripts/r1_grid.py --transform-workers 12 --model $M --dataset vidore_v3 \
    --point all --seed s0 --fit-tag vidore19000s0-nemoret --device cuda \
    --only $ONLY --queries-npz "$VQ" --cache-dir "$VC" || exit 1

  log "=== ViDoRe EigQ family at high power"
  # r1_spectral resolves <index>/<dataset>/<model>/image/mv_pooled_all itself and takes no
  # --cache-dir; it also defaults to CPU, which would be a very slow way to score 19k pages.
  $PY -u scripts/r1_spectral.py --model $M --dataset vidore_v3 --point all --seed s0 \
    --point-label wide19k --eq 3,2,1 --with-baselines --device cuda \
    --transform-workers 12 --queries-npz "$VQ" || exit 1

  # ---- the substrate check the fp16 twin exists for --------------------------------------
  # ColEmbed's version of this compares two SEPARATE embedding runs, so bf16 nondeterminism
  # is mixed into the disagreement. Here both indexes come from one forward pass and one
  # query dump (the base model's -- same weights, so reusing it is correct and removes
  # query-side noise), leaving quantization as the only difference between them.
  log "=== substrate: full and binarization on the fp16 twin, same queries"
  $PY -u scripts/r1_grid.py --transform-workers 12 --model $M-fp16 --dataset vidore_v3 \
    --point all --seed s0 --fit-tag vidore19000s0-nemoret --device cuda \
    --only full,bin --queries-npz "$VQ" --cache-dir "$FC" || exit 1

  log "=== substrate: pre-registered int8-vs-fp32 Spearman gate (same script and bar as ColEmbed)"
  $PY -u scripts/r1_int8_check.py --model $M --dataset vidore_v3 --languages english \
    --n-pages 120 --out-json runs/r1_int8_check_nemoret.json || exit 1

  log "=== C18C_LANE_A_DONE"
else
  export CUDA_VISIBLE_DEVICES=1
  need "$MC" 319

  log "=== MMDocIR high-power point"
  $PY -u scripts/r1_grid.py --transform-workers 12 --model $M --dataset mmdocir \
    --point all --seed s0 --fit-tag mmdocir-nemoret --device cuda \
    --only $ONLY --queries-npz "$MQ" --cache-dir "$MC" || exit 1

  log "=== MMDocIR EigQ family"
  $PY -u scripts/r1_spectral.py --model $M --dataset mmdocir --point all --seed s0 \
    --eq 3,2,1 --with-baselines --device cuda --transform-workers 12 \
    --queries-npz "$MQ" || exit 1

  log "=== extended point wide40k (19,252 ViDoRe + 20,395 MMDocIR distractors)"
  need "$VC" 301
  $PY -u scripts/r1_ext_point.py --transform-workers 12 --model $M \
    --fit-tag vidore19000s0-nemoret --dist-dataset mmdocir --ladder-point all \
    --point-label wide40k --device cuda --only $ONLY \
    --cache-dir "$VC" --cache-dir "$MC" || exit 1

  log "=== C18C_LANE_B_DONE"
fi
