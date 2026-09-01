#!/bin/bash
# C19a CAMPAIGN: every retrieval score for nemotron-colembed-vl-4b-v2.
#
# REFUSES TO START until runs/r1_cert/PREREGISTRATION_colembed4b.md exists. The descriptor
# claim this checkpoint tests is only evidence if the prediction was written first, and a chain
# that scores before the prediction is filed destroys that regardless of intent.
#
# STAGE ORDER IS THE LESSON FROM _c18e. NemoRet's lane A ran the 92-query sweep before the
# 2,419-query high-power point, putting 276 descriptive runs ahead of the seven the prediction
# actually turns on, and cost about a day. Here the decisive stages run FIRST and the sweep is
# last, so a result that can falsify the paper's descriptor never queues behind a trajectory
# that cannot.
#
# Scope matches NemoRet's and stops at wide40k for the same physical reason: points past 40k
# draw on the govdocs distractor pool, which at 760 tokens x 2,560 dims would be ~260 GB on top
# of everything else. Reported as a limit, not a choice.
set -u
cd /data/prusek/SUJBOT_benchmarks
source scripts/_c19_gpu_gate.sh
export HF_HOME=/data/prusek/SUJBOT_benchmarks/data/hf_cache
export BENCH_DATA_ROOT=/data/prusek/SUJBOT_benchmarks/data
export PYTHONPATH=src:scripts
export TOKENIZERS_PARALLELISM=false
PY=/data/prusek/venvs/colnomic/bin/python
M=nemotron-colembed-v2-4b
VC=data/index/vidore_v3/$M/image/mv_pooled_all
VF=data/index/vidore_v3/$M-fp16/image/mv_pooled_all
MC=data/index/mmdocir/$M/image/mv_pooled_all
VQ=data/index/vidore_v3/$M/_queries_english.npz
MQ=data/index/mmdocir/$M/_queries_english.npz
# PCA-320 is this checkpoint's byte-matched partner for 8x binarization (2560/8 = 320), the
# same trick PCA-384 plays on NemoRet at 3,072: the two operators meet at an identical budget
# inside one encoder.
ONLY=full,bin,bin-pca256,pca320,pcapq256m64,stack-pool50-pca256-m64,pool50
PREREG=runs/r1_cert/PREREGISTRATION_colembed4b.md
log () { echo "$(date '+%m-%d %H:%M:%S') [A-run] $*"; }
echo $$ > data/logs/c19a_campaign.pid

if [ ! -f "$PREREG" ]; then
  log "REFUSING TO RUN: $PREREG does not exist. File the prediction before scoring."
  exit 2
fi
log "pre-registration present ($(wc -l < "$PREREG") lines, modified $(date -r "$PREREG" '+%F %T'))"

need () {
  local d=$1 n=$2 have tmp
  while :; do
    have=$(ls "$d"/mv_*.npz 2>/dev/null | grep -cv '\.tmp\.npz$')
    tmp=$(ls "$d"/*.tmp.npz 2>/dev/null | wc -l)
    [ "$have" -ge "$n" ] && [ "$tmp" -eq 0 ] && { log "$d complete ($have/$n)"; return 0; }
    log "waiting for $d ($have/$n chunks, $tmp mid-write)"; sleep 120
  done
}

GATE_GPU=0
wait_for_gpus
export CUDA_VISIBLE_DEVICES=0
need "$VC" 151

log "=== DECISIVE: ViDoRe high-power, all 2,419 EN queries at 19,252 pages"
log "    this is the stage the pre-registered prediction is about"
$PY -u scripts/r1_grid.py --transform-workers 12 --model $M --dataset vidore_v3 \
  --point all --seed s0 --fit-tag vidore19000s0-colembed4b --device cuda \
  --only $ONLY --queries-npz "$VQ" --cache-dir "$VC" || exit 1

log "=== DECISIVE: ViDoRe EigQ family at high power (tests the ordering prediction)"
$PY -u scripts/r1_spectral.py --model $M --dataset vidore_v3 --point all --seed s0 \
  --eq 3,2,1 --with-baselines --device cuda --transform-workers 12 \
  --queries-npz "$VQ" || exit 1

log "=== DECISIVE: MMDocIR high-power (tests the corpus prediction)"
need "$MC" 160
$PY -u scripts/r1_grid.py --transform-workers 12 --model $M --dataset mmdocir \
  --point all --seed s0 --fit-tag mmdocir-colembed4b --device cuda \
  --only $ONLY --queries-npz "$MQ" --cache-dir "$MC" || exit 1
$PY -u scripts/r1_spectral.py --model $M --dataset mmdocir --point all --seed s0 \
  --eq 3,2,1 --with-baselines --device cuda --transform-workers 12 \
  --queries-npz "$MQ" || exit 1

log "=== substrate: full and binarization on the fp16 twin, same queries, one forward pass"
$PY -u scripts/r1_grid.py --transform-workers 12 --model $M-fp16 --dataset vidore_v3 \
  --point all --seed s0 --fit-tag vidore19000s0-colembed4b --device cuda \
  --only full,bin --queries-npz "$VQ" --cache-dir "$VF" || exit 1

log "=== substrate: pre-registered int8-vs-fp32 Spearman gate (same script and bar as the rest)"
$PY -u scripts/r1_int8_check.py --model $M --dataset vidore_v3 --languages english \
  --n-pages 120 --out-json runs/r1_int8_check_colembed4b.json || exit 1

log "=== extended point wide40k (19,252 ViDoRe + 20,395 MMDocIR distractors)"
$PY -u scripts/r1_ext_point.py --transform-workers 12 --model $M \
  --fit-tag vidore19000s0-colembed4b --dist-dataset mmdocir --ladder-point all \
  --point-label wide40k --device cuda --only $ONLY \
  --cache-dir "$VC" --cache-dir "$MC" || exit 1

log "=== DESCRIPTIVE (last, by design): the 92-query ViDoRe size sweep"
for pt in 500 2000 8000 19000; do
  for sd in s0 s1 s2; do
    $PY -u scripts/r1_grid.py --transform-workers 12 --model $M --dataset vidore_v3 \
      --point "$pt" --seed "$sd" --fit-tag "vidore${pt}${sd}-colembed4b" --device cuda \
      --queries-npz "$VQ" --cache-dir "$VC" || exit 1
  done
done

log "=== C19A_CAMPAIGN_DONE"
