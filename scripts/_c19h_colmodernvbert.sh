#!/bin/bash
# C19h: ColModernVBERT (250M, 128-d, MIT) -- widening the narrow bin off the LLM family.
#
# Every 128-dimensional checkpoint in the study is a LoRA fine-tune of a multi-billion-parameter
# decoder LLM (Qwen2.5-VL for ColNomic and ColQwen, PaliGemma for ColPali), so "narrow encoders
# behave alike" could be a fact about that family rather than about width. This one is a 250M
# bidirectional encoder with no LLM decoder, which is the cheapest available way to find out.
#
#   _c19h_colmodernvbert.sh prep   # embed both corpora, read the width, dump queries, fit
#   _c19h_colmodernvbert.sh run    # score -- REFUSES until the prediction is filed
#
# The same discipline as the wide checkpoint: the rule is already fixed
# (PREREGISTRATION_colembed4b_RULE.md is written in terms of any checkpoint's usable width),
# the reading comes from prep, and the prediction goes on disk before anything is scored. The
# rule's narrow branch predicts this one does NOT certify 8x binarization; that prediction is
# cheap to make and would be worth something if it failed.
#
# Measured by scripts/_c19_smoke.py before this ran: 885 tokens/page x 128 d = 0.11 MB/page
# int8, so both indexes together are ~4.5 GB -- the cheapest encoder in the study by 20x.
set -u
cd /data/prusek/SUJBOT_benchmarks
source scripts/_c19_gpu_gate.sh
export HF_HOME=/data/prusek/SUJBOT_benchmarks/data/hf_cache
export BENCH_DATA_ROOT=/data/prusek/SUJBOT_benchmarks/data
export PYTHONPATH=src:scripts
export TOKENIZERS_PARALLELISM=false
PY=/data/prusek/venvs/colnomic/bin/python
CPU=/data/prusek/SUJBOT_benchmarks/.venv/bin/python
M=colmodernvbert
VC=data/index/vidore_v3/$M/image/mv_pooled_all
MC=data/index/mmdocir/$M/image/mv_pooled_all
VQ=data/index/vidore_v3/$M/_queries_english.npz
MQ=data/index/mmdocir/$M/_queries_english.npz
# The 128-d family's frontier specs, matching what the three native narrow encoders carry.
ONLY=full,bin,pca64,pcapq64m16,pool50,pool25
PREREG=runs/r1_cert/PREREGISTRATION_colmodernvbert.md
STAGE=${1:?usage: _c19h_colmodernvbert.sh <prep|run>}
log () { echo "$(date '+%m-%d %H:%M:%S') [H-$STAGE] $*"; }
echo $$ > "data/logs/c19h_$STAGE.pid"

# 19252 / 256 -> 76 chunks; 20395 / 256 -> 80.
VN=76
MN=80

need () {
  local d=$1 n=$2 have tmp
  while :; do
    have=$(ls "$d"/mv_*.npz 2>/dev/null | grep -cv '\.tmp\.npz$')
    tmp=$(ls "$d"/*.tmp.npz 2>/dev/null | wc -l)
    [ "$have" -ge "$n" ] && [ "$tmp" -eq 0 ] && { log "$d complete ($have/$n)"; return 0; }
    log "waiting for $d ($have/$n chunks, $tmp mid-write)"; sleep 60
  done
}

GATE_GPU=${GPU:-1}
wait_for_gpus
export CUDA_VISIBLE_DEVICES=${GPU:-1}

if [ "$STAGE" = "prep" ]; then
  log "=== ViDoRe: embed to int8"
  $PY -u scripts/r1_embed_corpus.py --model $M --dataset vidore_v3 || exit 1
  need "$VC" $VN

  log "=== usable width on 200 int8 pages, seed 0 -- THE READING THE RULE CONSUMES"
  $CPU -u scripts/r1_usable_width.py --cache-dir "$VC" --label "$M" \
    --out runs/r1_cert/usable_width.json || exit 1

  log "=== MMDocIR: embed to int8"
  $PY -u scripts/r1_embed_corpus.py --model $M --dataset mmdocir || exit 1
  need "$MC" $MN

  log "=== query dumps"
  $PY -u scripts/r1_dump_queries.py --model $M --dataset vidore_v3 --languages english || exit 1
  $PY -u scripts/r1_dump_queries.py --model $M --dataset mmdocir --languages english || exit 1

  log "=== fits: 19k first, then the sweep rungs"
  for pt in 19000 500 2000 8000; do
    for sd in s0 s1 s2; do
      tag="vidore${pt}${sd}-cmvb"
      [ -f "data/index/_r1_fits/$tag/pqpca64_m16.npz" ] && { log "  skip $tag"; continue; }
      $CPU -u scripts/r1_fit.py --cache-dir "$VC" --dataset vidore_v3 \
        --pages-json data/index/vidore_v3/_r1_ladder.json --point "$pt" --seed "$sd" \
        --fit-tag "$tag" --pca-dims 64 32 16 --pq "64:32,16" "32:8" || exit 1
    done
  done
  if [ ! -f data/index/_r1_fits/mmdocir-cmvb/pqpca64_m16.npz ]; then
    $CPU -u scripts/r1_fit.py --cache-dir "$MC" --fit-tag mmdocir-cmvb \
      --pca-dims 64 32 16 --pq "64:32,16" "32:8" || exit 1
  fi
  log "=== C19H_PREP_DONE -- read the width, then FILE THE PREDICTION"
  exit 0
fi

if [ ! -f "$PREREG" ]; then
  log "REFUSING TO RUN: $PREREG does not exist. File the prediction before scoring."
  exit 2
fi
log "pre-registration present ($(wc -l < "$PREREG") lines, modified $(date -r "$PREREG" '+%F %T'))"

log "=== DECISIVE: ViDoRe high-power, all 2,419 EN queries at 19,252 pages"
$PY -u scripts/r1_grid.py --transform-workers 12 --model $M --dataset vidore_v3 \
  --point all --seed s0 --fit-tag vidore19000s0-cmvb --device cuda \
  --only $ONLY --queries-npz "$VQ" --cache-dir "$VC" || exit 1

log "=== DECISIVE: ViDoRe EigQ family (the operator that rescues the narrow encoders)"
$PY -u scripts/r1_spectral.py --model $M --dataset vidore_v3 --point all --seed s0 \
  --eq 3,2,1 --with-baselines --device cuda --transform-workers 12 \
  --queries-npz "$VQ" || exit 1

log "=== DECISIVE: MMDocIR high-power"
$PY -u scripts/r1_grid.py --transform-workers 12 --model $M --dataset mmdocir \
  --point all --seed s0 --fit-tag mmdocir-cmvb --device cuda \
  --only $ONLY --queries-npz "$MQ" --cache-dir "$MC" || exit 1
$PY -u scripts/r1_spectral.py --model $M --dataset mmdocir --point all --seed s0 \
  --eq 3,2,1 --with-baselines --device cuda --transform-workers 12 \
  --queries-npz "$MQ" || exit 1

log "=== DESCRIPTIVE (last, by design): the 92-query ViDoRe size sweep"
for pt in 500 2000 8000 19000; do
  for sd in s0 s1 s2; do
    $PY -u scripts/r1_grid.py --transform-workers 12 --model $M --dataset vidore_v3 \
      --point "$pt" --seed "$sd" --fit-tag "vidore${pt}${sd}-cmvb" --device cuda \
      --queries-npz "$VQ" --cache-dir "$VC" || exit 1
  done
done

log "=== C19H_RUN_DONE"
