#!/bin/bash
# C19a PREP for nemotron-colembed-vl-4b-v2: everything that produces NO retrieval score.
#
# Embeds, derives the int8 cache, reads the usable width the pre-registered rule turns into a
# prediction, dumps queries and fits the bases. It stops there, on purpose: the descriptor claim
# this checkpoint tests is only evidence if the prediction is written before a retrieval number
# exists, so _c19a_colembed4b_campaign.sh refuses to start until
# runs/r1_cert/PREREGISTRATION_colembed4b.md is on disk. The rule that turns the reading into
# the prediction was fixed earlier still, while this index was empty
# (PREREGISTRATION_colembed4b_RULE.md, committed 2026-09-01T15:45:33Z).
#
# Two lanes so both GPUs work. Lane V holds the critical path (ViDoRe is what the prediction is
# about); lane M gets MMDocIR out of the way early so the campaign never waits on it.
#
#   _c19a_colembed4b_prep.sh V    # GPU 0: ViDoRe fp16 -> int8 -> width -> queries -> fits
#   _c19a_colembed4b_prep.sh M    # GPU 1: MMDocIR int8 -> queries -> fit
#
# Substrate plan, and why it differs between the corpora:
#   ViDoRe  -- embed fp16, derive int8. Two caches from ONE forward pass, so the int8-vs-fp16
#              comparison isolates quantization instead of confounding it with bf16 run-to-run
#              noise, which is the flaw in ColEmbed-8B's version of the same check. 75 + 37 GB.
#   MMDocIR -- embed straight to int8. The substrate question is answered on ViDoRe; paying
#              50 GB to answer it twice is not worth it at 421 GB free. 25 GB.
#
# Measured on 8 real pages by scripts/_c19_smoke.py BEFORE any of this ran: 760 tokens/page at
# 2,560 dims = 1.94 MB/page int8. The chunk counts below follow from that and the corpus sizes.
set -u
cd /data/prusek/SUJBOT_benchmarks
source scripts/_c19_gpu_gate.sh
export HF_HOME=/data/prusek/SUJBOT_benchmarks/data/hf_cache
export BENCH_DATA_ROOT=/data/prusek/SUJBOT_benchmarks/data
export PYTHONPATH=src:scripts
export TOKENIZERS_PARALLELISM=false
# transformers>=5 for this checkpoint's remote code; see the config for why attention is sdpa.
PY=/data/prusek/venvs/colnomic/bin/python
CPU=/data/prusek/SUJBOT_benchmarks/.venv/bin/python   # fits are numpy-only; keep the GPUs free
M=nemotron-colembed-v2-4b
VF=data/index/vidore_v3/$M-fp16/image/mv_pooled_all
VC=data/index/vidore_v3/$M/image/mv_pooled_all
MC=data/index/mmdocir/$M/image/mv_pooled_all
VN=151   # 19252 pages / chunk 128
MN=160   # 20395 pages / chunk 128

LANE=${1:?usage: _c19a_colembed4b_prep.sh <V|M>}
log () { echo "$(date '+%m-%d %H:%M:%S') [A-prep-$LANE] $*"; }
echo $$ > "data/logs/c19a_prep_$LANE.pid"

need () {  # <dir> <expected chunks> -- count only FINISHED chunks (writers use *.tmp.npz)
  local d=$1 n=$2 have tmp
  while :; do
    have=$(ls "$d"/mv_*.npz 2>/dev/null | grep -cv '\.tmp\.npz$')
    tmp=$(ls "$d"/*.tmp.npz 2>/dev/null | wc -l)
    [ "$have" -ge "$n" ] && [ "$tmp" -eq 0 ] && { log "$d complete ($have/$n)"; return 0; }
    log "waiting for $d ($have/$n chunks, $tmp mid-write)"; sleep 120
  done
}

# Lane V holds GPU 0, lane M GPU 1. Named before the gate so it waits on the right device.
GATE_GPU=$([ "$LANE" = "V" ] && echo 0 || echo 1)
wait_for_gpus

if [ "$LANE" = "V" ]; then
  export CUDA_VISIBLE_DEVICES=0

  log "=== ViDoRe: embed at full precision (BENCH_STORE_FP16=1)"
  BENCH_STORE_FP16=1 $PY -u scripts/r1_embed_corpus.py \
    --model $M-fp16 --dataset vidore_v3 || exit 1
  need "$VF" $VN

  log "=== ViDoRe: derive the int8 cache from that same forward pass (CPU, no model)"
  $CPU -u scripts/r1_derive_int8_cache.py --src "$VF" --dst "$VC" || exit 1
  need "$VC" $VN

  log "=== usable width on 200 int8 pages, seed 0 -- THE READING THE RULE CONSUMES"
  $CPU -u scripts/r1_usable_width.py --cache-dir "$VC" --label "$M" \
    --out runs/r1_cert/usable_width.json || exit 1
  log "=== usable width on the fp16 twin, recorded for the substrate comparison only"
  $CPU -u scripts/r1_usable_width.py --cache-dir "$VF" --label "$M-fp16" \
    --out runs/r1_cert/usable_width.json || exit 1

  log "=== ViDoRe query dump"
  $PY -u scripts/r1_dump_queries.py --model $M --dataset vidore_v3 --languages english || exit 1

  log "=== ViDoRe fits: 19k FIRST (the high-power point is what the prediction is about),"
  log "    then the sweep rungs, so the decisive lane never waits on a descriptive one"
  for pt in 19000 500 2000 8000; do
    for sd in s0 s1 s2; do
      tag="vidore${pt}${sd}-colembed4b"
      [ -f "data/index/_r1_fits/$tag/pqpca128_m32.npz" ] && { log "  skip $tag"; continue; }
      $CPU -u scripts/r1_fit.py --cache-dir "$VC" --dataset vidore_v3 \
        --pages-json data/index/vidore_v3/_r1_ladder.json --point "$pt" --seed "$sd" \
        --fit-tag "$tag" --pca-dims 512 384 320 256 128 --pq "256:128,64" "128:32" || exit 1
    done
  done
  log "=== C19A_PREP_V_DONE -- read runs/r1_cert/usable_width.json, then FILE THE PREDICTION"
else
  export CUDA_VISIBLE_DEVICES=1

  log "=== MMDocIR: embed straight to int8"
  $PY -u scripts/r1_embed_corpus.py --model $M --dataset mmdocir || exit 1
  need "$MC" $MN

  log "=== MMDocIR query dump and fit"
  $PY -u scripts/r1_dump_queries.py --model $M --dataset mmdocir --languages english || exit 1
  if [ ! -f data/index/_r1_fits/mmdocir-colembed4b/pqpca128_m32.npz ]; then
    $CPU -u scripts/r1_fit.py --cache-dir "$MC" --fit-tag mmdocir-colembed4b \
      --pca-dims 512 384 320 256 128 --pq "256:128,64" "128:32" || exit 1
  fi
  log "=== C19A_PREP_M_DONE"
fi
