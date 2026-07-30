#!/bin/bash
# C8: make the high-power ladder a NESTED, SINGLE-POOL ladder so the drift slope measures
# scale and nothing else.
#
# The problem. The wide tier reads 19,252 -> 39,647 -> 150,253 pages, but its two extended
# points draw distractors from DIFFERENT pools: wide40k adds the whole of MMDocIR, wide150k
# adds the whole 131,001-page r1_distractors pool. A slope fit across those three points
# therefore mixes "more pages" with "different distractor source", and a reviewer is entitled
# to ask which one moved the deficit. (The measured slopes are ~0 either way, so this is about
# what the number is ALLOWED to claim, not about rescuing a result.)
#
# The fix. Add two intermediate points drawn from r1_distractors alone, at --dist-count 20000
# and 56000. Because build_ext_indices takes a prefix at dist_seed 0, every point is a strict
# subset of the next: 19,252 c 39,252 c 75,252 c 150,253, one pool, 7.8x span, 2,419 queries
# throughout. That is a ladder where the only thing changing is how many pages there are.
#
# Why not "more seeds", which is what the paper's limitation currently asks for. For the tier's
# two EXISTING extended points there is no seed to vary: each is a census of its pool, not a
# draw from it, so a different draw returns the same page set in a different order and nDCG@10
# does not depend on page order. The rungs added HERE are prefixes of a larger pool and could be
# resampled (--dist-seed); their single seed rests on nesting instead, which is what makes the
# page count the only thing varying across the ladder. The ceiling is a Student-t bound over per-query slopes, so it
# tightens with QUERIES (92 on the deep ladder, 2,419 here), not with seeds. That is what
# r1_cert_tests.wide_slopes measures and this chain de-confounds.
#
# Operational rules this chain follows, each learned the hard way in this study:
#   * never pkill -f  -- it matches the script itself and has killed an ssh session mid-chain
#   * assign env INLINE -- a plain ssh inherits HF_HOME=/data2/... which holds none of these
#     models; and never set HF_HUB_OFFLINE, which breaks the ColQwen processor load
#   * require real free MEMORY, not merely "no compute process": a sibling chain grabbed a GPU
#     in the gap between two jobs and the next model OOMed with 4.3 of 7.9 GiB available
#   * ColEmbed's ViDoRe cache is per-subset and CorpusCache indexes POSITIONALLY with no doc
#     ids, so the eight dirs must be passed in corpus block order, never a glob's alphabetical
#     order -- that mistake once reported pool33 as nDCG 0.2355 against its true 0.6354 without
#     erroring; the neighbouring pool50 at 0.6375 is what made it obvious
set -u
# pipefail is load-bearing here: every stage is written `cmd ... | grep ... || log FAILED`,
# and without it the guard reads grep's or tail's exit status, not python's. tail always
# exits 0, so those guards could never fire at all -- including the ones around the
# battery and ledger rebuilds, which produce every certificate the paper cites.
set -o pipefail
cd /data/prusek/compression-bench
LANE="$1"          # N = ColNomic, A = ColQwen, B (or any other value) = ColEmbed
case "$LANE" in N|A|B) ;; *) echo "unknown lane $LANE (want N, A or B)"; exit 1 ;; esac
E="HF_HOME=/data/prusek/compression-bench/data/hf_cache PYTHONPATH=src:scripts"
VENV=.venv/bin/python
CQVENV=/data/prusek/venvs/colnomic/bin/python
CE=nemotron-colembed-v2-8b
CN=colnomic-multimodal-7b
CQ=colqwen25-3b
MIN_FREE_MIB=34000

log() { echo "$(date '+%m-%d %H:%M:%S') [lane$LANE] $*"; }

pick_gpu() {
  local busy
  busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | tr -d ' ')
  nvidia-smi --query-gpu=index,uuid,memory.total,memory.used --format=csv,noheader,nounits 2>/dev/null |
  while IFS=, read -r idx uuid total used; do
    idx=$(echo "$idx"|tr -d ' '); uuid=$(echo "$uuid"|tr -d ' ')
    total=$(echo "$total"|tr -d ' '); used=$(echo "$used"|tr -d ' ')
    [ -z "${total:-}" ] && continue
    echo "$busy" | grep -qF "$uuid" && continue
    [ $((total-used)) -ge "$MIN_FREE_MIB" ] && { echo "$idx"; return 0; }
  done
}
acquire() { local c; while :; do c=$(pick_gpu|head -1); [ -n "${c:-}" ] && { GPU="$c"; log "acquired GPU $GPU"; return 0; }; log "waiting for a GPU with >=${MIN_FREE_MIB} MiB free"; sleep 180; done; }

acquire

# ColEmbed's eight ViDoRe subset dirs, in CORPUS BLOCK ORDER (load-bearing, see header).
ORDER=(finance_fr finance_en computer_science hr energy industrial pharmaceuticals physics)
CE_CACHE=()
for s in "${ORDER[@]}"; do CE_CACHE+=(--cache-dir "data/index/vidore_v3/$CE/image/mv_subset_$s"); done

# (dist_count, label). 20000 -> 39,252 pages; 56000 -> 75,252. Both prefixes of the 131,001
# used by wide150k, so the four points nest.
POINTS=("20000 wideR39k" "56000 wideR75k")

# fde is deliberately absent from every method list: it was cut from the study.
CN_ONLY=full,bin,pool50,pcapq64m32,stack-pool50-pca64-m16,eq1,eq2,eq3
CE_ONLY=full,bin,pcapq256m64,stack-pool50-pca256-m64
CQ_ONLY=full,bin,pool50,pcapq64m16

run_point() {  # run_point <python> <model> <fit-tag> <only> <dist_count> <label> [extra cache args...]
  local py="$1" model="$2" fit="$3" only="$4" dc="$5" lbl="$6"; shift 6
  log "=== $model $lbl (19252 + $dc r1_distractors)"
  # --queries-npz is ALWAYS passed, never auto-derived: ColNomic has six language dumps
  # (_queries_{english,french,german,italian,portuguese,spanish}.npz) so auto-derivation
  # refuses to guess and exits with "--queries-npz required: found 6". ColEmbed and ColQwen
  # happen to have one dump each and would auto-resolve, which is exactly why this is easy
  # to miss for one model out of three. English is the tier every reported number uses.
  env CUDA_VISIBLE_DEVICES=$GPU $E $py -u scripts/r1_ext_point.py --transform-workers 12 \
    --model "$model" --fit-tag "$fit" --dist-dataset r1_distractors \
    --ladder-point all --seed s0 --dist-count "$dc" --point-label "$lbl" \
    --queries-npz "data/index/vidore_v3/$model/_queries_english.npz" \
    --device cuda --only "$only" "$@" \
    || log "!! FAILED $model $lbl"
}

if [ "$LANE" = "N" ]; then
  for P in "${POINTS[@]}"; do
    set -- $P
    run_point $VENV $CN vidore19000s0-colnomic $CN_ONLY "$1" "$2" \
      --cache-dir data/index/vidore_v3/$CN/image/mv_pooled_all \
      --cache-dir data/index/r1_distractors/$CN/image/mv_pooled_all
  done
elif [ "$LANE" = "A" ]; then
  for P in "${POINTS[@]}"; do
    set -- $P
    run_point $CQVENV $CQ vidore19000s0-colqwen $CQ_ONLY "$1" "$2" \
      --cache-dir data/index/vidore_v3/$CQ/image/mv_pooled_all \
      --cache-dir data/index/r1_distractors/$CQ/image/mv_pooled_all
  done
else
  for P in "${POINTS[@]}"; do
    set -- $P
    run_point $VENV $CE vidore19000s0-colembed $CE_ONLY "$1" "$2" \
      "${CE_CACHE[@]}" \
      --cache-dir data/index/r1_distractors/$CE/image/mv_pooled_all
  done
fi

log "=== C8_LANE_${LANE}_DONE"
