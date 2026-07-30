#!/bin/bash
# C14: three loose ends, after C13 frees the GPU.
#
# (1) THE LAST PROPRIETARY NUMBER IN THE PROSE. Section 6 says swapping ColNomic's and ColQwen's
#     PCA bases costs "at most 1.1 points", but all four rows behind that were measured on the
#     removed in-domain corpus, contradicting the paper's own "every reported score is measured
#     on public data". Both encoders have ViDoRe caches and fitted bases, so the swap re-runs
#     publicly: score each encoder with the OTHER's fit tag and compare against its own.
#
# (2) The width-2048 retrieval C13 skipped, because the sliced-cache model configs did not exist
#     yet when it reached that width.
#
# (3) PERMUTATION RESOLUTION. With 1e4 sign flips a floored p is bounded above by about 3e-4,
#     which is uncomfortably close to the Bonferroni threshold 0.05/107 = 4.7e-4 -- it clears,
#     but only just, and it costs a paragraph of defence. Re-running the battery at 1e5 flips
#     moves the floor to 1e-5 and the bound to 3e-5, an order of magnitude clear, so the
#     defence becomes one clause.
set -u
# pipefail is load-bearing here: every stage is written `cmd ... | grep ... || log FAILED`,
# and without it the guard reads grep's or tail's exit status, not python's. tail always
# exits 0, so those guards could never fire at all -- including the ones around the
# battery and ledger rebuilds, which produce every certificate the paper cites.
set -o pipefail
cd /data/prusek/compression-bench
E="HF_HOME=/data/prusek/compression-bench/data/hf_cache PYTHONPATH=src:scripts"
VENV=.venv/bin/python
CN=colnomic-multimodal-7b
CQ=colqwen25-3b
CE=nemotron-colembed-v2-8b
log() { echo "$(date '+%m-%d %H:%M:%S') $*"; }

log "waiting for C13"
for i in $(seq 1 480); do
  grep -q "C13_DONE" data/logs/c13_width.log 2>/dev/null && { log "C13 done"; break; }
  sleep 60
done

# ---------------------------------------------------------------- (2) the missing 2048 point
ORDER=(finance_fr finance_en computer_science hr energy industrial pharmaceuticals physics)
CACHE=()
for s in "${ORDER[@]}"; do CACHE+=(--cache-dir "data/index/vidore_v3/$CE-t2048/image/mv_subset_$s"); done
if [ -d "data/index/vidore_v3/$CE-t2048/image" ]; then
  log "=== retrieval at width 2048"
  env $E $VENV -u scripts/r1_grid.py --transform-workers 12 \
    --model "$CE-t2048" --dataset vidore_v3 --point all --seed s0 \
    --fit-tag vidore19000s0-colembed --device cuda --only full,bin \
    --queries-npz "data/index/vidore_v3/$CE-t2048/_queries_english.npz" \
    "${CACHE[@]}" 2>&1 | grep -E "^\[ok\]|Error" || log "!! FAILED 2048 grid"
fi

# ------------------------------------------------------ (1) the basis swap, on public data
# --tag-suffix keeps the foreign-fit rows in their own frontier facet, so they never overwrite
# or get averaged with the in-domain ones.
log "=== basis swap on ViDoRe: each encoder scored with the other's PCA basis"
env $E $VENV -u scripts/r1_grid.py --transform-workers 12 \
  --model $CQ --dataset vidore_v3 --point all --seed s0 \
  --fit-tag vidore19000s0-colnomic --tag-suffix xfit-cn --device cuda \
  --only pca64,pcapq64m32,pcapq64m16 \
  --queries-npz "data/index/vidore_v3/$CQ/_queries_english.npz" \
  --cache-dir "data/index/vidore_v3/$CQ/image/mv_pooled_all" 2>&1 | grep -E "^\[ok\]|Error" \
  || log "!! FAILED swap cq<-cn"
env $E $VENV -u scripts/r1_grid.py --transform-workers 12 \
  --model $CN --dataset vidore_v3 --point all --seed s0 \
  --fit-tag vidore19000s0-colqwen --tag-suffix xfit-cq --device cuda \
  --only pca64,pcapq64m32,pcapq64m16 \
  --queries-npz "data/index/vidore_v3/$CN/_queries_english.npz" \
  --cache-dir "data/index/vidore_v3/$CN/image/mv_pooled_all" 2>&1 | grep -E "^\[ok\]|Error" \
  || log "!! FAILED swap cn<-cq"

# and the in-domain baselines those must be compared against, if not already present
for M in $CQ $CN; do
  env $E $VENV -u scripts/r1_grid.py --transform-workers 12 \
    --model $M --dataset vidore_v3 --point all --seed s0 \
    --fit-tag "vidore19000s0-$( [ "$M" = "$CQ" ] && echo colqwen || echo colnomic )" \
    --device cuda --only pca64,pcapq64m32,pcapq64m16 \
    --queries-npz "data/index/vidore_v3/$M/_queries_english.npz" \
    --cache-dir "data/index/vidore_v3/$M/image/mv_pooled_all" 2>&1 | grep -E "^\[ok\]|Error" \
    || log "!! FAILED in-domain $M"
done

# --------------------------------------------------------- (3) battery at higher resolution
log "=== rebuilding the battery at 1e5 permutations"
env $E BENCH_CERT_NPERM=100000 $VENV -u scripts/r1_cert_tests.py 2>&1 | tail -20 \
  || log "!! FAILED battery"

log "=== rebuilding the ledger"
env $E $VENV -u scripts/r1_frontier.py 2>&1 | tail -3 || log "!! FAILED frontier"

log "=== C14_DONE"
