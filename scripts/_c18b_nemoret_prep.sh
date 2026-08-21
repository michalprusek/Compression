#!/bin/bash
# C18b PREP: everything the nemoret campaign needs that produces NO retrieval score --
# query dumps, PCA/PQ fits, and the usable-width reading.
#
# Kept separate from the scoring chain on purpose. The paper's descriptor claim is tested by a
# pre-registered prediction, and a prediction registered after seeing a retrieval number is not
# a prediction. So this chain may run freely, while _c18c (which scores) must not start until
# runs/r1_cert/PREREGISTRATION_nemoret.md exists.
set -u
cd /data/prusek/SUJBOT_benchmarks
export HF_HOME=/data/prusek/SUJBOT_benchmarks/data/hf_cache
export BENCH_DATA_ROOT=/data/prusek/SUJBOT_benchmarks/data
export PYTHONPATH=src:scripts
export TOKENIZERS_PARALLELISM=false
PY=/data/prusek/venvs/nemoret/bin/python
CPU=/data/prusek/SUJBOT_benchmarks/.venv/bin/python   # fits are numpy-only; keep the GPUs free
M=nemoret-colembed-3b-v1
VC=data/index/vidore_v3/$M/image/mv_pooled_all
FC=data/index/vidore_v3/$M-fp16/image/mv_pooled_all
MC=data/index/mmdocir/$M/image/mv_pooled_all
log () { echo "$(date '+%m-%d %H:%M:%S') $*"; }
echo $$ > data/logs/c18b.pid

# Gate on the artifacts themselves, never on another chain's "done" marker: a marker fires when
# one child exits, which is not the same as the cache being complete. 19252/64 -> 301 chunks,
# 20395/64 -> 319.
need () {  # <dir> <expected chunks>
  local d=$1 n=$2 have tmp
  while :; do
    # Count only FINISHED chunks. _save_chunk (and r1_derive_int8_cache) write
    # <name>.tmp.npz and rename, and that temporary name matches mv_*.npz -- so a naive count
    # can reach the target while two chunks are still mid-write, and the next stage then globs
    # a half-written cache. Require the target in real files AND no tmp left behind.
    have=$(ls "$d"/mv_*.npz 2>/dev/null | grep -cv '\.tmp\.npz$')
    tmp=$(ls "$d"/*.tmp.npz 2>/dev/null | wc -l)
    [ "$have" -ge "$n" ] && [ "$tmp" -eq 0 ] && { log "$d complete ($have/$n chunks)"; return 0; }
    log "waiting for $d ($have/$n chunks, $tmp still being written)"
    sleep 120
  done
}

# Wait for a specific artifact rather than for a chain to announce itself: the fits and query
# dumps a lane consumes are written by a different process, in an order that is not this one's.
awaitfile () {
  local f
  for f in "$@"; do
    while [ ! -f "$f" ]; do log "waiting for $f"; sleep 120; done
    log "have $f"
  done
}

need "$VC" 301
log "=== usable width on 200 pages, both substrates"
$CPU -u scripts/r1_usable_width.py --cache-dir "$VC" --label "$M" \
  --out runs/r1_cert/usable_width.json || exit 1
$CPU -u scripts/r1_usable_width.py --cache-dir "$FC" --label "$M-fp16" \
  --out runs/r1_cert/usable_width.json || exit 1

log "=== ViDoRe query dump"
CUDA_VISIBLE_DEVICES=0 $PY -u scripts/r1_dump_queries.py --model $M --dataset vidore_v3 \
  --languages english || exit 1

log "=== ViDoRe fits: 19k plus the ladder points, three seeds each"
# Fitted in the order the campaign CONSUMES them (the sweep starts at 500), so a
# lane waiting on the first fit waits minutes instead of the whole fitting pass.
for pt in 500 2000 8000 19000; do
  for sd in s0 s1 s2; do
    tag="vidore${pt}${sd}-nemoret"
    if [ -f "data/index/_r1_fits/$tag/pqpca128_m32.npz" ]; then log "  skip $tag"; continue; fi
    $CPU -u scripts/r1_fit.py --cache-dir "$VC" --dataset vidore_v3 \
      --pages-json data/index/vidore_v3/_r1_ladder.json --point "$pt" --seed "$sd" \
      --fit-tag "$tag" --pca-dims 512 384 256 128 --pq "256:128,64" "128:32" || exit 1
  done
done

need "$MC" 319
log "=== MMDocIR query dump and fit"
CUDA_VISIBLE_DEVICES=0 $PY -u scripts/r1_dump_queries.py --model $M --dataset mmdocir \
  --languages english || exit 1
if [ ! -f data/index/_r1_fits/mmdocir-nemoret/pqpca128_m32.npz ]; then
  $CPU -u scripts/r1_fit.py --cache-dir "$MC" --fit-tag mmdocir-nemoret \
    --pca-dims 512 384 256 128 --pq "256:128,64" "128:32" || exit 1
fi

log "=== C18B_PREP_DONE"
