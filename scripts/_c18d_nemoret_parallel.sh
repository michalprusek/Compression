#!/bin/bash
# C18d: what C18's remaining stages should have been -- concurrent instead of sequential.
#
# C18 ran the ViDoRe fp16 embed, then the int8 derive, then the MMDocIR embed, one after the
# other. The derive needs no GPU (it is numpy over a cache) and the MMDocIR embed needs no
# CPU to speak of, so running them in series left two L40S idle for the two and a half hours
# the derive takes single-threaded. Worse, the derive was single-threaded on a 96-core box
# while its chunks are completely independent.
#
# So: four derive shards and both MMDocIR embed shards, all at once. Everything here is
# resumable and skips finished chunks, so this is safe to relaunch and safe to overlap with
# whatever C18 has already produced.
set -u
cd /data/prusek/SUJBOT_benchmarks
export HF_HOME=/data/prusek/SUJBOT_benchmarks/data/hf_cache
export BENCH_DATA_ROOT=/data/prusek/SUJBOT_benchmarks/data
export PYTHONPATH=src:scripts
export TOKENIZERS_PARALLELISM=false
PY=/data/prusek/venvs/nemoret/bin/python
M=nemoret-colembed-3b-v1
N_DERIVE_SHARDS=${N_DERIVE_SHARDS:-4}
log () { echo "$(date '+%m-%d %H:%M:%S') $*"; }
echo $$ > data/logs/c18d.pid

pids=()

log "=== $N_DERIVE_SHARDS derive shards (CPU) + 2 MMDocIR embed shards (GPU), concurrently"
for s in $(seq 0 $((N_DERIVE_SHARDS - 1))); do
  nohup $PY -u scripts/r1_derive_int8_cache.py \
    --src data/index/vidore_v3/$M-fp16/image/mv_pooled_all \
    --dst data/index/vidore_v3/$M/image/mv_pooled_all \
    --shard "$s" --n-shards "$N_DERIVE_SHARDS" \
    >> "data/logs/c18d_derive_s${s}.log" 2>&1 &
  pids+=($!)
done

for g in 0 1; do
  CUDA_VISIBLE_DEVICES=$g nohup $PY -u scripts/r1_embed_corpus.py \
    --model $M --dataset mmdocir --shard "$g" --n-shards 2 \
    >> "data/logs/c18d_mmdocir_s${g}.log" 2>&1 &
  pids+=($!)
done

fail=0
for p in "${pids[@]}"; do
  wait "$p" || { log "!! pid $p FAILED"; fail=1; }
done
[ "$fail" = 0 ] || { log "=== C18D_FAILED"; exit 1; }

log "=== C18D_DONE (ViDoRe int8 derived, MMDocIR embedded)"
