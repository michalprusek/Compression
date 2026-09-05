#!/bin/bash
# C28: query-time latency for NemoRet 3B and 4b-v2 at the 500-page ViDoRe point, GPU and CPU, the
# recipes Sec. 7 speaks about (full, 8x binarization, pool50), so the CPU claim no longer rests
# on ColEmbed alone.   GPU=1 bash scripts/_c28_latency.sh
set -u -o pipefail
cd /data/prusek/SUJBOT_benchmarks
export HF_HOME=/data/prusek/SUJBOT_benchmarks/data/hf_cache BENCH_DATA_ROOT=/data/prusek/SUJBOT_benchmarks/data PYTHONPATH=src:scripts
export CUDA_VISIBLE_DEVICES=${GPU:-1}
PY=/data/prusek/SUJBOT_benchmarks/.venv/bin/python
log () { echo "$(date '+%m-%d %H:%M:%S') [C28] $*"; }
for pair in nemoret-colembed-3b-v1:nemoret nemotron-colembed-v2-4b:colembed4b; do
  M=${pair%%:*}; S=${pair##*:}
  for dev in cuda cpu; do
    log "=== $M point 500 $dev"
    $PY -u scripts/r1_latency.py --model $M --dataset vidore_v3 --point 500 --seed s0 \
      --fit-tag vidore500s0-$S --only full,bin,pool50 --device $dev \
      --queries-npz data/index/vidore_v3/$M/_queries_english.npz \
      --cache-dir data/index/vidore_v3/$M/image/mv_pooled_all 2>&1 | tail -4 || log "!! failed $M $dev"
  done
done
log "C28_DONE"
