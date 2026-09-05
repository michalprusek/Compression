#!/bin/bash
# C31: the GPU-1 queue of the 2026-09-05 round, in dependency order: NemoRet 1B index (nemoret
# venv) -> its truncation ladder (C23) -> ColEmbed under SDPA (C29) -> the unrotated control
# (C30) -> latency for NemoRet 3B and 4b-v2 (C28). Each stage is its own script; this only orders
# them and stops at the first failure.
set -u
cd /data/prusek/SUJBOT_benchmarks
export HF_HOME=/data/prusek/SUJBOT_benchmarks/data/hf_cache BENCH_DATA_ROOT=/data/prusek/SUJBOT_benchmarks/data PYTHONPATH=src:scripts TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=1
NR=/data/prusek/venvs/nemoret/bin/python
M=nemoret-colembed-1b-v1
log () { echo "$(date '+%m-%d %H:%M:%S') [C31] $*"; }
echo $$ > data/logs/c31.pid
log "=== 1/5 NemoRet 1B: embed ViDoRe (int8) + query dump"
if [ -z "$(ls data/index/vidore_v3/$M/image/mv_pooled_all/mv_*.npz 2>/dev/null)" ]; then
  $NR -u scripts/r1_embed_corpus.py --model $M --dataset vidore_v3 || { log "FAILED embed"; exit 1; }
fi
[ -f data/index/vidore_v3/$M/_queries_english.npz ] || $NR -u scripts/r1_dump_queries.py --model $M --dataset vidore_v3 --languages english || { log "FAILED queries"; exit 1; }
log "=== 2/5 NemoRet 1B ladder"
GPU=1 bash scripts/_c23_trunc_ladders.sh run $M || { log "FAILED ladder"; exit 1; }
log "=== 3/5 ColEmbed under SDPA"
GPU=1 bash scripts/_c29_colembed_sdpa.sh || { log "FAILED sdpa"; exit 1; }
log "=== 4/5 unrotated control"
GPU=1 bash scripts/_c30_unrotated.sh || { log "FAILED uq"; exit 1; }
log "=== 5/5 latency"
GPU=1 bash scripts/_c28_latency.sh || { log "FAILED latency"; exit 1; }
log "C31_DONE"
