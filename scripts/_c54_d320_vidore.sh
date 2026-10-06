#!/bin/bash
# C54: ColEmbed truncated to its first 320 coordinates on ViDoRe v3 (the d = 320 cell of the
# fixed-width table's "First d coordinates" row). Same stages as the d128 control (C53 on slides,
# _c4_strengthen_chain.sh on ViDoRe): the adapter truncates the encoder's fp32 output, so the
# stored index never passes through the full-width int8 grid. Three embedding shards.
#
#   ROOT=/disk2/prusek/SUJBOT_benchmarks HF=/disk2/prusek/hf_cache PY=/scratch/prusek/envs/colnomic/bin/python \
#     TMP=/disk2/prusek/tmp bash scripts/_c54_d320_vidore.sh   # tulen, 2026-10-06
set -u -o pipefail
ROOT=${ROOT:-/data/prusek/SUJBOT_benchmarks}
cd $ROOT
export HF_HOME=${HF:-$ROOT/data/hf_cache}
export BENCH_DATA_ROOT=$ROOT/data
export PYTHONPATH=src:scripts
export TOKENIZERS_PARALLELISM=false
export TMPDIR=${TMP:-/data2/prusek/tmp}
export BENCH_STORE_FP16=1
PY=${PY:-/data/prusek/venvs/colnomic/bin/python}
M=nemotron-colembed-v2-8b-d320-sdpa; DS=vidore_v3; TAG=vidore19000s0-d320
MC=data/index/$DS/$M/image/mv_pooled_all; MQ=data/index/$DS/$M/_queries_english.npz
GPUS=(${GPUS:-0 0 1}); N=${#GPUS[@]}
log () { echo "$(date '+%m-%d %H:%M:%S') [C54] $*"; }
log "=== 1/2 embed, $N shards on GPUs ${GPUS[*]}"
pids=()
for i in $(seq 0 $((N-1))); do
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} $PY -u scripts/r1_embed_corpus.py --model $M --dataset $DS \
    --shard $i --n-shards $N > logs/c54_embed_$i.log 2>&1 &
  pids+=($!)
done
fail=0; for p in "${pids[@]}"; do wait $p || fail=1; done
[ $fail = 0 ] || log "!! a shard failed; rerunning unsharded to fill the gaps"
CUDA_VISIBLE_DEVICES=${GPUS[0]} $PY -u scripts/r1_embed_corpus.py --model $M --dataset $DS || { log "!! FAILED embed"; exit 1; }
export CUDA_VISIBLE_DEVICES=${GPUS[0]}
[ -f "$MQ" ] || $PY -u scripts/r1_dump_queries.py --model $M --dataset $DS --languages english || { log "!! FAILED queries"; exit 1; }
log "=== 2/2 cells: full, bin"
$PY -u scripts/r1_grid.py --model $M --dataset $DS --point all --seed s0 --fit-tag "$TAG" --device cuda \
  --only "full,bin" --queries-npz "$MQ" --cache-dir "$MC" || { log "!! FAILED grid"; exit 1; }
log "C54_DONE"
