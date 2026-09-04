#!/bin/bash
# C21: the int8-vs-fp32 parity gate for the three narrow encoders it was never run on.
# Same script, same bar (0.999), same 120 pages and 2,419 English queries as NemoRet and 4b-v2
# (_c18c, _c19a). Sec. 3 of the paper claims every encoder but ColEmbed clears the bar; until
# this ran, that sentence rested on ColNomic and NemoRet alone.
set -u
cd /data/prusek/SUJBOT_benchmarks
export HF_HOME=/data/prusek/SUJBOT_benchmarks/data/hf_cache
export BENCH_DATA_ROOT=/data/prusek/SUJBOT_benchmarks/data
export PYTHONPATH=src:scripts
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=${GPU:-0}
PY=/data/prusek/venvs/colnomic/bin/python
log () { echo "$(date "+%m-%d %H:%M:%S") [C21] $*"; }
for pair in colqwen25-3b:colqwen colpali-v1.3:colpali colmodernvbert:cmvb; do
  M=${pair%%:*}; S=${pair##*:}
  log "=== $M -> runs/r1_int8_check_$S.json"
  $PY -u scripts/r1_int8_check.py --model $M --dataset vidore_v3 --languages english \
    --n-pages 120 --out-json runs/r1_int8_check_$S.json || { log "FAILED $M"; exit 1; }
done
log "DONE"
