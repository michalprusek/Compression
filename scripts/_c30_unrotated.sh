#!/bin/bash
# C30: the unrotated scalar-quantization control uq-b (PREREGISTRATION_unrotated_control.md):
# ColNomic on ViDoRe 19k (wide19k label, as its EigQ cells) and MMDocIR, then the other narrow
# encoders on ViDoRe 19k descriptively.   GPU=1 bash scripts/_c30_unrotated.sh
set -u -o pipefail
cd /data/prusek/SUJBOT_benchmarks
export HF_HOME=/data/prusek/SUJBOT_benchmarks/data/hf_cache BENCH_DATA_ROOT=/data/prusek/SUJBOT_benchmarks/data PYTHONPATH=src:scripts
export CUDA_VISIBLE_DEVICES=${GPU:-1}
PY=/data/prusek/SUJBOT_benchmarks/.venv/bin/python
log () { echo "$(date '+%m-%d %H:%M:%S') [C30] $*"; }
[ -f runs/r1_cert/PREREGISTRATION_unrotated_control.md ] || { log "REFUSING: no pre-registration"; exit 2; }
CN=colnomic-multimodal-7b
log "=== ColNomic ViDoRe 19k (point all, label wide19k)"
$PY -u scripts/r1_spectral.py --model $CN --dataset vidore_v3 --point all --point-label wide19k --seed s0 \
  --basis diagonal --eq 3,2,1 --device cuda --transform-workers 12 \
  --queries-npz data/index/vidore_v3/$CN/_queries_english.npz || { log "FAILED cn vidore"; exit 1; }
log "=== ColNomic MMDocIR"
$PY -u scripts/r1_spectral.py --model $CN --dataset mmdocir --point all --seed s0 \
  --basis diagonal --eq 3,2,1 --device cuda --transform-workers 12 \
  --queries-npz data/index/mmdocir/$CN/_queries_english.npz || { log "FAILED cn mmdocir"; exit 1; }
for M in colqwen25-3b colpali-v1.3 colmodernvbert colsmol-500m; do
  log "=== $M ViDoRe 19k (descriptive)"
  Q=data/index/vidore_v3/$M/_queries_english.npz
  PL=""; [ "$M" = colqwen25-3b ] && PL="--point-label wide19k"
  $PY -u scripts/r1_spectral.py --model $M --dataset vidore_v3 --point all $PL --seed s0 \
    --basis diagonal --eq 3,2,1 --device cuda --transform-workers 12 --queries-npz "$Q" || log "!! failed $M"
done
log "C30_DONE"
