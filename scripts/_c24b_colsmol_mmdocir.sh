#!/bin/bash
# C24b: ColSmol on MMDocIR, OUTSIDE the pre-registered test family. The RULE file kept MMDocIR out
# of the battery because its nine cells would push the family past 277 and demote slides-4b/bin by
# family growth alone; it is scored here as a CHECK (aggregate deficits and the ledger's nominal
# verdict), never added to noninferiority.json. Same stages as _c24_colsmol.sh's ViDoRe leg.
#
#   GPU=1 bash scripts/_c24b_colsmol_mmdocir.sh
set -u -o pipefail
cd /data/prusek/SUJBOT_benchmarks
export HF_HOME=/data/prusek/SUJBOT_benchmarks/data/hf_cache
export BENCH_DATA_ROOT=/data/prusek/SUJBOT_benchmarks/data
export PYTHONPATH=src:scripts
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=${GPU:-1}
unset HF_HUB_OFFLINE
PY=/data/prusek/venvs/colnomic/bin/python
CPU=/data/prusek/SUJBOT_benchmarks/.venv/bin/python
M=colsmol-500m; TAG=mmdocir-colsmol
MC=data/index/mmdocir/$M/image/mv_pooled_all; MQ=data/index/mmdocir/$M/_queries_english.npz
N_ONLY="full,bin,pca64,pcapq64m16,pool50,pool33,pool25"
log () { echo "$(date '+%m-%d %H:%M:%S') [C24b] $*"; }
mkdir -p data/logs; echo $$ > data/logs/c24b_colsmol.pid
[ -f runs/r1_cert/PREREGISTRATION_colsmol.md ] || { log "REFUSING: ColSmol's prediction file is missing"; exit 2; }
log "=== 1/3 MMDocIR: embed straight to int8"
if [ -z "$(ls $MC/mv_*.npz 2>/dev/null)" ]; then
  $PY -u scripts/r1_embed_corpus.py --model $M --dataset mmdocir || { log "FAILED embed"; exit 1; }
else log "cache present ($(ls $MC/mv_*.npz | wc -l) chunks)"; fi
[ -f "$MQ" ] || $PY -u scripts/r1_dump_queries.py --model $M --dataset mmdocir --languages english || { log "FAILED queries"; exit 1; }
log "=== 2/3 fit"
[ -f "data/index/_r1_fits/$TAG/pca.npz" ] || $CPU -u scripts/r1_fit.py --cache-dir "$MC" --fit-tag "$TAG" \
  --pca-dims 64 32 16 --pq "64:32,16" "32:8" || { log "FAILED fit"; exit 1; }
log "=== 3/3 classic grid, EigQ family + spectral baselines"
$PY -u scripts/r1_grid.py --transform-workers 12 --model $M --dataset mmdocir --point all --seed s0 \
  --fit-tag "$TAG" --device cuda --only "$N_ONLY" --queries-npz "$MQ" --cache-dir "$MC" || { log "FAILED grid"; exit 1; }
$PY -u scripts/r1_spectral.py --model $M --dataset mmdocir --point all --seed s0 \
  --eq 3,2,1 --with-baselines --device cuda --transform-workers 12 --queries-npz "$MQ" || { log "FAILED spectral"; exit 1; }
log "C24B_DONE"
