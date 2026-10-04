#!/bin/bash
# C53: the d128 truncation control on the slides corpus (the probe table's last empty cell).
# Same stages as the ViDoRe d128 control in _c4_strengthen_chain.sh (fp16 store, own index as
# reference), under SDPA like every other ColEmbed slides cell.
#
#   GPU=1 bash scripts/_c53_d128_slides.sh
#   ROOT=/disk2/prusek/SUJBOT_benchmarks HF=/disk2/prusek/hf_cache PY=/scratch/prusek/envs/colnomic/bin/python \
#     CPU=/scratch/prusek/envs/colnomic/bin/python TMP=/disk2/prusek/tmp GPU=0 bash scripts/_c53_d128_slides.sh   # tulen
#   (run on tulen 2026-10-04: both kajman GPUs fell off the bus, Xid 79)
set -u -o pipefail
ROOT=${ROOT:-/data/prusek/SUJBOT_benchmarks}
cd $ROOT
export HF_HOME=${HF:-$ROOT/data/hf_cache}
export BENCH_DATA_ROOT=$ROOT/data
export PYTHONPATH=src:scripts
export TOKENIZERS_PARALLELISM=false
export TMPDIR=${TMP:-/data2/prusek/tmp}
export BENCH_STORE_FP16=1
export CUDA_VISIBLE_DEVICES=${GPU:-1}
PY=${PY:-/data/prusek/venvs/colnomic/bin/python}
CPU=${CPU:-/data/prusek/SUJBOT_benchmarks/.venv/bin/python}
M=nemotron-colembed-v2-8b-d128-sdpa; DS=realmmrag_slides; TAG=slides-d128
MC=data/index/$DS/$M/image/mv_pooled_all; MQ=data/index/$DS/$M/_queries_english.npz
log () { echo "$(date '+%m-%d %H:%M:%S') [C53] $*"; }
log "=== 1/3 embed"
$PY -u scripts/r1_embed_corpus.py --model $M --dataset $DS || { log "!! FAILED embed"; exit 1; }
[ -f "$MQ" ] || $PY -u scripts/r1_dump_queries.py --model $M --dataset $DS --languages english || { log "!! FAILED queries"; exit 1; }
log "=== 2/3 fit"
[ -f "data/index/_r1_fits/$TAG/pca.npz" ] || $CPU -u scripts/r1_fit.py --cache-dir "$MC" --fit-tag "$TAG" \
  --pca-dims 64 32 16 --pq "64:32,16" "32:8" || { log "!! FAILED fit"; exit 1; }
log "=== 3/3 probe cells: full, bin"
$PY -u scripts/r1_grid.py --model $M --dataset $DS --point all --seed s0 --fit-tag "$TAG" --device cuda \
  --only "full,bin" --queries-npz "$MQ" --cache-dir "$MC" || { log "!! FAILED grid"; exit 1; }
log "C53_DONE"
