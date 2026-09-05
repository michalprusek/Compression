#!/bin/bash
# C29: re-embed ViDoRe with ColEmbed 8B under SDPA (the only environment the checkpoint loads in
# today) and score the headline recipes on it with the published (flash-attention) fits, so the
# paper can say whether the certificate survives the environment change it discloses.
#   GPU=1 bash scripts/_c29_colembed_sdpa.sh
set -u -o pipefail
cd /data/prusek/SUJBOT_benchmarks
export HF_HOME=/data/prusek/SUJBOT_benchmarks/data/hf_cache BENCH_DATA_ROOT=/data/prusek/SUJBOT_benchmarks/data PYTHONPATH=src:scripts TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=${GPU:-1}
PY=/data/prusek/venvs/colnomic/bin/python
M=nemotron-colembed-v2-8b-sdpa
VC=data/index/vidore_v3/$M/image/mv_pooled_all; VQ=data/index/vidore_v3/$M/_queries_english.npz
log () { echo "$(date '+%m-%d %H:%M:%S') [C29] $*"; }
echo $$ > data/logs/c29.pid
FREE=$(df -m --output=avail /data | tail -1 | tr -dc 0-9); [ "$FREE" -ge 60000 ] || { log "REFUSING: ${FREE}M free"; exit 3; }
if [ -z "$(ls $VC/mv_*.npz 2>/dev/null)" ]; then
  log "=== embed ViDoRe under SDPA (int8)"; $PY -u scripts/r1_embed_corpus.py --model $M --dataset vidore_v3 || { log "FAILED embed"; exit 1; }
fi
[ -f "$VQ" ] || $PY -u scripts/r1_dump_queries.py --model $M --dataset vidore_v3 --languages english || { log "FAILED queries"; exit 1; }
log "=== score the headline recipes with the PUBLISHED fits (vidore19000s0-colembed)"
$PY -u scripts/r1_grid.py --transform-workers 12 --model $M --dataset vidore_v3 --point all --seed s0 \
  --fit-tag vidore19000s0-colembed --device cuda --only full,bin,pcapq256m64,stack-pool50-pca256-m64 \
  --queries-npz "$VQ" --cache-dir "$VC" || { log "FAILED grid"; exit 1; }
log "C29_DONE"
