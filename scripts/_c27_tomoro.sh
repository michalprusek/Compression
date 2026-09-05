#!/bin/bash
# C27: a TomoroAI ColQwen3 checkpoint under PREREGISTRATION_tomoro_RULE.md: embed ViDoRe -> read
# the spectrum -> file the prediction mechanically (both descriptors) -> parity -> fit -> decisive
# cells -> slides. Refuses to score without the prediction file. MMDocIR is not run here.
#
#   GPU=0 bash scripts/_c27_tomoro.sh tomoro-colqwen3-8b
set -u -o pipefail
cd /data/prusek/SUJBOT_benchmarks
export HF_HOME=/data/prusek/SUJBOT_benchmarks/data/hf_cache
export BENCH_DATA_ROOT=/data/prusek/SUJBOT_benchmarks/data
export PYTHONPATH=src:scripts
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=${GPU:-0}
unset HF_HUB_OFFLINE
PY=/data/prusek/venvs/colnomic/bin/python
CPU=/data/prusek/SUJBOT_benchmarks/.venv/bin/python
M=${1:?model}; S=${M#tomoro-colqwen3-}; S=tomoro$S
RULE=runs/r1_cert/PREREGISTRATION_tomoro_RULE.md
PRED=runs/r1_cert/PREREGISTRATION_tomoro_${M#tomoro-colqwen3-}.md
VC=data/index/vidore_v3/$M/image/mv_pooled_all; VQ=data/index/vidore_v3/$M/_queries_english.npz
SC=data/index/realmmrag_slides/$M/image/mv_pooled_all; SQ=data/index/realmmrag_slides/$M/_queries_english.npz
ONLY="full,bin,pca160,pcapq128m32,pool50,pool33,pool25"
log () { echo "$(date '+%m-%d %H:%M:%S') [C27 $M] $*"; }
mkdir -p data/logs; echo $$ > data/logs/c27_$M.pid
[ -f "$RULE" ] || { log "REFUSING: $RULE missing"; exit 2; }
log "=== 1/6 ViDoRe: embed straight to int8"
if [ -z "$(ls $VC/mv_*.npz 2>/dev/null)" ]; then
  $PY -u scripts/r1_embed_corpus.py --model $M --dataset vidore_v3 || { log "FAILED embed"; exit 1; }
else log "cache present ($(ls $VC/mv_*.npz | wc -l) chunks)"; fi
[ -f "$VQ" ] || $PY -u scripts/r1_dump_queries.py --model $M --dataset vidore_v3 --languages english || { log "FAILED queries"; exit 1; }
log "=== 2/6 the reading"
$CPU -u scripts/r1_usable_width.py --cache-dir "$VC" --label "$M" --out runs/r1_cert/usable_width.json || { log "FAILED width"; exit 1; }
log "=== 3/6 file the prediction mechanically"
$CPU -u scripts/_c24_file_prediction.py --label $M --rule "$RULE" --out "$PRED" || { log "FAILED prediction"; exit 1; }
[ -f "$PRED" ] || { log "REFUSING: prediction not filed"; exit 2; }
sed -n '1,30p' "$PRED"
log "=== 4/6 int8 parity gate"
$PY -u scripts/r1_int8_check.py --model $M --dataset vidore_v3 --languages english --n-pages 120 \
  --out-json runs/r1_int8_check_$S.json || log "!! parity check failed (non-fatal)"
log "=== 5/6 ViDoRe 19k: fit, classic grid, EigQ family + spectral baselines"
TAG=vidore19000s0-$S
[ -f "data/index/_r1_fits/$TAG/pca.npz" ] || $CPU -u scripts/r1_fit.py --cache-dir "$VC" --dataset vidore_v3 \
  --pages-json data/index/vidore_v3/_r1_ladder.json --point 19000 --seed s0 \
  --fit-tag "$TAG" --pca-dims 160 128 64 --pq "128:32" "64:16" || { log "FAILED fit"; exit 1; }
$PY -u scripts/r1_grid.py --transform-workers 12 --model $M --dataset vidore_v3 --point all --seed s0 \
  --fit-tag "$TAG" --device cuda --only "$ONLY" --queries-npz "$VQ" --cache-dir "$VC" || { log "FAILED grid"; exit 1; }
$PY -u scripts/r1_spectral.py --model $M --dataset vidore_v3 --point all --seed s0 \
  --eq 3,2,1 --with-baselines --device cuda --transform-workers 12 --queries-npz "$VQ" || { log "FAILED spectral"; exit 1; }
log "=== 6/6 slides"
if [ -z "$(ls $SC/mv_*.npz 2>/dev/null)" ]; then
  $PY -u scripts/r1_embed_corpus.py --model $M --dataset realmmrag_slides || { log "FAILED slides embed"; exit 1; }
fi
[ -f "$SQ" ] || $PY -u scripts/r1_dump_queries.py --model $M --dataset realmmrag_slides --languages english || { log "FAILED slides queries"; exit 1; }
STAG=slides-$S
[ -f "data/index/_r1_fits/$STAG/pca.npz" ] || $CPU -u scripts/r1_fit.py --cache-dir "$SC" --fit-tag "$STAG" \
  --pca-dims 160 128 64 --pq "128:32" "64:16" || { log "FAILED slides fit"; exit 1; }
$PY -u scripts/r1_grid.py --transform-workers 12 --model $M --dataset realmmrag_slides --point all --seed s0 \
  --fit-tag "$STAG" --device cuda --only "$ONLY" --queries-npz "$SQ" || { log "FAILED slides grid"; exit 1; }
$PY -u scripts/r1_spectral.py --model $M --dataset realmmrag_slides --point all --seed s0 \
  --eq 3,2,1 --with-baselines --device cuda --transform-workers 12 --queries-npz "$SQ" || { log "FAILED slides spectral"; exit 1; }
log "C27_DONE $M"
