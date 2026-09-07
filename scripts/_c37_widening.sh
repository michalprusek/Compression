#!/bin/bash
# C37: the converse manipulation, one checkpoint at a time, end to end.
#
#   bash scripts/_c37_widening.sh smoke <model-pre>
#   GPU=1 bash scripts/_c37_widening.sh run <model-pre>
#
# Stages, in the only order the pre-registration permits:
#   embed -> query dump -> usable width -> FILE THE PREDICTION -> score.
#
# The prediction is filed by scripts/_c24_file_prediction.py, whose thresholds are constants in
# its source and which refuses to overwrite an existing file, and the scoring stage REFUSES to
# start until that file exists. That ordering is the whole apparatus: a descriptor read before a
# prediction is written is a description, not a prediction, and no amount of good intent
# substitutes for the file being on disk first.
#
# r1_grid.py is deliberately not used for the baselines. It keys its recipe grid on native token
# width and has families for 4096/3072/2560/320/128 only, so a 768- or 960-dimensional
# manipulation has no family and it refuses -- correctly. r1_spectral's --with-baselines adds
# `full` and `bin` as plain specs with no grid family involved.
set -u
cd /data/prusek/SUJBOT_benchmarks
source scripts/_c19_gpu_gate.sh
export HF_HOME=/data/prusek/SUJBOT_benchmarks/data/hf_cache
export BENCH_DATA_ROOT=/data/prusek/SUJBOT_benchmarks/data
export PYTHONPATH=src:scripts
export TOKENIZERS_PARALLELISM=false

RULE=runs/r1_cert/PREREGISTRATION_widening_RULE.md
COLNOMIC=/data/prusek/venvs/colnomic/bin/python
MODE=${1:?usage: _c37_widening.sh <smoke|run> <model-pre>}
M=${2:?model config name, e.g. colsmol-500m-pre}
PY=$COLNOMIC
log () { echo "$(date '+%m-%d %H:%M:%S') [C37-$MODE $M] $*"; }
mkdir -p data/logs; echo $$ > "data/logs/c37_${M}.pid"
# every scored cell of this run is echoed as a json line into the launcher's log
LOGFILE=${LOGFILE:-data/logs/c37_widening.log}

[ -f "$RULE" ] || { log "REFUSING: $RULE missing"; exit 2; }
PRE_DIM=$($PY -c "import yaml;print(yaml.safe_load(open('configs/models/$M.yaml'))['extra']['pre_dim'])")
PARENT=${M%-pre}
PRED=runs/r1_cert/PREREGISTRATION_widening_${M}.md
CACHE=data/index/vidore_v3/$M/image/mv_pooled_all
QNPZ=data/index/vidore_v3/$M/_queries_english.npz

if [ "$MODE" = smoke ]; then
  $PY scripts/_c19_smoke.py --model "$M" --expect-dim "$PRE_DIM" || { log "!! SMOKE FAILED"; exit 1; }
  log "smoke OK"; exit 0
fi

FREE=$(df -BG --output=avail /data | tail -1 | tr -dc 0-9)
NEED=$(( 19252 * 900 * PRE_DIM / 1000000000 + 10 ))
[ "$FREE" -ge "$NEED" ] || { log "REFUSING: ${FREE}G free on /data, need ~${NEED}G"; exit 2; }
log "free ${FREE}G, need ~${NEED}G; parent=$PARENT pre_dim=$PRE_DIM"

GATE_GPU=${GPU:-1}; wait_for_gpus; export CUDA_VISIBLE_DEVICES=${GPU:-1}

if [ ! -d "$CACHE" ] || [ -z "$(ls $CACHE/mv_*.npz 2>/dev/null)" ]; then
  log "embed 19,252 ViDoRe pages at ${PRE_DIM}-d"
  $PY -u scripts/r1_embed_corpus.py --model "$M" --dataset vidore_v3 || { log "!! embed failed"; exit 1; }
else
  log "cache present ($(ls $CACHE/mv_*.npz | wc -l) chunks), skipping embed"
fi
[ -f "$QNPZ" ] || $PY -u scripts/r1_dump_queries.py --model "$M" --dataset vidore_v3 --languages english \
  || { log "!! query dump failed"; exit 1; }

log "usable width (200 int8 pages, seed 0 -- the table's own script, sample and seed)"
$PY -u scripts/r1_usable_width.py --cache-dir "$CACHE" --label "$M" || { log "!! usable width failed"; exit 1; }

if [ -f "$PRED" ]; then
  log "prediction already filed: $PRED"
else
  log "FILING THE PREDICTION -- nothing is scored before this exists"
  $PY scripts/_c24_file_prediction.py --label "$M" --rule "$RULE" --out "$PRED" \
    || { log "!! prediction filing failed"; exit 1; }
fi

log "scoring: EigQ family, then full + 8x binarization"
$PY -u scripts/r1_spectral.py --model "$M" --dataset vidore_v3 --point all --seed s0 \
   --eq 3,2,1 --heads "" --queries-npz "$QNPZ" --device cuda --transform-workers 8 \
   || { log "!! EigQ failed"; exit 1; }
$PY -u scripts/r1_spectral.py --model "$M" --dataset vidore_v3 --point all --seed s0 \
   --with-baselines --heads "" --only full,bin --queries-npz "$QNPZ" \
   --device cuda --transform-workers 8 || { log "!! baselines failed"; exit 1; }

log "evaluating against the filed prediction"
# The -pre cells are not in the ledger until it is rebuilt, so the evaluator reads them from
# this campaign's own log. Without --log it looked in the ledger, found nothing, and reported a
# failure that was really a missing input.
$PY scripts/r1_eval_widening.py --label "$M" --parent "$PARENT" --log "$LOGFILE" \
   --out "runs/r1_cert/widening_eval_${M}.json" || log "!! eval failed"
log "C37 DONE"
