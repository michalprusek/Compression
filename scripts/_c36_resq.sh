#!/bin/bash
# C36: residual quantization as a sixth operator, on every released checkpoint.
#
#   bash scripts/_c36_resq.sh smoke                    # one encoder, fit + one cell
#   GPU=0 bash scripts/_c36_resq.sh fit   [model ...]  # codecs only (CPU-bound k-means)
#   GPU=0 bash scripts/_c36_resq.sh score [model ...]  # ResQ-2 and ResQ-1 on ViDoRe 19k
#
# WHY. Section 3 excluded residual quantization because it "is entangled with inverted-list
# machinery an exhaustive scan lacks". That is false -- the centroid assignment is a code, not a
# candidate generator -- and the sentence is retracted. Predictions are in
# runs/r1_cert/PREREGISTRATION_resq.md, filed and OpenTimestamped before the first cell; this
# script REFUSES to score without that file.
#
# WHAT IT COSTS. 22 new battery cells take the family 322 -> 344 and tighten Bonferroni to
# 1.453e-4, which demotes ce-mmdocir/bin and nr-mmdocir/bin (both p = 1.500e-4) from corrected to
# nominal. That is priced in the pre-registration, not discovered in the new table. We do not
# shrink the family to protect them.
set -u
cd /data/prusek/SUJBOT_benchmarks
source scripts/_c19_gpu_gate.sh
export HF_HOME=/data/prusek/SUJBOT_benchmarks/data/hf_cache
export BENCH_DATA_ROOT=/data/prusek/SUJBOT_benchmarks/data
export PYTHONPATH=src:scripts
export TOKENIZERS_PARALLELISM=false

PREREG=runs/r1_cert/PREREGISTRATION_resq.md
COLNOMIC=/data/prusek/venvs/colnomic/bin/python
NEMORET=/data/prusek/venvs/nemoret/bin/python
K=${K:-1024}          # pre-registered centroid count; changing it invalidates the filing
BITS=${BITS:-2,1}

MODE=${1:?usage: _c36_resq.sh <smoke|fit|score> [model ...]}; shift || true
log () { echo "$(date '+%m-%d %H:%M:%S') [C36-$MODE] $*"; }
mkdir -p data/logs; echo $$ > "data/logs/c36_${MODE}_gpu${GPU:-x}.pid"

declare -A VENV
for m in colnomic-multimodal-7b colnomic-multimodal-3b colqwen25-3b colpali-v1.3 \
         colmodernvbert colsmol-500m tomoro-colqwen3-8b tomoro-colqwen3-4b \
         nemotron-colembed-v2-4b nemotron-colembed-v2-8b; do VENV[$m]=$COLNOMIC; done
VENV[nemoret-colembed-3b-v1]=$NEMORET
ALL="${!VENV[@]}"

[ -f "$PREREG" ] || { log "REFUSING: $PREREG missing. File the predictions before scoring."; exit 2; }

# The ViDoRe point label differs per encoder (ColNomic's rows carry wide19k, the rest 'all');
# read it from the ledger so a ResQ row pairs with the full row the battery will compare it to.
vidore_label () {
  awk -F, -v m="$1" '$1==m && $2=="vidore_v3" && $5=="full" && $7=="" && $4=="s0" {print $3; exit}' \
      runs/r1_frontier.csv
}

fit_one () {
  local m=$1 py=${VENV[$m]}
  local out="data/index/vidore_v3/$m/_r1_fits/resq_k${K}_b2.npz"
  if [ -f "$out" ]; then log "codec present, skipping fit ($m)"; return 0; fi
  log "fit codec K=$K bits=$BITS  ($m)"
  $py -u scripts/r1_fit_resq.py --model "$m" --dataset vidore_v3 --point all \
      --bits "$BITS" --k "$K" || { log "!! fit failed $m"; return 1; }
}

score_one () {
  local m=$1 py=${VENV[$m]} vl q
  vl=$(vidore_label "$m"); q=data/index/vidore_v3/$m/_queries_english.npz
  [ -n "$vl" ] || { log "skip $m: no native ViDoRe full row to pair against"; return 0; }
  [ -f "$q" ] || { log "skip $m: no query dump"; return 0; }
  log "score ResQ ($BITS) on ViDoRe/$vl  ($m)"
  $py -u scripts/r1_spectral.py --model "$m" --dataset vidore_v3 --point all \
      --point-label "$vl" --seed s0 --resq "$BITS" --resq-k "$K" --heads "" \
      --queries-npz "$q" --device cuda --transform-workers 8 || log "!! score failed $m"
}

case "$MODE" in
  smoke)
    M=colmodernvbert
    log "smoke: $M, fit then ResQ-2 only"
    BITS=2; fit_one $M || exit 1
    python3 - <<'PY' || exit 1
import json, glob, sys
f = sorted(glob.glob("data/index/vidore_v3/colmodernvbert/_r1_fits/resq_k*_b2.json"))
if not f:
    sys.exit("no codec metadata written")
m = json.load(open(f[-1]))
print("codec:", m)
# A codec with dead levels quantizes two buckets to one value and is not the codec we filed.
assert m["dead_levels"] == 0, f"{m['dead_levels']} collapsed buckets"
assert m["d"] == 128 and m["k"] == 1024 and m["bits"] == 2
assert m["resid_abs_mean"] > 0, "residuals are identically zero: the assignment is degenerate"
print("codec sanity OK")
PY
    GATE_GPU=${GPU:-0}; wait_for_gpus; export CUDA_VISIBLE_DEVICES=${GPU:-0}
    score_one $M
    log "smoke done -- check the ratio is ~3.85x before launching the matrix"
    ;;
  fit)
    for M in ${*:-$ALL}; do [ -n "${VENV[$M]:-}" ] || { log "unknown $M"; exit 2; }; fit_one "$M"; done
    log "C36 fit done"
    ;;
  score)
    GATE_GPU=${GPU:-0}; wait_for_gpus; export CUDA_VISIBLE_DEVICES=${GPU:-0}
    for M in ${*:-$ALL}; do [ -n "${VENV[$M]:-}" ] || { log "unknown $M"; exit 2; }; score_one "$M"; done
    log "C36 score done"
    ;;
  *) log "unknown mode $MODE"; exit 2 ;;
esac
