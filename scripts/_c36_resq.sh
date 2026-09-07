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

# The ViDoRe point LABEL differs per encoder AND per script. r1_grid writes "all"; r1_spectral
# writes "wide19k" for ColNomic and ColQwen (the ledger's documented point alias, and what the
# battery's wide19k method globs look for). A new spectral row must carry the label that
# encoder's battery cell globs, or the cell is SKIPPED -- and a battery assembled from whatever
# survived has a loosened Bonferroni.
#
# Three rules, in this order, each of which was needed:
#   1. only the two full-corpus labels. Otherwise awk returns the ledger's first matching row,
#      which for an encoder carrying the size sweep is point "500": the run then scores all
#      19,252 pages while labelling itself a 500-page point. A mislabelled row, not a crash.
#   2. prefer "all". ColPali carries eq3 under BOTH labels (a stale 2026-07-26 wide19k set and
#      the current "all" one) and file order returns the stale one.
#   3. fall back to "wide19k", which is where ColNomic's and ColQwen's spectral rows live, and
#      then to the full row's label for ColEmbed, which has no EigQ rows at all.
vidore_label () {
  local m=$1 l=""
  for want in all wide19k; do
    l=$(awk -F, -v m="$m" -v w="$want" '$1==m && $2=="vidore_v3" && $4=="s0" && $7=="" && \
                                        $5=="eq3" && $3==w {print $3; exit}' runs/r1_frontier.csv)
    [ -n "$l" ] && { echo "$l"; return; }
  done
  for want in all wide19k; do
    l=$(awk -F, -v m="$m" -v w="$want" '$1==m && $2=="vidore_v3" && $4=="s0" && $7=="" && \
                                        $5=="full" && $3==w {print $3; exit}' runs/r1_frontier.csv)
    [ -n "$l" ] && { echo "$l"; return; }
  done
}

FAILED=0

fit_one () {
  local m=$1 py=${VENV[$m]} b missing=""
  # EVERY requested bit width, not just one: the smoke stage fits b2 alone, and testing only b2
  # made a later two-bit fit a silent no-op whose missing b1 codec then killed scoring for that
  # checkpoint entirely -- zero of its two pre-registered cells, and the script still exited 0.
  for b in ${BITS//,/ }; do
    [ -f "data/index/vidore_v3/$m/_r1_fits/resq_k${K}_b${b}.npz" ] || missing="$missing $b"
  done
  if [ -n "$missing" ]; then
    log "fit codec K=$K bits=$missing  ($m)"
    $py -u scripts/r1_fit_resq.py --model "$m" --dataset vidore_v3 --point all \
        --bits "$(echo $missing | tr ' ' ,)" --k "$K" \
        || { log "!! fit failed $m"; FAILED=1; return 1; }
  else
    log "codecs present for bits [$BITS] ($m)"
  fi
  # Every checkpoint gets the sanity check, with the width read from the codec rather than
  # hard-coded, so it applies to the 320-d and wide arms too.
  $py scripts/r1_check_resq_codec.py --model "$m" --bits "$BITS" --k "$K" \
      || { log "!! codec sanity failed $m"; FAILED=1; return 1; }
}

score_one () {
  local m=$1 py=${VENV[$m]} vl q
  vl=$(vidore_label "$m"); q=data/index/vidore_v3/$m/_queries_english.npz
  [ -n "$vl" ] || { log "skip $m: no native ViDoRe full row to pair against"; return 0; }
  # belt and braces: the awk above already restricts to the two full-corpus labels, and a
  # ladder label here would mean a 19k run filed as a sweep point.
  case "$vl" in all|wide19k) ;; *) log "REFUSING: point label '$vl' is not a full-corpus label"; exit 2 ;; esac
  [ -f "$q" ] || { log "skip $m: no query dump"; return 0; }
  log "score ResQ ($BITS) on ViDoRe/$vl  ($m)"
  $py -u scripts/r1_spectral.py --model "$m" --dataset vidore_v3 --point all \
      --point-label "$vl" --seed s0 --resq "$BITS" --resq-k "$K" --heads "" \
      --queries-npz "$q" --device cuda --transform-workers 8 \
      || { log "!! score failed $m"; FAILED=1; }
}

case "$MODE" in
  smoke)
    M=colmodernvbert
    log "smoke: $M, fit then ResQ-2 only"
    BITS=2; fit_one $M || exit 1
    true
    GATE_GPU=${GPU:-0}; wait_for_gpus; export CUDA_VISIBLE_DEVICES=${GPU:-0}
    score_one $M
    log "smoke done -- check the ratio is ~3.85x before launching the matrix"
    ;;
  fit)
    for M in ${*:-$ALL}; do [ -n "${VENV[$M]:-}" ] || { log "unknown $M"; exit 2; }; fit_one "$M" || true; done
    log "C36 fit done (failures: $FAILED)"; exit $FAILED
    ;;
  score)
    GATE_GPU=${GPU:-0}; wait_for_gpus; export CUDA_VISIBLE_DEVICES=${GPU:-0}
    for M in ${*:-$ALL}; do [ -n "${VENV[$M]:-}" ] || { log "unknown $M"; exit 2; }; score_one "$M"; done
    # A checkpoint that contributed none of its pre-registered cells must not look like a clean
    # run: the battery would then be assembled from whatever survived, which loosens Bonferroni.
    log "C36 score done (failures: $FAILED)"; exit $FAILED
    ;;
  *) log "unknown mode $MODE"; exit 2 ;;
esac
