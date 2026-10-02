#!/bin/bash
# C34: does EigQ's fitted basis transfer between corpora?
#
#   bash scripts/_c34_eigq_crossfit.sh smoke                       # one encoder, one cell, both ways
#   GPU=0 bash scripts/_c34_eigq_crossfit.sh forward  <model ...>  # ViDoRe-19k basis -> slides
#   GPU=0 bash scripts/_c34_eigq_crossfit.sh reverse  <model ...>  # slides basis -> ViDoRe 19k
#   GPU=0 bash scripts/_c34_eigq_crossfit.sh both     <model ...>
#
# WHY. Section 7 tells a practitioner to ship a recipe's fitted basis with the weights.
# Section 6 tested that for PCA (a rotation transfers) and for PQ (a codebook does not), and
# left out EigQ -- the operator that sets the largest corrected ratio for most narrow encoders.
# Predictions are in runs/r1_cert/PREREGISTRATION_eigq_crossfit.md, filed and OpenTimestamped
# before the first cell here was scored; this script REFUSES to run without that file.
#
# WHAT IS AND IS NOT AT RISK. Every run carries --tag-suffix ft-vid19k / ft-slides, which is the
# ledger's existing convention for a foreign fit, so `tag_suffix == ""` filters keep excluding
# these rows: no battery cell, no Bonferroni threshold, no bite count and no number the paper
# quotes can move. Nothing here is a certificate.
#
# PROVENANCE. r1_spectral.py used to record fit_tag as "<dataset>-spectail", naming where a run
# was SCORED. These runs load a foreign basis, so each passes --fit-tag naming where the basis
# was FITTED. Without it the ledger would say the opposite of the truth.
set -u
cd /data/prusek/SUJBOT_benchmarks
source scripts/_c19_gpu_gate.sh
export HF_HOME=/data/prusek/SUJBOT_benchmarks/data/hf_cache
export BENCH_DATA_ROOT=/data/prusek/SUJBOT_benchmarks/data
export PYTHONPATH=src:scripts
export TOKENIZERS_PARALLELISM=false

PREREG=runs/r1_cert/PREREGISTRATION_eigq_crossfit.md
SLIDES=realmmrag_slides
COLNOMIC=/data/prusek/venvs/colnomic/bin/python
NEMORET=/data/prusek/venvs/nemoret/bin/python
EQ=${EQ:-3,2,1}

MODE=${1:?usage: _c34_eigq_crossfit.sh <smoke|forward|reverse|both> [model ...]}; shift || true
log () { echo "$(date '+%m-%d %H:%M:%S') [C34-$MODE] $*"; }
mkdir -p data/logs; echo $$ > "data/logs/c34_${MODE}_gpu${GPU:-x}.pid"

# The ten checkpoints carrying same-corpus EigQ cells on BOTH corpora. ColEmbed 8B is absent by
# design: its ViDoRe basis is flash-attention and its slides index an SDPA re-embed, so a
# cross-fit would confound basis transfer with the environment change (same exclusion the
# slides PCA cross-fit made).
declare -A VENV
for m in colnomic-multimodal-7b colnomic-multimodal-3b colqwen25-3b colpali-v1.3 \
         colmodernvbert colsmol-500m tomoro-colqwen3-8b tomoro-colqwen3-4b \
         nemotron-colembed-v2-4b; do VENV[$m]=$COLNOMIC; done
VENV[nemoret-colembed-3b-v1]=$NEMORET
ALL_MODELS="${!VENV[@]}"

[ -f "$PREREG" ] || { log "REFUSING: $PREREG missing. File the predictions before scoring."; exit 2; }

# A ViDoRe basis lives under the native ViDoRe cache; the ViDoRe point that the same-corpus EigQ
# cells were scored at is "all" for every encoder here (ColNomic's carry the wide19k label, and
# r1_spectral's --point-label is what puts it there), so the reverse direction scores point
# "all" and labels it the same way the native run did.
basis () { echo "data/index/$1/$2/_r1_fits/ss_basis.npz"; }
qnpz  () { echo "data/index/$1/$2/_queries_english.npz"; }

# ColNomic ships six language query dumps and refuses to guess, so --queries-npz is ALWAYS
# passed explicitly here rather than for the one model that needs it (PAPER_LOG, operational
# notes): a flag that is sometimes omitted is a flag that will be omitted on the wrong model.
run_one () {  # model  target_dataset  target_point  point_label  basis_dataset  suffix
  local m=$1 tds=$2 tpt=$3 tlabel=$4 bds=$5 suffix=$6
  local py=${VENV[$m]} b q
  b=$(basis "$bds" "$m"); q=$(qnpz "$tds" "$m")
  [ -f "$b" ] || { log "skip $m/$suffix: no basis $b"; return 0; }
  [ -f "$q" ] || { log "skip $m/$suffix: no query dump $q"; return 0; }
  log "$m  basis=$bds -> score=$tds/$tlabel  ($suffix)"
  $py -u scripts/r1_spectral.py --model "$m" --dataset "$tds" --point "$tpt" \
      --point-label "$tlabel" --seed s0 --ss-basis "$b" --eq "$EQ" --heads "" \
      --tag-suffix "$suffix" --fit-tag "${bds}-spectail" --queries-npz "$q" \
      --device cuda --transform-workers 8 || log "!! FAILED $m $suffix"
}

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

case "$MODE" in
  smoke)
    M=colmodernvbert
    log "smoke: $M, EigQ-3 only, both directions"
    EQ=3
    VL=$(vidore_label $M); log "  native ViDoRe point label for $M: '$VL'"
    [ -n "$VL" ] || { log "!! could not read the native ViDoRe point label"; exit 2; }
    run_one $M $SLIDES all all vidore_v3 ft-vid19k
    run_one $M vidore_v3 all "$VL" $SLIDES ft-slides
    log "smoke done -- inspect the two new ledger rows before launching the matrix"
    ;;
  forward|reverse|both)
    GATE_GPU=${GPU:-0}; wait_for_gpus; export CUDA_VISIBLE_DEVICES=${GPU:-0}
    MODELS=${*:-$ALL_MODELS}
    for M in $MODELS; do
      [ -n "${VENV[$M]:-}" ] || { log "unknown model $M"; exit 2; }
      VL=$(vidore_label "$M")
      [ -n "$VL" ] || { log "skip $M: no native ViDoRe EigQ-3 row to pair against"; continue; }
      # belt and braces: the awk above already restricts to the two full-corpus labels, and a
      # ladder label here would mean a 19k run filed as a sweep point.
      case "$VL" in all|wide19k) ;; *) log "REFUSING: point label '$VL' is not a full-corpus label"; exit 2 ;; esac
      [ "$MODE" != reverse ] && run_one "$M" $SLIDES all all vidore_v3 ft-vid19k
      [ "$MODE" != forward ] && run_one "$M" vidore_v3 all "$VL" $SLIDES ft-slides
    done
    log "C34 $MODE done"
    ;;
  *) log "unknown mode $MODE"; exit 2 ;;
esac
