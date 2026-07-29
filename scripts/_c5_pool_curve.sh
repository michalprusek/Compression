#!/bin/bash
# C5: the token-axis curve on PUBLIC corpora — pool50 -> 33 -> 25 -> 12 -> one vector per page.
#
# Why. Storage is n_d * d * b. The paper demonstrates the checkpoint effect on d (PCA) and b (PQ,
# binarization) but only samples the n_d axis at pool50, so it never shows where pooling breaks or
# whether the encoder split holds there too. Extrapolating the removed corpus's pool12/25/33/50
# curve predicts the split DOES hold on this axis: at ~pool12 the 4096-d encoder pays 0.011 while
# the 128-d encoders pay 0.044, four times worse, and a log-linear fit to one vector per page puts
# the 4096-d encoder near 0.05 against ~0.19-0.20 for the 128-d ones. That prediction is from data
# the paper can no longer cite, so this measures it publicly.
#
# The one-vector endpoint doubles as the null model for the fixed-dimensional-encoding section:
# MUVERA is an elaborate way to turn a token set into a single vector, mean pooling is the naive
# way, and the paper currently cannot say whether that machinery earns its keep.
#
# Expect it to certify nowhere -- MaxSim's value is a query term aligning with the ONE region that
# carries it, and averaging destroys exactly that. A confirmed collapse at the endpoint still
# bounds the operator the paper recommends, which "pool50 certifies" alone does not.
#
# CPU-heavy, GPU-light: pooling is agglomerative clustering on cached embeddings, so this can run
# beside the GPU chains. --device cpu deliberately, to stay out of their way.
set -u
cd /data/prusek/SUJBOT_benchmarks
export HF_HOME=/data/prusek/SUJBOT_benchmarks/data/hf_cache
export PYTHONPATH=src:scripts
VENV=.venv/bin/python

log() { echo "$(date '+%m-%d %H:%M:%S') $*"; }

# pool50-50-...-50 (twelve halvings) floors at a single centroid for every encoder here:
# 2^12 = 4096 exceeds both ColNomic's ~2258 and ColEmbed's ~762 tokens per page.
ONE=pool50-50-50-50-50-50-50-50-50-50-50-50
CURVE="pool50,pool33,pool25,pool12,$ONE"

CE=nemotron-colembed-v2-8b
CN=colnomic-multimodal-7b
# ColEmbed's ViDoRe cache is per-subset with no mv_pooled_all; pass all eight explicitly.
#
# ORDER IS LOAD-BEARING and must be the CORPUS BLOCK order below, not the alphabetical order a
# shell glob produces. CorpusCache concatenates these dirs into one positional page index with
# no doc ids in it, so a permuted list silently retrieves the wrong document for every page
# whose block moved. The first version of this script globbed `mv_subset_*`, which sorts to
# computer_science/energy/finance_en/finance_fr/hr/... — that scrambles the first five blocks
# while industrial/pharmaceuticals/physics keep their offsets (the five permuted blocks have
# the same total size either way), so the run neither crashed nor scored zero: it reported
# nDCG@10 0.2355 for pool33 against a true 0.6375, and the same ~0.235 for pool25 and pool12,
# because what it was measuring was "3 of 8 blocks still aligned", not the pooling ratio.
# r1_grid.py now rejects a mis-ordered list outright; this array is the correct one.
ORDER=(finance_fr finance_en computer_science hr energy industrial pharmaceuticals physics)
CE_CACHE=()
for s in "${ORDER[@]}"; do CE_CACHE+=(--cache-dir "data/index/vidore_v3/$CE/image/mv_subset_$s"); done

run() {  # run <model> <fit-tag> <dataset> <queries-npz> [extra...]
  local model="$1" fit="$2" ds="$3" q="$4"; shift 4
  log "=== pooling curve: $model on $ds"
  $VENV -u scripts/r1_grid.py --transform-workers 12 \
    --model "$model" --dataset "$ds" --point all --seed s0 \
    --fit-tag "$fit" --device cpu --only "$CURVE" \
    --queries-npz "$q" "$@" || log "!! FAILED $model $ds"
}

run $CN vidore19000s0-colnomic vidore_v3 "data/index/vidore_v3/$CN/_queries_english.npz"
run $CE vidore19000s0-colembed vidore_v3 "data/index/vidore_v3/$CE/_queries_english.npz" "${CE_CACHE[@]}"
run $CN mmdocir-colnomic mmdocir "data/index/mmdocir/$CN/_queries_english.npz"
run $CE mmdocir-colembed mmdocir "data/index/mmdocir/$CE/_queries_english.npz"

log "=== C5_POOL_CURVE_DONE"
