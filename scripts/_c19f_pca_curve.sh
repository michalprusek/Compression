#!/bin/bash
# C19f: a full PCA-k trajectory beside the prefix-truncation curve of Fig. 1.
#
# What this fixes. Sec. 5 admits the weakest link in the width argument: a prefix moves usable
# width and d together, so the truncation sweep alone cannot separate the spectral descriptor
# from the 1/sqrt(d) behaviour of sign codes. Four points (native, PCA-1641, PCA-128,
# prefix-256) currently do the separating, and the paper says so -- "the dissociation rests on
# the ordering of four points rather than an orthogonal manipulation".
#
# A second full trajectory is the cheap way to strengthen that. PCA-k and prefix-k reach the
# same d by different routes and land at DIFFERENT usable widths, so plotting both against
# usable width and against d answers the question directly: if the deficits collapse onto one
# curve in usable width and onto two in d, the descriptor is doing the work and d is not.
#
# No GPU embedding and no refit: every k below is <= 1641, the width of the components already
# in the vidore19000s0-colembed-k1641 fit. Scoring 2,419 queries against 19,252 pages at six
# widths is the whole cost.
#
# --family 4096f, not the native-dim dispatch: these specs must NOT become part of what a
# normal ColEmbed grid run expands to, or every future ledger rebuild -- and the counts the
# paper quotes from it -- would move.
set -u
cd /data/prusek/SUJBOT_benchmarks
source scripts/_c19_gpu_gate.sh
export HF_HOME=/data/prusek/SUJBOT_benchmarks/data/hf_cache
export BENCH_DATA_ROOT=/data/prusek/SUJBOT_benchmarks/data
export PYTHONPATH=src:scripts
export TOKENIZERS_PARALLELISM=false
PY=/data/prusek/venvs/nemoret/bin/python
CPU=/data/prusek/SUJBOT_benchmarks/.venv/bin/python
M=nemotron-colembed-v2-8b
# ColEmbed's ViDoRe cache is PER-SUBSET, not pooled, and the order is load-bearing: CorpusCache
# concatenates the dirs as given and every page index downstream is positional, so a different
# order silently scores the wrong pages. This is the same ORDER _c13/_c14/_c15 use. The first
# version of this script assumed mv_pooled_all and died on a missing directory -- which is the
# good failure; the bad one would have been a pooled cache existing in the wrong order.
ORDER=(finance_fr finance_en computer_science hr energy industrial pharmaceuticals physics)
VCARGS=(); for s in "${ORDER[@]}"; do VCARGS+=(--cache-dir "data/index/vidore_v3/$M/image/mv_subset_$s"); done
VQ=data/index/vidore_v3/$M/_queries_english.npz
FIT=data/index/_r1_fits/vidore19000s0-colembed-k1641
log () { echo "$(date '+%m-%d %H:%M:%S') [F] $*"; }
echo $$ > data/logs/c19f.pid

GATE_GPU=${GPU:-1}
wait_for_gpus
export CUDA_VISIBLE_DEVICES=${GPU:-1}

log "=== usable width of each PCA-k representation (CPU, no model)"
# The descriptor reading for the projected representation, not for the native one: this is the
# x-axis of the new trajectory, and it is read the same way as every row of Table 1.
for k in 1641 1024 512 256 192 128; do
  $CPU -u scripts/r1_usable_width.py "${VCARGS[@]}" --label "$M-pca$k" \
    --pca-path "$FIT/pca.npz" --pca-dims "$k" \
    --out runs/r1_cert/usable_width.json || exit 1
done

log "=== score the PCA-k curve at high power (2,419 queries, 19,252 pages)"
# --tag-suffix pcacurve, for two independent reasons, both load-bearing.
#
# ONE BASIS. r1_grid skips any spec whose run dir already exists, and the dir is keyed by
# (model, dataset, point, seed, method) WITHOUT the fit tag. ColEmbed already has pca128,
# pca160, pca192, pca256 at this point from the vidore19000s0-colembed fit -- which today holds
# only 192 components, though those runs plainly used more (pca256 scores 0.6255 against
# pca192's 0.6198, so it was refit smaller afterwards). Without a suffix, four of the six points
# would be skipped and silently keep a basis this curve did not fit, while the other two came
# from k1641. A trajectory assembled from two bases is not a trajectory.
#
# COUNTS. Every ledger analysis in this study filters tag_suffix == "" for the main grid, so a
# suffixed run cannot move \biteWideN, the certification battery, or any count the paper quotes.
# These points are a side analysis of ColEmbed's own geometry, not new frontier configurations,
# and they should not be counted as if they were.
$PY -u scripts/r1_grid.py --transform-workers 12 --model $M --dataset vidore_v3 \
  --point all --seed s0 --family 4096f --fit-tag vidore19000s0-colembed-k1641 \
  --tag-suffix pcacurve \
  --device cuda --queries-npz "$VQ" "${VCARGS[@]}" || exit 1

log "=== C19F_DONE"
