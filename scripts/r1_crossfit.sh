#!/bin/bash
# R1 cross-fit matrix: is the compression basis an ENCODER property (corpus-agnostic)?
# Fits from {sujb, vidore19k, mmdocir} evaluated on the other corpora (PCA-family specs
# only), + fit-sample-size ablation. MMDocIR joins as a third full-eval corpus (caches
# exist for both models). All offline except the two query dumps.
set -euo pipefail
cd /data/prusek/SUJBOT_benchmarks
export PYTHONPATH=src:scripts

CE=nemotron-colembed-v2-8b
CN=colnomic-multimodal-7b
CE_ONLY=pca512,pca256,pca128,pcapq256m128,pcapq256m64,pcapq128m32,full,bin
CN_ONLY=pca64,pca32,pca16,pcapq64m32,pcapq64m16,pcapq32m8,full,bin
VID_CACHE=(--cache-dir data/index/vidore_v3/$CE/image/mv_subset_finance_fr --cache-dir data/index/vidore_v3/$CE/image/mv_subset_finance_en --cache-dir data/index/vidore_v3/$CE/image/mv_subset_computer_science --cache-dir data/index/vidore_v3/$CE/image/mv_subset_hr --cache-dir data/index/vidore_v3/$CE/image/mv_subset_energy --cache-dir data/index/vidore_v3/$CE/image/mv_subset_industrial --cache-dir data/index/vidore_v3/$CE/image/mv_subset_pharmaceuticals --cache-dir data/index/vidore_v3/$CE/image/mv_subset_physics)

# 1. mmdocir query dumps (GPU, brief)
[ -f data/index/mmdocir/$CE/_queries_*.npz ] 2>/dev/null || \
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/r1_dump_queries.py --model $CE --dataset mmdocir
ls data/index/mmdocir/$CN/_queries_*.npz > /dev/null 2>&1 || \
  CUDA_VISIBLE_DEVICES=0 /data/prusek/venvs/colnomic/bin/python scripts/r1_dump_queries.py --model $CN --dataset mmdocir

# 2. mmdocir native fits
[ -f data/index/_r1_fits/mmdocir-colembed/pqpca128_m32.npz ] || .venv/bin/python scripts/r1_fit.py \
  --cache-dir data/index/mmdocir/$CE/image/mv_pooled_all --fit-tag mmdocir-colembed \
  --pca-dims 512 256 128 --pq "256:128,64" "128:32"
[ -f data/index/_r1_fits/mmdocir-colnomic/pqpca32_m8.npz ] || .venv/bin/python scripts/r1_fit.py \
  --cache-dir data/index/mmdocir/$CN/image/mv_pooled_all --fit-tag mmdocir-colnomic \
  --pca-dims 64 32 16 --pq "64:32,16" "32:8"

# 3. mmdocir native grids (third eval corpus)
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u scripts/r1_grid.py --transform-workers 8 \
  --model $CE --dataset mmdocir --point all --fit-tag mmdocir-colembed --device cuda --only $CE_ONLY
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u scripts/r1_grid.py --transform-workers 8 \
  --model $CN --dataset mmdocir --point all --fit-tag mmdocir-colnomic --device cuda --only $CN_ONLY

# 4. cross-fit evals (fit X -> eval Y), PCA-family only, tag-suffix per fit origin
crossfit () { # model dataset fit_tag suffix only extra_cache...
  local model=$1 dataset=$2 fit=$3 suffix=$4 only=$5; shift 5
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u scripts/r1_grid.py --transform-workers 8 \
    --model "$model" --dataset "$dataset" --point all --fit-tag "$fit" \
    --tag-suffix "$suffix" --device cuda --only "$only" "$@"
}
# mmdocir eval with foreign fits
crossfit $CE mmdocir sujb-colembed ft-sujb $CE_ONLY
crossfit $CE mmdocir vidore19000s0-colembed ft-vid19k $CE_ONLY
crossfit $CN mmdocir sujb-colnomic ft-sujb $CN_ONLY
crossfit $CN mmdocir vidore19000s0-colnomic ft-vid19k $CN_ONLY
# sujb eval with foreign fits
crossfit $CE sujb vidore19000s0-colembed ft-vid19k $CE_ONLY
crossfit $CE sujb mmdocir-colembed ft-mmdocir $CE_ONLY
crossfit $CN sujb vidore19000s0-colnomic ft-vid19k $CN_ONLY
crossfit $CN sujb mmdocir-colnomic ft-mmdocir $CN_ONLY
# vidore 19k eval with mmdocir fit (sujb+vid500 transfers already measured)
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u scripts/r1_grid.py --transform-workers 8 \
  --model $CE --dataset vidore_v3 --point 19000 --seed s0 --fit-tag mmdocir-colembed \
  --tag-suffix ft-mmdocir --device cuda --only $CE_ONLY "${VID_CACHE[@]}"
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u scripts/r1_grid.py --transform-workers 8 \
  --model $CN --dataset vidore_v3 --point 19000 --seed s0 --fit-tag mmdocir-colnomic \
  --tag-suffix ft-mmdocir --device cuda --only $CN_ONLY \
  --cache-dir data/index/vidore_v3/$CN/image/mv_pooled_all

# 5. fit-sample-size ablation (sujb, ColEmbed): 150k default vs 10k vs 1k patches
for S in 10000 1000; do
  TAG=sujb-colembed-s$S
  [ -f data/index/_r1_fits/$TAG/pqpca256_m64.npz ] || .venv/bin/python scripts/r1_fit.py \
    --cache-dir data/index/sujb/$CE/image/mv_pooled_all --fit-tag $TAG \
    --pca-dims 256 --pq "256:64" --sample $S
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u scripts/r1_grid.py \
    --model $CE --dataset sujb --point all --fit-tag $TAG --tag-suffix fs$S \
    --device cuda --only pca256,pcapq256m64
done
echo "R1 CROSSFIT PHASE DONE"
