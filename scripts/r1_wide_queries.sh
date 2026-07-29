#!/bin/bash
# R1 wide-query power runs: ALL 2419 EN ViDoRe queries on the large scale points
# (19k full corpus, 40k/150k extended), frontier-relevant specs only. Complements the
# 92-query deep ladder (which carries the paired 500->150k trajectory) with 5x the
# statistical power where golds fit. Production framing: report nDCG x ms x KB/page.
set -euo pipefail
cd /data/prusek/SUJBOT_benchmarks
export PYTHONPATH=src:scripts

CE=nemotron-colembed-v2-8b
CN=colnomic-multimodal-7b
CE_ONLY=full,bin,bin-pca256,pcapq256m64,stack-pool50-pca256-m64,pool50,fde-r16k5p64-rs20
CN_ONLY=full,bin,pcapq64m32,stack-pool50-pca64-m16,pool50,fde-r8k4p0-rs20
CE_VID=(--cache-dir data/index/vidore_v3/$CE/image/mv_subset_finance_fr --cache-dir data/index/vidore_v3/$CE/image/mv_subset_finance_en --cache-dir data/index/vidore_v3/$CE/image/mv_subset_computer_science --cache-dir data/index/vidore_v3/$CE/image/mv_subset_hr --cache-dir data/index/vidore_v3/$CE/image/mv_subset_energy --cache-dir data/index/vidore_v3/$CE/image/mv_subset_industrial --cache-dir data/index/vidore_v3/$CE/image/mv_subset_pharmaceuticals --cache-dir data/index/vidore_v3/$CE/image/mv_subset_physics)
CN_VID=(--cache-dir data/index/vidore_v3/$CN/image/mv_pooled_all)

# 19k full corpus, all EN queries (point tag: all)
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -u scripts/r1_grid.py --transform-workers 12 \
  --model $CE --dataset vidore_v3 --point all --fit-tag vidore19000s0-colembed \
  --device cuda --only $CE_ONLY "${CE_VID[@]}"
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -u scripts/r1_grid.py --transform-workers 12 \
  --model $CN --dataset vidore_v3 --point all --fit-tag vidore19000s0-colnomic \
  --device cuda --only $CN_ONLY "${CN_VID[@]}"

# extended points, all EN queries (full 19252-page vidore block + distractors)
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -u scripts/r1_ext_point.py --transform-workers 12 \
  --model $CE --fit-tag vidore19000s0-colembed --dist-dataset mmdocir \
  --ladder-point all --point-label wide40k --device cuda --only $CE_ONLY
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -u scripts/r1_ext_point.py --transform-workers 12 \
  --model $CN --fit-tag vidore19000s0-colnomic --dist-dataset mmdocir \
  --ladder-point all --point-label wide40k --device cuda --only $CN_ONLY \
  --cache-dir data/index/vidore_v3/$CN/image/mv_pooled_all \
  --cache-dir data/index/mmdocir/$CN/image/mv_pooled_all
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -u scripts/r1_ext_point.py --transform-workers 12 \
  --model $CN --fit-tag vidore19000s0-colnomic --dist-dataset r1_distractors \
  --ladder-point all --point-label wide150k --device cuda --only $CN_ONLY \
  --cache-dir data/index/vidore_v3/$CN/image/mv_pooled_all \
  --cache-dir data/index/r1_distractors/$CN/image/mv_pooled_all
echo "R1 WIDE QUERIES DONE"
