#!/bin/bash
# R1 phase 2 driver: ColNomic (single pooled cache) on the ViDoRe scale ladder — queries dump, per-point fits,
# per-point grid sweeps. Reuses the per-subset mv caches (verified page-identical to the
# pooled corpus order when concatenated in corpus block order below).
set -euo pipefail
cd /data/prusek/SUJBOT_benchmarks
export PYTHONPATH=src:scripts

MODEL=colnomic-multimodal-7b
CACHE_ARGS=(--cache-dir data/index/vidore_v3/$MODEL/image/mv_pooled_all)

# 1. queries dump (GPU; skip if exists)
QNPZ=data/index/vidore_v3/$MODEL/_queries_english.npz
if [ ! -f "$QNPZ" ]; then
  CUDA_VISIBLE_DEVICES=1 /data/prusek/venvs/colnomic/bin/python scripts/r1_dump_queries.py \
    --model $MODEL --dataset vidore_v3 --languages english
fi

# 2. fits per ladder point (CPU) + 3. grid sweep per point (GPU), interleaved
run_point () {
  local size=$1 seed=$2
  local tag="vidore${size}${seed}-colnomic"
  if [ ! -f "data/index/_r1_fits/${tag}/pqpca32_m8.npz" ]; then
    .venv/bin/python scripts/r1_fit.py "${CACHE_ARGS[@]}" \
      --dataset vidore_v3 --pages-json data/index/vidore_v3/_r1_ladder.json \
      --point "$size" --seed "$seed" --fit-tag "$tag" \
      --pca-dims 64 32 16 --pq "64:32,16" "32:8"
  fi
  CUDA_VISIBLE_DEVICES=1 .venv/bin/python -u scripts/r1_grid.py --transform-workers 16 \
    --model $MODEL --dataset vidore_v3 --point "$size" --seed "$seed" \
    --fit-tag "$tag" --device cuda --queries-npz "$QNPZ" "${CACHE_ARGS[@]}"
}

run_point 500 s0;  run_point 500 s1;  run_point 500 s2
run_point 2000 s0; run_point 2000 s1; run_point 2000 s2
run_point 8000 s0;  run_point 8000 s1;  run_point 8000 s2
run_point 19000 s0; run_point 19000 s1; run_point 19000 s2

# 4. fit-transfer ablation (RQ5a): foreign fits on the 19k point
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -u scripts/r1_grid.py --transform-workers 16 \
  --model $MODEL --dataset vidore_v3 --point 19000 --seed s0 \
  --fit-tag sujb-colnomic --device cuda --queries-npz "$QNPZ" "${CACHE_ARGS[@]}" \
  --only pca64,pca32,pca16,pcapq64m32,pcapq64m16,pcapq32m8 --tag-suffix ft-sujb
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -u scripts/r1_grid.py --transform-workers 16 \
  --model $MODEL --dataset vidore_v3 --point 19000 --seed s0 \
  --fit-tag vidore500s0-colnomic --device cuda --queries-npz "$QNPZ" "${CACHE_ARGS[@]}" \
  --only pca64,pca32,pca16,pcapq64m32,pcapq64m16,pcapq32m8 --tag-suffix ft-vid500
echo "R1 VIDORE COLEMBED PHASE DONE"
