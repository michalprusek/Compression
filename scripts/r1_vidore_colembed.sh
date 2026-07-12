#!/bin/bash
# R1 phase 2 driver: ColEmbed on the ViDoRe scale ladder — queries dump, per-point fits,
# per-point grid sweeps. Reuses the per-subset mv caches (verified page-identical to the
# pooled corpus order when concatenated in corpus block order below).
set -euo pipefail
cd /data/prusek/SUJBOT_benchmarks
export PYTHONPATH=src:scripts

MODEL=nemotron-colembed-v2-8b
CACHE_BASE=data/index/vidore_v3/$MODEL/image/mv_subset_
ORDER=(finance_fr finance_en computer_science hr energy industrial pharmaceuticals physics)
CACHE_ARGS=()
for s in "${ORDER[@]}"; do CACHE_ARGS+=(--cache-dir "${CACHE_BASE}${s}"); done

# 1. queries dump (GPU; skip if exists)
QNPZ=data/index/vidore_v3/$MODEL/_queries_english.npz
if [ ! -f "$QNPZ" ]; then
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/r1_dump_queries.py \
    --model $MODEL --dataset vidore_v3 --languages english
fi

# 2. fits per ladder point (CPU) + 3. grid sweep per point (GPU), interleaved
run_point () {
  local size=$1 seed=$2
  local tag="vidore${size}${seed}-colembed"
  if [ ! -f "data/index/_r1_fits/${tag}/pqpca128_m32.npz" ]; then
    .venv/bin/python scripts/r1_fit.py "${CACHE_ARGS[@]}" \
      --dataset vidore_v3 --pages-json data/index/vidore_v3/_r1_ladder.json \
      --point "$size" --seed "$seed" --fit-tag "$tag" \
      --pca-dims 512 256 128 --pq "256:128,64" "128:32"
  fi
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u scripts/r1_grid.py --transform-workers 16 \
    --model $MODEL --dataset vidore_v3 --point "$size" --seed "$seed" \
    --fit-tag "$tag" --device cuda --queries-npz "$QNPZ" "${CACHE_ARGS[@]}"
}

run_point 500 s0;  run_point 500 s1;  run_point 500 s2
run_point 2000 s0; run_point 2000 s1; run_point 2000 s2
run_point 8000 s0;  run_point 8000 s1;  run_point 8000 s2
run_point 19000 s0; run_point 19000 s1; run_point 19000 s2

# 4. fit-transfer ablation (RQ5a): foreign fits on the 19k point
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u scripts/r1_grid.py --transform-workers 16 \
  --model $MODEL --dataset vidore_v3 --point 19000 --seed s0 \
  --fit-tag sujb-colembed --device cuda --queries-npz "$QNPZ" "${CACHE_ARGS[@]}" \
  --only pca512,pca256,pca128,pcapq256m128,pcapq256m64,pcapq128m32 --tag-suffix ft-sujb
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u scripts/r1_grid.py --transform-workers 16 \
  --model $MODEL --dataset vidore_v3 --point 19000 --seed s0 \
  --fit-tag vidore500s0-colembed --device cuda --queries-npz "$QNPZ" "${CACHE_ARGS[@]}" \
  --only pca512,pca256,pca128,pcapq256m128,pcapq256m64,pcapq128m32 --tag-suffix ft-vid500
echo "R1 VIDORE COLEMBED PHASE DONE"
