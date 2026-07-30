#!/bin/bash
# GPU1: unstructured finance_en shard 1 (GPU1 is free now).
set -uo pipefail
cd /data/prusek/compression-bench
export HF_HOME=/data/prusek/compression-bench/data/hf_cache
export CUDA_VISIBLE_DEVICES=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export BENCH_SUBSETS=finance_en
UNST=/data/prusek/venvs/unstructured/bin/bench

echo "[$(date +%T)] GPU1: unstructured finance_en shard 1"
$UNST prepare-ocr --dataset vidore_v3 --page-num-base 0 --shard 1 --n-shards 2 --engine unstructured \
  && echo "UNST-S1-DONE"
echo "GPU1B-FINISHED"
