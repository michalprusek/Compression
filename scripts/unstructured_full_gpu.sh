#!/bin/bash
# Full-corpus unstructured extraction, one per GPU. Resumes (skips finance_en already done).
# Usage: unstructured_full_gpu.sh <gpu> <shard> <n_shards>
set -uo pipefail
GPU=$1; SHARD=$2; N=$3
cd /data/prusek/compression-bench
export HF_HOME=/data/prusek/compression-bench/data/hf_cache
export CUDA_VISIBLE_DEVICES=$GPU
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset BENCH_SUBSETS
UNST=/data/prusek/venvs/unstructured/bin/bench

echo "[$(date +%T)] GPU$GPU: unstructured FULL corpus shard $SHARD"
$UNST prepare-ocr --dataset vidore_v3 --page-num-base 0 --shard $SHARD --n-shards $N --engine unstructured \
  && echo "UFULL-S$SHARD-OK"
echo "UFULL-G$SHARD-FINISHED"
