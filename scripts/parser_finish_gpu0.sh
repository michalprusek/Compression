#!/bin/bash
# GPU0: finish mineru-vlm shard 0 (resumable), then unstructured finance_en shard 0.
set -uo pipefail
cd /data/prusek/SUJBOT_benchmarks
export HF_HOME=/data/prusek/SUJBOT_benchmarks/data/hf_cache
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MINERU_MODEL_SOURCE=huggingface
export BENCH_SUBSETS=finance_en
MAIN=/data/prusek/SUJBOT_benchmarks/.venv/bin/bench
UNST=/data/prusek/venvs/unstructured/bin/bench

echo "[$(date +%T)] GPU0: finishing mineru-vlm shard 0"
$MAIN prepare-ocr --dataset vidore_v3 --page-num-base 0 --shard 0 --n-shards 2 --engine mineru-vlm \
  && echo "MINERU-VLM-S0-DONE"
echo "[$(date +%T)] GPU0: unstructured finance_en shard 0"
$UNST prepare-ocr --dataset vidore_v3 --page-num-base 0 --shard 0 --n-shards 2 --engine unstructured \
  && echo "UNST-S0-DONE"
echo "GPU0B-FINISHED"
