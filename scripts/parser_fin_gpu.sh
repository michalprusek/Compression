#!/bin/bash
# Finance_en parser comparison driver, one per GPU.
# Usage: parser_fin_gpu.sh <gpu> <shard> <n_shards>
# Resumes unstructured finance_en, then mineru-vlm finance_en (both subset-restricted).
set -uo pipefail
GPU=$1; SHARD=$2; N=$3
cd /data/prusek/compression-bench
export HF_HOME=/data/prusek/compression-bench/data/hf_cache
export CUDA_VISIBLE_DEVICES=$GPU
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MINERU_MODEL_SOURCE=huggingface
export BENCH_SUBSETS=finance_en
MAIN=/data/prusek/compression-bench/.venv/bin/bench
UNST=/data/prusek/venvs/unstructured/bin/bench
P="--dataset vidore_v3 --page-num-base 0 --shard $SHARD --n-shards $N"

echo "[$(date +%T)] G$SHARD: unstructured finance_en (resume)"
$UNST prepare-ocr $P --engine unstructured && echo "FIN-UNST-S$SHARD-OK"
echo "[$(date +%T)] G$SHARD: mineru-vlm finance_en"
$MAIN prepare-ocr $P --engine mineru-vlm && echo "FIN-MINERUVLM-S$SHARD-OK"
echo "FIN-G$SHARD-FINISHED"
