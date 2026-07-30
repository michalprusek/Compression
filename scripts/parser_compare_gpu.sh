#!/bin/bash
# Parser-comparison extraction driver. One instance per GPU (shard).
# Usage: parser_compare_gpu.sh <gpu_id> <shard> <n_shards>
set -uo pipefail
GPU=$1; SHARD=$2; N=$3
cd /data/prusek/compression-bench
export HF_HOME=/data/prusek/compression-bench/data/hf_cache
export CUDA_VISIBLE_DEVICES=$GPU
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MINERU_MODEL_SOURCE=huggingface
MAIN=/data/prusek/compression-bench/.venv/bin/bench
UNST=/data/prusek/venvs/unstructured/bin/bench
P="--dataset vidore_v3 --page-num-base 0 --shard $SHARD --n-shards $N"

echo "[$(date +%T)] PC$SHARD: docling-accurate"
$MAIN prepare-ocr $P --engine docling-accurate && echo "PC$SHARD-DOCLING-ACC-OK"
echo "[$(date +%T)] PC$SHARD: docling-fast"
$MAIN prepare-ocr $P --engine docling-fast && echo "PC$SHARD-DOCLING-FAST-OK"
echo "[$(date +%T)] PC$SHARD: mineru-vlm"
$MAIN prepare-ocr $P --engine mineru-vlm && echo "PC$SHARD-MINERU-VLM-OK"
echo "[$(date +%T)] PC$SHARD: unstructured"
$UNST prepare-ocr $P --engine unstructured && echo "PC$SHARD-UNSTRUCTURED-OK"
echo "PC$SHARD-FINISHED"
