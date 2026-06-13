#!/bin/bash
# Waits for each parser config's extraction to complete (both shard OK markers),
# then embeds + retrieves it. Runs one embedding at a time on GPU0 to avoid OOM.
set -uo pipefail
cd /data/prusek/SUJBOT_benchmarks
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0
PROMPT="Find a screenshot that is relevant to the user's question."
PC0=data/logs/pc0.log
PC1=data/logs/pc1.log

wait_marker() {  # $1 = marker substring (without shard prefix)
  while true; do
    grep -q "PC0-$1" "$PC0" 2>/dev/null && grep -q "PC1-$1" "$PC1" 2>/dev/null && break
    sleep 60
  done
}

embed() {  # $1 = variant
  echo "[$(date +%T)] embedding text-$1"
  bench run --model qwen3-vl-embedding-8b --dataset vidore_v3 --arm "text-$1" \
    --scope subset --query-instruction "$PROMPT" --tag mtebprompt \
    && echo "EMBED-$1-OK"
}

wait_marker "DOCLING-FAST-OK";  embed docling-fast
wait_marker "MINERU-VLM-OK";    embed mineru-vlm
wait_marker "UNSTRUCTURED-OK";  embed unstructured
echo "PARSER-EMBED-ALL-DONE"
