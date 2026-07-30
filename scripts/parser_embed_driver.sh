#!/bin/bash
# Waits for ALL parser extractions to finish (both shards PC-FINISHED), then embeds +
# retrieves each remaining config sequentially on GPU0. No concurrency with extraction
# (mineru-vlm's vLLM is too memory-hungry to coexist with the Qwen embedder).
set -uo pipefail
cd /data/prusek/compression-bench
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0
PROMPT="Find a screenshot that is relevant to the user's question."

echo "[$(date +%T)] waiting for both extraction shards to finish..."
while true; do
  grep -q "PC0-FINISHED" data/logs/pc0.log 2>/dev/null && \
  grep -q "PC1-FINISHED" data/logs/pc1.log 2>/dev/null && break
  sleep 60
done
echo "[$(date +%T)] extractions done, embedding sequentially"

for v in docling-fast mineru-vlm unstructured; do
  echo "[$(date +%T)] embedding text-$v"
  bench run --model qwen3-vl-embedding-8b --dataset vidore_v3 --arm "text-$v" \
    --scope subset --query-instruction "$PROMPT" --tag mtebprompt \
    && echo "EMBED-$v-OK"
done
echo "PARSER-EMBED-ALL-DONE"
