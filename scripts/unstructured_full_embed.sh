#!/bin/bash
# Waits for both unstructured full-corpus shards, deletes the stale finance_en-only index,
# then embeds + retrieves unstructured on the full corpus (official subset protocol).
set -uo pipefail
cd /data/prusek/compression-bench
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0
unset BENCH_SUBSETS
PROMPT="Find a screenshot that is relevant to the user's question."

echo "[$(date +%T)] waiting for both unstructured full shards..."
while true; do
  grep -q "UFULL-G0-FINISHED" data/logs/ufull0.log 2>/dev/null && \
  grep -q "UFULL-G1-FINISHED" data/logs/ufull1.log 2>/dev/null && break
  sleep 120
done
echo "[$(date +%T)] extraction done, embedding full corpus"
rm -rf data/index/vidore_v3/qwen3-vl-embedding-8b/text-unstructured
bench run --model qwen3-vl-embedding-8b --dataset vidore_v3 --arm text-unstructured \
  --scope subset --query-instruction "$PROMPT" --tag mtebprompt \
  && echo "UFULL-EMBED-OK"
echo "UFULL-ALL-DONE"
