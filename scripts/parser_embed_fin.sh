#!/bin/bash
# Waits for both finance_en extraction drivers, then embeds the configs that need it,
# all restricted to finance_en. docling-accurate / mineru-hybrid / text-provided already
# have finance_en per-subset numbers from their full-corpus runs (read at report time).
set -uo pipefail
cd /data/prusek/SUJBOT_benchmarks
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0
export BENCH_SUBSETS=finance_en
PROMPT="Find a screenshot that is relevant to the user's question."

echo "[$(date +%T)] waiting for both finance_en extraction drivers..."
while true; do
  grep -q "FIN-G0-FINISHED" data/logs/fing0.log 2>/dev/null && \
  grep -q "FIN-G1-FINISHED" data/logs/fing1.log 2>/dev/null && break
  sleep 60
done
echo "[$(date +%T)] extractions done, embedding (finance_en)"

for v in docling-fast mineru-vlm unstructured; do
  echo "[$(date +%T)] embedding text-$v (finance_en)"
  bench run --model qwen3-vl-embedding-8b --dataset vidore_v3 --arm "text-$v" \
    --scope subset --query-instruction "$PROMPT" --tag finen \
    && echo "FINEMBED-$v-OK"
done
echo "FIN-PARSER-EMBED-DONE"
