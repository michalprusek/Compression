#!/bin/bash
# Waits for both extraction GPU drivers to finish, then embeds the remaining configs.
# docling-fast + mineru-vlm on the full corpus; unstructured restricted to finance_en.
set -uo pipefail
cd /data/prusek/SUJBOT_benchmarks
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0
PROMPT="Find a screenshot that is relevant to the user's question."

echo "[$(date +%T)] waiting for both GPU extraction drivers..."
while true; do
  grep -q "GPU0B-FINISHED" data/logs/pc0b.log 2>/dev/null && \
  grep -q "GPU1B-FINISHED" data/logs/pc1b.log 2>/dev/null && break
  sleep 60
done
echo "[$(date +%T)] extractions done, embedding"

run() {  # $1 variant ; $2 optional BENCH_SUBSETS
  echo "[$(date +%T)] embedding text-$1 ${2:+(subset $2)}"
  BENCH_SUBSETS="${2:-}" bench run --model qwen3-vl-embedding-8b --dataset vidore_v3 \
    --arm "text-$1" --scope subset --query-instruction "$PROMPT" --tag mtebprompt \
    && echo "EMBED-$1-OK"
}

run docling-fast
run mineru-vlm
run unstructured finance_en
echo "PARSER-EMBED-ALL-DONE"
