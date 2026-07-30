#!/bin/bash
# C2: wait for the re-rendered GovDocs1 distractor pool to cover the manifest, then embed it
# with both remaining encoders (one per GPU).
#
# Waits on MISSING==0, not on a file count. The re-render overshoots the original manifest --
# the first build stopped mid-zip once it hit its page target, ours finishes the zip -- so the
# pages directory can hold MORE files than the manifest while manifest pages are still being
# rendered. Extra files are harmless: the corpus is whatever corpus.parquet lists and nothing
# reads unreferenced PNGs. A count-based wait fired early here and the verify step correctly
# refused to embed a mismatched pool.
#
# Never waits on a process pattern: a pgrep -f wait would also match this script and deadlock.
set -u
cd /data/prusek/compression-bench
export HF_HOME=/data/prusek/compression-bench/data/hf_cache
export HF_HUB_OFFLINE=1
export PYTHONPATH=src:scripts

while :; do
  MISSING=$(.venv/bin/python scripts/_c2_missing.py)
  echo "$(date +%H:%M:%S) missing ${MISSING} manifest pages"
  [ "${MISSING}" = "0" ] && break
  sleep 120
done

echo "=== manifest complete; embedding distractors (ColQwen GPU0, ColEmbed GPU1)"
CUDA_VISIBLE_DEVICES=0 nohup /data/prusek/venvs/colnomic/bin/python -u scripts/r1_embed_corpus.py \
  --model colqwen25-3b --dataset r1_distractors > data/logs/dist_embed_colqwen.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 nohup .venv/bin/python -u scripts/r1_embed_corpus.py \
  --model nemotron-colembed-v2-8b --dataset r1_distractors > data/logs/dist_embed_colembed.log 2>&1 &
wait
echo "=== C2_EMBED_DONE"
