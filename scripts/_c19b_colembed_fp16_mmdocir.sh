#!/bin/bash
# C19b: close the substrate hole on ColEmbed's MMDocIR cells.
#
# The paper's most self-admitted weakness. ColEmbed is the only encoder that fails the
# pre-registered int8-vs-fp16 Spearman bar (0.955 mean against a 0.999 requirement), so Sec. 3
# scopes ITS certificates to the int8 substrate. On ViDoRe at 19k that scope is already
# unnecessary and the ledger says so: nemotron-colembed-v2-8b-fp16 scores 8x binarization at
# -0.0007 against int8's -0.0009, both certified, and the two recipes int8 refuses are refused
# at full precision too. MMDocIR has no fp16 twin, so its cells stay scoped for no reason
# other than that nobody embedded them.
#
# This embeds that twin and scores the same four methods, which is all the comparison needs:
# the certified one (bin) and the two refused ones, plus their shared uncompressed reference.
#
# Cost: 20,395 pages x 1.88 MB/page fp16 = ~78 GB and one 8B forward pass over the corpus.
# The int8 cache is NOT re-derived from it. The existing int8 MMDocIR cache is what Table 2's
# MMDocIR column already rests on, and overwriting it would silently move published numbers;
# a deficit is measured within one substrate anyway, so the fp16 lane scores against its own
# fp16 uncompressed reference and the two lanes stay independent.
set -u
cd /data/prusek/SUJBOT_benchmarks
source scripts/_c19_gpu_gate.sh
export HF_HOME=/data/prusek/SUJBOT_benchmarks/data/hf_cache
export BENCH_DATA_ROOT=/data/prusek/SUJBOT_benchmarks/data
export PYTHONPATH=src:scripts
export TOKENIZERS_PARALLELISM=false
# The 8B checkpoint's remote code predates the transformers-5 dependency, so it runs in the
# venv that has flash-attn -- the same one every published ColEmbed number came from.
PY=/data/prusek/venvs/nemoret/bin/python
M=nemotron-colembed-v2-8b
MF=data/index/mmdocir/$M-fp16/image/mv_pooled_all
MQ=data/index/mmdocir/$M/_queries_english.npz
log () { echo "$(date '+%m-%d %H:%M:%S') [B] $*"; }
echo $$ > data/logs/c19b.pid
MN=160   # 20395 pages / chunk 128

need () {
  local d=$1 n=$2 have tmp
  while :; do
    have=$(ls "$d"/mv_*.npz 2>/dev/null | grep -cv '\.tmp\.npz$')
    tmp=$(ls "$d"/*.tmp.npz 2>/dev/null | wc -l)
    [ "$have" -ge "$n" ] && [ "$tmp" -eq 0 ] && { log "$d complete ($have/$n)"; return 0; }
    log "waiting for $d ($have/$n chunks, $tmp mid-write)"; sleep 120
  done
}

GATE_GPU=${GPU:-1}
wait_for_gpus
export CUDA_VISIBLE_DEVICES=${GPU:-1}

log "=== MMDocIR: embed ColEmbed at full precision (BENCH_STORE_FP16=1)"
BENCH_STORE_FP16=1 $PY -u scripts/r1_embed_corpus.py \
  --model $M-fp16 --dataset mmdocir || exit 1
need "$MF" $MN

# Reuse the base model's query dump: same weights, so the queries are identical and reusing
# them removes query-side noise from the substrate comparison, which is the point of it.
log "=== MMDocIR: score the fp16 twin on the same queries as the int8 lane"
$PY -u scripts/r1_grid.py --transform-workers 12 --model $M-fp16 --dataset mmdocir \
  --point all --seed s0 --fit-tag mmdocir-colembed --device cuda \
  --only full,bin,pcapq256m64,stack-pool50-pca256-m64 \
  --queries-npz "$MQ" --cache-dir "$MF" || exit 1

log "=== C19B_DONE"
