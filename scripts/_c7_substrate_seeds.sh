#!/bin/bash
# C7: close the two remaining measurable weaknesses, once a GPU frees.
#
# (2) THE int8 SUBSTRATE ON THE FLAGSHIP ENCODER. ColEmbed fails the fp16 parity check
#     (Spearman 0.95 against a 0.999 bar) and is the encoder carrying the headline results: the
#     certified 8x binarization, the 124x stack and the truncation manipulation. The paper scopes
#     this in eight places, but scoping is not fixing, and a reviewer will note that the strongest
#     claims rest on a substrate that failed the paper's own check.
#
#     Deliberately NOT a full re-run of ColEmbed's grid on fp16. What the limitation actually
#     needs is evidence that the CERTIFICATE TRANSFERS, so this re-embeds ViDoRe at full
#     precision and re-certifies only the recipes the paper leads on. If the deficits agree, the
#     caveat becomes "verified to transfer" instead of "plausible but not certified"; if they
#     disagree, that is a finding and the paper must say so. Either way it is decisive, and it
#     costs one embed pass rather than the whole frontier.
#
#     The fp16 cache goes to a SEPARATE model name so the existing int8 results stay intact and
#     the two substrates can be compared directly rather than one overwriting the other.
#
# (3) SINGLE-SEED LADDER POINTS. Everything past 19k runs on one distractor draw, which is why
#     the drift ceilings come out at 1.9-3.7 nDCG points against a 1-point margin. That gap is
#     currently handled by admitting it. Two more seeds at 40k, 75k and 150k shrink the slope
#     variance, and if the ceiling drops below the margin the contradiction turns into a
#     confirmed result instead of a caveat.
#
# Waits for a genuinely idle GPU (no resident compute process), so it queues behind C6 without
# contending. Never uses pkill -f, and assigns env inline rather than exporting it.
set -u
cd /data/prusek/compression-bench
E="HF_HOME=/data/prusek/compression-bench/data/hf_cache PYTHONPATH=src:scripts"
VENV=.venv/bin/python
CE=nemotron-colembed-v2-8b
CN=colnomic-multimodal-7b
MIN_FREE_MIB=30000

log() { echo "$(date '+%m-%d %H:%M:%S') $*"; }

pick_gpu() {
  local busy
  busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | tr -d ' ')
  nvidia-smi --query-gpu=index,uuid,memory.total,memory.used --format=csv,noheader,nounits 2>/dev/null |
  while IFS=, read -r idx uuid total used; do
    idx=$(echo "$idx"|tr -d ' '); uuid=$(echo "$uuid"|tr -d ' ')
    total=$(echo "$total"|tr -d ' '); used=$(echo "$used"|tr -d ' ')
    [ -z "${total:-}" ] && continue
    echo "$busy" | grep -qF "$uuid" && continue
    [ $((total-used)) -ge "$MIN_FREE_MIB" ] && { echo "$idx"; return 0; }
  done
}
acquire() { local c; while :; do c=$(pick_gpu|head -1); [ -n "${c:-}" ] && { GPU="$c"; log "acquired GPU $GPU"; return 0; }; log "waiting for a free GPU"; sleep 300; done; }

acquire

# ---------------------------------------------------------------- (2) fp16 substrate transfer
# ColEmbed's ViDoRe cache is per-subset (mv_subset_*), so the fp16 copy will be too; the grid
# call below therefore passes every subset dir explicitly, in CORPUS BLOCK ORDER. That order is
# load-bearing: CorpusCache indexes positionally with no doc ids, and an alphabetical glob
# silently returns the wrong document for every page whose block moved.
FP16=${CE}-fp16
ORDER=(finance_fr finance_en computer_science hr energy industrial pharmaceuticals physics)

if [ ! -f configs/models/${FP16}.yaml ]; then
  sed "s/^name: .*/name: ${FP16}/" configs/models/${CE}.yaml > configs/models/${FP16}.yaml
  log "wrote configs/models/${FP16}.yaml"
fi

log "=== (2) embedding ViDoRe with ColEmbed at FULL PRECISION"
env CUDA_VISIBLE_DEVICES=$GPU $E BENCH_STORE_FP16=1 $VENV -u scripts/r1_embed_corpus.py \
  --model "$FP16" --dataset vidore_v3 || log "!! FAILED fp16 embed"
env CUDA_VISIBLE_DEVICES=$GPU $E BENCH_STORE_FP16=1 $VENV -u scripts/r1_dump_queries.py \
  --model "$FP16" --dataset vidore_v3 --languages english || log "!! FAILED fp16 qdump"

CE_CACHE=()
for s in "${ORDER[@]}"; do
  d=data/index/vidore_v3/$FP16/image/mv_subset_$s
  [ -d "$d" ] && CE_CACHE+=(--cache-dir "$d")
done
[ ${#CE_CACHE[@]} -eq 0 ] && CE_CACHE=(--cache-dir data/index/vidore_v3/$FP16/image/mv_pooled_all)

log "=== (2) re-certifying the headline recipes on fp16"
env CUDA_VISIBLE_DEVICES=$GPU $E $VENV -u scripts/r1_grid.py --transform-workers 8 \
  --model "$FP16" --dataset vidore_v3 --point all --seed s0 \
  --fit-tag vidore19000s0-colembed --device cuda \
  --only full,bin,pcapq256m64,stack-pool50-pca256-m64 \
  --queries-npz "data/index/vidore_v3/$FP16/_queries_english.npz" \
  "${CE_CACHE[@]}" || log "!! FAILED fp16 grid"

# ------------------------------------------------------- (3) extra seeds at the large ladder points
# ColNomic is the only encoder with the full ladder, so it is where the slope estimate lives.
log "=== (3) extra distractor draws at 40k / 75k / 150k"
for PT in 39600 75000 150000; do
  for SEED in s1 s2; do
    log "ladder $PT $SEED"
    env CUDA_VISIBLE_DEVICES=$GPU $E $VENV -u scripts/r1_grid.py --transform-workers 8 \
      --model "$CN" --dataset vidore_v3 --point "$PT" --seed "$SEED" \
      --fit-tag vidore19000s0-colnomic --device cuda \
      --only full,pool50,bin,eq3,eq1,pcapq64m16 \
      --queries-npz "data/index/vidore_v3/$CN/_queries_english.npz" \
      || log "!! FAILED ladder $PT $SEED"
  done
done

log "=== rebuilding certificates and frontier"
env $E $VENV -u scripts/r1_cert_tests.py || log "!! FAILED cert tests"
env $E $VENV -u scripts/r1_frontier.py  || log "!! FAILED frontier"

log "=== C7_DONE"
