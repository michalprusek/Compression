#!/bin/bash
# C4: everything that strengthens the paper and needs a GPU, run autonomously in value order as
# the distractor-embedding jobs release their devices.
#
# Ordering rationale. The two limitations a reviewer can still land are (a) the 150k end of the
# sweep is one encoder's result, and (b) three checkpoints from two model families. (a) is
# unblocked the moment the distractor embeddings finish and costs only scoring; (b) needs a whole
# corpus embedded with a new checkpoint. So (a) runs first even though (b) is the bigger claim,
# because (a) converts an admitted limitation into a result for a fraction of the compute.
#
# Every stage is resumable: r1_grid.py skips existing run dirs, so a re-launch after a crash
# costs nothing and re-running this script is safe.
#
# Waits on the C2_EMBED_DONE marker, never on a pgrep -f pattern — that would match this script
# and deadlock (documented in _c2_chain.sh; hit twice in this session).
set -u
cd /data/prusek/SUJBOT_benchmarks
export HF_HOME=/data/prusek/SUJBOT_benchmarks/data/hf_cache
export PYTHONPATH=src:scripts
# Deliberately NOT HF_HUB_OFFLINE=1. The box has internet, and the ColQwen/ColPali processors
# resolve their tokenizer through AutoConfig at load time, which the offline flag turns into
# "OSError: We couldn't connect to huggingface.co ... couldn't find them in the cached files"
# even though the model weights are cached. That is what killed `r1_dump_queries.py
# --model colpali-v1.3` here on 07-27 (6 s after start). It was harmless only because a correct
# ColPali query dump from 07-26 already sat on disk and the certification stages reused it
# (re-verified 07-27: the fresh dump is byte-identical), but the next new checkpoint would have
# had no such fallback and would have run against nothing.

# Store FULL-PRECISION vectors for every embedding this chain creates (user instruction
# 2026-07-26): the cache then holds the encoder's own output, so any quantizer can be applied
# afterwards instead of being baked in at embedding time. bench.retrieval.late_interaction
# writes fp16 values with a unit scale, which loads through the existing (codes, scale) reader
# path unchanged, so fp16 and legacy int8 caches interoperate.
#
# Cost is 1.98x on disk (2*d bytes/token vs int8's d+2) and nothing in GPU time.
#
# Substrate note for the d128 control: ColEmbed's EXISTING ViDoRe cache is int8, so d128's
# reference is fp16 while ColEmbed-4096's is int8. That is sound because every deficit in this
# study is measured against the SAME model's own uncompressed index -- the contrast being
# tested is compressibility, not absolute score -- and it makes d128 the cleaner of the two,
# since it carries no int8 scoping. Do not compare their absolute nDCG across substrates.
export BENCH_STORE_FP16=1
VENV=.venv/bin/python
CQVENV=/data/prusek/venvs/colnomic/bin/python

log() { echo "$(date '+%m-%d %H:%M:%S') $*"; }

# ---- GPU acquisition -------------------------------------------------------------------------
# The two embedding jobs do NOT sit on the GPU you would guess: ColQwen holds GPU0 (until ~08:00
# next day) and ColEmbed holds GPU1 (frees ~18:00). A hardcoded CUDA_VISIBLE_DEVICES=$GPU would
# therefore pile every stage below onto the device that stays busy longest, contending with
# ColQwen for 14 hours and risking OOM. So we acquire a device dynamically instead.
#
# The gate is "no resident compute process", not utilization: r1_embed_corpus alternates GPU
# forward passes with CPU-side int8 quantization and disk writes, so nvidia-smi reports 0% during
# every write phase (observed returning [81, 0] while both GPUs were genuinely busy).
#
# This also serialises us against the C3 latency chain without any explicit handshake: C3 grabs
# the freed device first and holds it for a few minutes, during which pick_gpu sees it occupied
# and waits. C3's measurements are meaningless on a contended device, so yielding is correct.
MIN_FREE_MIB=30000
pick_gpu() {
  local busy
  busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | tr -d ' ')
  nvidia-smi --query-gpu=index,uuid,memory.total,memory.used \
             --format=csv,noheader,nounits 2>/dev/null |
  while IFS=, read -r idx uuid total used; do
    idx=$(echo "$idx" | tr -d ' '); uuid=$(echo "$uuid" | tr -d ' ')
    total=$(echo "$total" | tr -d ' '); used=$(echo "$used" | tr -d ' ')
    [ -z "${total:-}" ] && continue
    echo "$busy" | grep -qF "$uuid" && continue
    [ $((total - used)) -ge "$MIN_FREE_MIB" ] && { echo "$idx"; return 0; }
  done
}
acquire_gpu() {  # sets $GPU
  local c
  while :; do
    c=$(pick_gpu | head -1)
    [ -n "${c:-}" ] && { GPU="$c"; log "acquired GPU ${GPU}"; return 0; }
    log "no free GPU yet (waiting for C3 latency chain and/or the other embed job)"
    sleep 300
  done
}


# ---------------------------------------------------------------- stage 0: per-model gating
# The two distractor jobs finish about 14 hours apart (ColEmbed ~18:00, ColQwen ~08:00 next day).
# Waiting on the shared C2_EMBED_DONE marker would idle a free GPU for that whole gap, so each
# ladder waits only on ITS OWN encoder's embeddings. ColEmbed's work -- its ladder extension, the
# d128 truncation control and ColPali -- can all start as soon as ColEmbed clears, which is most
# of the value.
#
# Detection is by the log's chunk counter, deliberately NOT by pgrep: this script's own stage 1b
# runs "r1_embed_corpus.py --model nemotron-colembed-v2-8b-d128", whose command line CONTAINS
# "r1_embed_corpus.py --model nemotron-colembed-v2-8b" as a prefix, so a process-pattern wait
# would match itself and deadlock -- the same trap as _c2_chain.sh, one level subtler.
wait_embed() {  # wait_embed <logfile> <total-chunks> <label>
  local log_f="$1" total="$2" label="$3" cur
  while :; do
    cur=$(grep -o "chunk [0-9]*/" "data/logs/${log_f}" 2>/dev/null | tail -1 | tr -dc 0-9)
    # Chunk indices are 0-based: the log's last line for a 1024-chunk job is "chunk 1023/1024"
    # (chunk N covers pages N*chunk_size..., verified: "chunk 182/1024 (23296-23424)" = 182*128).
    # So a >= total test NEVER fires and the chain waits forever. Gate on total-1.
    if [ -n "${cur:-}" ] && [ "$cur" -ge "$((total - 1))" ]; then
      log "${label} embeddings complete (${cur}/${total})"; sleep 120; return 0
    fi
    log "waiting for ${label} embeddings (${cur:-?}/${total})"
    sleep 600
  done
}

wait_embed dist_embed_colembed.log 1024 ColEmbed
acquire_gpu

log "=== node state"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv

# ------------------------------------------------- stage 1: extend the ladders to the full sweep
# Kills limitation (a): "only ColNomic runs past 40k, so the 150k end is one encoder's result."
#
# Three things the first version of this stage got wrong, all now fixed:
#  1. Points beyond the base corpus are NOT r1_grid.py --point <n>. They are r1_ext_point.py,
#     which unions the whole ViDoRe block with a distractor dataset and labels the result
#     wide40k / wide150k -- the labels the certification table's rows actually use.
#  2. ColEmbed's ViDoRe cache is per-subset mv_subset_* with NO mv_pooled_all, so every call
#     must pass all eight subset dirs explicitly. Omitting them fails with
#     "FileNotFoundError: no mv_*.npz in .../mv_pooled_all".
#  3. Fit tags carry the model suffix: vidore19000s0-colembed, not vidore19000s0.
CE=nemotron-colembed-v2-8b
CN=colnomic-multimodal-7b
CQ=colqwen25-3b
CE_SUBSETS=(finance_fr finance_en computer_science hr energy industrial pharmaceuticals physics)
CE_CACHE=()
for sub in "${CE_SUBSETS[@]}"; do
  CE_CACHE+=(--cache-dir "data/index/vidore_v3/$CE/image/mv_subset_${sub}")
done
CE_ONLY=full,bin,pcapq256m64,stack-pool50-pca256-m64
CQ_ONLY=full,pool50,bin,pcapq64m16

log "=== ColEmbed wide150k (the point that removes the one-encoder ceiling)"
CUDA_VISIBLE_DEVICES=$GPU $VENV -u scripts/r1_ext_point.py --transform-workers 12 \
  --model $CE --fit-tag vidore19000s0-colembed --dist-dataset r1_distractors \
  --ladder-point all --point-label wide150k --device cuda --only $CE_ONLY \
  "${CE_CACHE[@]}" \
  --cache-dir data/index/r1_distractors/$CE/image/mv_pooled_all \
  || log "!! FAILED ColEmbed wide150k"

# ---------------------------------- stage 1b: the d128 truncation control (isolates the mechanism)
# runs/r1_cert/PREREGISTRATION_d128.md predicts that ColEmbed truncated to 128-d loses its
# compressibility and behaves like a NATIVE 128-d encoder, because prefix truncation gives it a
# 128-d spectral fingerprint (usable width 40.1% -> 78.7%, measured publicly in
# runs/r1_cert/spectrum_trunc.json). The spectral half of that prediction is confirmed; this is
# the retrieval half, and it is the cleanest control in the study: same weights, same training
# data, same architecture, only the width changes, so it separates spectrum from provenance
# INSIDE one checkpoint rather than across checkpoints.
#
# Uses the tested embedding path rather than hand-built truncated caches: the config carries
# embedding_dim=128 and the adapter applies the prefix slice + L2 renorm itself
# (configs/models/nemotron-colembed-v2-8b-d128.yaml). Ordered before ColPali because it is far
# cheaper (19k ViDoRe pages, not a whole new checkpoint) and tests the mechanism directly.
D128=nemotron-colembed-v2-8b-d128
log "=== embedding ViDoRe with ColEmbed truncated to 128-d"
CUDA_VISIBLE_DEVICES=$GPU $VENV -u scripts/r1_embed_corpus.py \
  --model $D128 --dataset vidore_v3 || log "!! FAILED d128 embed"
CUDA_VISIBLE_DEVICES=$GPU $VENV -u scripts/r1_dump_queries.py \
  --model $D128 --dataset vidore_v3 --languages english || log "!! FAILED d128 qdump"

# 128-d fit grid, same as the native 128-d encoders get -- that matching is the point.
D128_CACHE=data/index/vidore_v3/$D128/image/mv_pooled_all
log "=== fitting d128 bases (the native-128 grid)"
$VENV -u scripts/r1_fit.py --cache-dir "$D128_CACHE" --fit-tag vidore19000s0-d128 \
  --pca-dims 64 32 16 --pq "64:32,16" "32:8" || log "!! FAILED d128 fit"

log "=== certifying d128, classic operators"
CUDA_VISIBLE_DEVICES=$GPU $VENV -u scripts/r1_grid.py \
  --model $D128 --dataset vidore_v3 --point all --seed s0 \
  --fit-tag vidore19000s0-d128 --device cuda \
  --only full,pool50,bin,pcapq64m16 || log "!! FAILED d128 grid"

log "=== certifying d128, eq family"
CUDA_VISIBLE_DEVICES=$GPU $VENV -u scripts/r1_spectral.py \
  --model $D128 --dataset vidore_v3 --point all --seed s0 \
  --eq 3,2,1 || log "!! FAILED d128 eq"

# ------------------------------------------------------ stage 2: third model family (ColPali v1.3)
# Kills limitation (b). PaliGemma-3B backbone, so genuinely a third family, and the reference
# implementation of visual late interaction. Predictions are pre-registered in
# runs/r1_cert/PREREGISTRATION_colpali.md — written after measuring its spectrum (usable width
# 69.3%, the low end of the 128-d band) and before any retrieval on it. Do not edit that file.
log "=== embedding ViDoRe with ColPali v1.3 (third family)"
CUDA_VISIBLE_DEVICES=$GPU $CQVENV -u scripts/r1_embed_corpus.py \
  --model colpali-v1.3 --dataset vidore_v3 || log "!! FAILED colpali embed"

log "=== query dump for ColPali"
CUDA_VISIBLE_DEVICES=$GPU $CQVENV -u scripts/r1_dump_queries.py \
  --model colpali-v1.3 --dataset vidore_v3 --languages english || log "!! FAILED colpali qdump"

# Two paths, because the operators are fitted differently. r1_fit.py builds the PCA/PQ
# artifacts (it takes --cache-dir and --fit-tag, NOT --model/--tag). The eq family is handled
# end-to-end by r1_spectral.py, which fits its own spectral basis and evaluates in one pass, so
# it needs no separate fit step. ColPali is 128-d, so it gets the 128-d grid (pca 64/32/16,
# pq 64:32,16 and 32:8), not ColEmbed's wider one.
CP_CACHE=data/index/vidore_v3/colpali-v1.3/image/mv_pooled_all
log "=== fitting ColPali PCA/PQ bases (128-d grid)"
$VENV -u scripts/r1_fit.py --cache-dir "$CP_CACHE" --fit-tag vidore19000s0-colpali \
  --pca-dims 64 32 16 --pq "64:32,16" "32:8" || log "!! FAILED colpali fit"

log "=== certifying ColPali, classic operators (the pre-registered test)"
CUDA_VISIBLE_DEVICES=$GPU $CQVENV -u scripts/r1_grid.py \
  --model colpali-v1.3 --dataset vidore_v3 --point all --seed s0 \
  --fit-tag vidore19000s0-colpali --device cuda \
  --only full,pool50,bin,pcapq64m16 || log "!! FAILED colpali grid"

log "=== certifying ColPali, eq family (fits its own basis)"
CUDA_VISIBLE_DEVICES=$GPU $CQVENV -u scripts/r1_spectral.py \
  --model colpali-v1.3 --dataset vidore_v3 --point all --seed s0 \
  --eq 3,2,1 || log "!! FAILED colpali eq"

# ------------------------------------------- stage 2b: ColQwen ladder (gated on its own embeddings)
# Deliberately last: it is the only stage that must wait for the slower job, so everything else
# has already run by the time this unblocks.
wait_embed dist_embed_colqwen.log 2047 ColQwen
acquire_gpu
for LBL_DS in "wide40k mmdocir" "wide150k r1_distractors"; do
  set -- $LBL_DS
  log "=== ColQwen $1 (dist=$2)"
  CUDA_VISIBLE_DEVICES=$GPU $CQVENV -u scripts/r1_ext_point.py --transform-workers 12 \
    --model $CQ --fit-tag vidore19000s0-colqwen --dist-dataset "$2" \
    --ladder-point all --point-label "$1" --device cuda --only $CQ_ONLY \
    --cache-dir data/index/vidore_v3/$CQ/image/mv_pooled_all \
    --cache-dir data/index/$2/$CQ/image/mv_pooled_all \
    || log "!! FAILED ColQwen $1"
done

# --------------------------------------------------------- stage 3: refresh the certificate battery
log "=== re-running the certification battery over everything new"
$VENV -u scripts/r1_cert_tests.py || log "!! FAILED cert tests"
$VENV -u scripts/r1_frontier.py  || log "!! FAILED frontier rebuild"

log "=== C4_STRENGTHEN_DONE"
