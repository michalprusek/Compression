#!/bin/bash
# C3: on the first genuinely idle GPU, measure (a) per-query ENCODING latency for all three
# encoders and (b) the production LATENCY GRID on the PUBLIC ViDoRe index.
#
# (b) exists because the paper's latency numbers were measured on a proprietary 517-page
# in-domain corpus which is being removed from the paper entirely. eq-1/eq-3 and every
# ColEmbed timing existed ONLY on that substrate, so without re-measuring, dropping the corpus
# would silently delete the paper's query-time evidence. The public fits are already on disk
# (data/index/_r1_fits/vidore19000s0-*, including ss.npz for ColNomic, which is what eq needs),
# so this is a re-measurement, not a re-fit.
#
# Why it waits for an idle GPU: r1_query_latency.py refuses to measure on a contended one, and
# that refusal is deliberate — an inflated encode time makes compression overhead look like a
# smaller fraction of the query budget, i.e. contention biases the number in our own favour.
# Scoring latency is equally meaningless on a GPU that is 100% busy with another job.
#
# Waits on an idle GPU rather than on the C2_EMBED_DONE marker because the two distractor
# embedding jobs finish ~14 h apart; waiting for the marker would idle a free GPU for 14 h to
# run something that takes minutes. Residual caveat: when the first job clears, the second is
# still on the other GPU, so host memory bandwidth is not idle. gpu_util_after is recorded in
# every query-encode record; re-run when the node is fully quiet if a number ever has to carry
# more weight than "tens of milliseconds".
#
# Never waits on a pgrep -f process pattern: that also matches this script and deadlocks (the
# trap documented in _c2_chain.sh, and one this session hit twice).
set -u
cd /data/prusek/compression-bench
export HF_HOME=/data/prusek/compression-bench/data/hf_cache
export PYTHONPATH=src:scripts

MAX_UTIL=25          # must match r1_query_latency.py --max-util, or its guard fires anyway
MIN_FREE_MIB=30000   # an 8B encoder in bf16 plus activations, with headroom
IDLE_STREAK=2
POLL=300

pick_gpu() {
  # echo the index of a GPU with NO resident compute process, low utilization and room.
  #
  # The no-resident-process test is primary and utilization only secondary, because
  # utilization sampling is unreliable here: r1_embed_corpus alternates GPU forward passes
  # with CPU-side int8 quantization and disk writes, so nvidia-smi reports 0% during every
  # write phase. Polling util alone was observed returning [81, 0] for two GPUs that both had
  # a busy job resident. A GPU either has a compute process on it or it does not.
  local busy
  busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | tr -d ' ')
  nvidia-smi --query-gpu=index,uuid,utilization.gpu,memory.total,memory.used \
             --format=csv,noheader,nounits 2>/dev/null |
  while IFS=, read -r idx uuid util total used; do
    idx=$(echo "$idx" | tr -d ' '); uuid=$(echo "$uuid" | tr -d ' ')
    util=$(echo "$util" | tr -d ' ')
    total=$(echo "$total" | tr -d ' '); used=$(echo "$used" | tr -d ' ')
    [ -z "${util:-}" ] && continue
    echo "$busy" | grep -qF "$uuid" && continue
    if [ "$util" -le "$MAX_UTIL" ] && [ $((total - used)) -ge "$MIN_FREE_MIB" ]; then
      echo "$idx"; return 0
    fi
  done
}

GPU=""; STREAK=0
while :; do
  CAND=$(pick_gpu | head -1)
  if [ -n "${CAND:-}" ]; then
    if [ "${CAND}" = "${GPU:-}" ]; then STREAK=$((STREAK + 1)); else GPU="$CAND"; STREAK=1; fi
    echo "$(date +%H:%M:%S) GPU ${GPU} idle (${STREAK}/${IDLE_STREAK})"
    [ "$STREAK" -ge "$IDLE_STREAK" ] && break
  else
    GPU=""; STREAK=0
    echo "$(date +%H:%M:%S) no idle GPU with >=${MIN_FREE_MIB} MiB free yet"
  fi
  sleep "$POLL"
done

echo "=== measuring on GPU ${GPU}"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv

VENV=.venv/bin/python
CQVENV=/data/prusek/venvs/colnomic/bin/python   # colqwen needs the colpali/pylate stack

# ---- (a) query-encode latency: the fixed per-query term, sequential to stay uncontended ----
# Settle between measurements. Each run drives the GPU to ~100% and leaves it hot as the process
# tears down, so the NEXT model's contention guard reads that residual load and aborts -- the
# chain starves itself. Observed: ColEmbed measures fine, then ColNomic aborts on "[84]" and
# ColQwen on "[100]" while nvidia-smi shows the device idle moments later. Wait for the guard's
# own threshold to be satisfied instead of guessing a fixed delay.
settle() {
  local i
  for i in $(seq 1 30); do
    u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -i "${GPU}" 2>/dev/null | tr -d ' ')
    [ -n "${u:-}" ] && [ "$u" -le "$MAX_UTIL" ] && { sleep 10; return 0; }
    sleep 10
  done
}

qenc() {  # qenc <python> <model>
  echo "=== query-encode: $2"
  settle
  CUDA_VISIBLE_DEVICES="${GPU}" "$1" -u scripts/r1_query_latency.py \
    --model "$2" --dataset vidore_v3 --languages english \
    --n-warmup 20 --n-measure 100 --device cuda --max-util "${MAX_UTIL}" || echo "!! FAILED qenc $2"
}
qenc $VENV   nemotron-colembed-v2-8b
qenc $VENV   colnomic-multimodal-7b
qenc $CQVENV colqwen25-3b

# ---- (b) public scoring-latency grid, replacing the proprietary substrate ----
# ColEmbed's ViDoRe cache is per-subset (mv_subset_*) with no mv_pooled_all, which is why an
# earlier attempt at public ColEmbed timing failed. r1_latency.py's --cache-dir is
# action="append" and CorpusCache takes a list of sources, so pass every subset dir instead.
#
# ORDER IS LOAD-BEARING: CorpusCache concatenates these into one POSITIONAL page index, so the
# dirs must be listed in the corpus's subset first-appearance order, never the alphabetical
# order a `mv_subset_*` glob yields. Latency numbers survive a permutation (they time whatever
# pages they load), but retrieval numbers do not — the same glob in _c5_pool_curve.sh silently
# scrambled five of eight blocks and reported nDCG@10 0.2355 where the truth was 0.6375.
CE_ORDER=(finance_fr finance_en computer_science hr energy industrial pharmaceuticals physics)
CE_CACHE=""
for s in "${CE_ORDER[@]}"; do
  CE_CACHE="$CE_CACHE --cache-dir data/index/vidore_v3/nemotron-colembed-v2-8b/image/mv_subset_$s"
done

# Fit tags carry the MODEL SUFFIX: vidore19000s0-colnomic, not vidore19000s0. Passing the bare
# tag fails with "FileNotFoundError: .../_r1_fits/vidore19000s0/pca.npz", which is what killed
# every fit-dependent run in the first pass (ColEmbed full survived only because it needs no fit).
# --queries-npz is REQUIRED for any model with more than one language dump: ColNomic has six
# (_queries_{english,french,german,italian,portuguese,spanish}.npz) so auto-derivation refuses to
# guess and the run dies with "--queries-npz required: found 6". ColEmbed and ColQwen happened to
# auto-resolve, which is why only ColNomic failed. English is the tier every reported number uses.
lat() {  # lat <python> <model> <fit-tag> <point> <methods> [extra args...]
  local py="$1" model="$2" fittag="$3" point="$4" only="$5"; shift 5
  for DEV in cuda cpu; do
    echo "=== latency: $model point=$point dev=$DEV"
    settle
    CUDA_VISIBLE_DEVICES="${GPU}" "$py" -u scripts/r1_latency.py \
      --model "$model" --dataset vidore_v3 --point "$point" --seed s0 \
      --fit-tag "$fittag" --device "$DEV" --only "$only" \
      --queries-npz "data/index/vidore_v3/$model/_queries_english.npz" "$@" \
      || echo "!! FAILED latency $model $point $DEV"
  done
}

lat $VENV colnomic-multimodal-7b vidore19000s0-colnomic 500   full,pool50,eq3,eq1,bin
lat $VENV colnomic-multimodal-7b vidore19000s0-colnomic 19000 full,pool50,eq3,eq1,bin
lat $VENV nemotron-colembed-v2-8b vidore19000s0-colembed 500  full,bin,pcapq256m64,stack-pool50-pca256-m64 $CE_CACHE
lat $CQVENV colqwen25-3b vidore19000s0-colqwen 500           full,pool50

echo "=== C3_QENC_DONE"
