#!/bin/bash
# C19 lane 1 (GPU 1): everything that is not the 4b-v2 critical path, in the order that keeps
# the other lane unblocked and gets the cheapest evidence out first.
#
#   1. 4b-v2 MMDocIR embed  -- lane 0 needs this cache for its MMDocIR stage, and lane 0 is on
#                              the critical path, so it goes first even though it belongs to
#                              lane 0's campaign.
#   2. ColModernVBERT prep  -- 4.5 GB and minutes; its width reading is what the second
#                              pre-registered prediction is written from, so filing that
#                              prediction should not wait on an 8B embed.
#   3. (B) ColEmbed fp16 MMDocIR -- ~78 GB and a full 8B pass; closes the substrate hole.
#   4. (F) PCA-k curve      -- scoring only, no embed, so it is last and can be cut without
#                              losing an index.
#
# Each stage runs to completion or the lane stops: a later stage that silently ran on a
# half-built cache would produce a plausible number, which is the failure mode this whole
# campaign is set up to avoid.
set -u
cd /data/prusek/SUJBOT_benchmarks
log () { echo "$(date '+%m-%d %H:%M:%S') [lane1] $*"; }
echo $$ > data/logs/c19_lane1.pid

log "STAGE 1/4: 4b-v2 MMDocIR embed"
bash scripts/_c19a_colembed4b_prep.sh M || { log "STAGE 1 FAILED"; exit 1; }

log "STAGE 2/4: ColModernVBERT prep"
GPU=1 bash scripts/_c19h_colmodernvbert.sh prep || { log "STAGE 2 FAILED"; exit 1; }

log "STAGE 3/4: ColEmbed fp16 MMDocIR (item B)"
GPU=1 bash scripts/_c19b_colembed_fp16_mmdocir.sh || { log "STAGE 3 FAILED"; exit 1; }

log "STAGE 4/4: PCA-k curve (item F)"
GPU=1 bash scripts/_c19f_pca_curve.sh || { log "STAGE 4 FAILED"; exit 1; }

log "C19_LANE1_DONE"
