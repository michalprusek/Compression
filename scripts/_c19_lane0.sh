#!/bin/bash
# C19 lane 0 (GPU 0): the 4b-v2 critical path, end to end and unattended.
#
# The first launch of this campaign ran the three stages below as an inline command, and the
# middle one was a HUMAN step: read the measured usable width, then hand-write the prediction
# the rule turns it into. That stalls the chain between an hour-long embed and the scoring it
# gates, and it also hands a person the measured number before they write the prediction --
# the one freedom pre-registration exists to remove. scripts/_c19_file_prediction.py applies
# the committed rule mechanically instead, and was itself committed before this checkpoint's
# index existed, so the ordering stays provable from git while the chain stops needing a human.
#
#   1. prep V   -- embed ViDoRe fp16, derive int8, READ the width, dump queries, fit bases
#   2. file     -- turn that width into the prediction, by the rule, without reading it first
#   3. campaign -- score; it refuses to start unless step 2 left a prediction on disk
#
# Lane 1 (_c19_lane1.sh) runs the MMDocIR embed this lane's third stage waits on, plus the
# three cheaper items. Start both; they gate per-device and do not contend.
set -u
cd /data/prusek/SUJBOT_benchmarks
log () { echo "$(date '+%m-%d %H:%M:%S') [lane0] $*"; }
echo $$ > data/logs/c19_lane0.pid

log "STAGE 1/3: 4b-v2 ViDoRe prep (embed fp16 -> int8 -> width -> queries -> fits)"
bash scripts/_c19a_colembed4b_prep.sh V || { log "STAGE 1 FAILED"; exit 1; }

log "STAGE 2/3: file the pre-registered prediction from the measured width"
/data/prusek/SUJBOT_benchmarks/.venv/bin/python -u scripts/_c19_file_prediction.py \
  --label nemotron-colembed-v2-4b \
  --rule runs/r1_cert/PREREGISTRATION_colembed4b_RULE.md \
  --out runs/r1_cert/PREREGISTRATION_colembed4b.md || { log "STAGE 2 FAILED"; exit 1; }

log "STAGE 3/3: 4b-v2 campaign (decisive stages first, 92-query sweep last)"
bash scripts/_c19a_colembed4b_campaign.sh || { log "STAGE 3 FAILED"; exit 1; }

log "C19_LANE0_DONE"
