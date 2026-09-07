#!/bin/bash
# C38: wait for the round-14 campaigns to finish, VERIFY they delivered, then free tier 1 and 2.
#
#   setsid nohup bash scripts/_c38_cleanup_when_done.sh > data/logs/c38_cleanup.log 2>&1 &
#
# The waiting is the easy part. The verification is the point: a campaign that died halfway
# leaves indexes that will be needed again, and "the process exited" does not distinguish a
# finished run from a crashed one. So this refuses to delete anything unless every campaign left
# the artifact it was supposed to leave.
#
# Tier 3 (the size sweep's 459 GB distractor pool) is deliberately NOT touched here. It is the
# substrate for every 40k and 150k number, which is claim (ii)'s evidence, and whether any of
# those will be recomputed before the 2026-10-05 deadline is a question only the author can
# answer. Tiers 1 and 2 free 544 GB, which is already far more than the disk needs.
set -u
cd /data/prusek/SUJBOT_benchmarks
log () { echo "$(date '+%m-%d %H:%M:%S') [C38] $*"; }

log "waiting for the round-14 campaigns to finish"
waited=0
while pgrep -u "$USER" -f 'scripts/(_c34_eigq|_c36_resq|_c37_widening|r1_spectral|r1_embed_corpus)' > /dev/null; do
  sleep 300; waited=$((waited + 300))
  [ $((waited % 3600)) -eq 0 ] && log "still running after $((waited / 3600))h: $(pgrep -u "$USER" -af 'scripts/(_c3[467]|r1_)' | head -1 | cut -c1-80)"
done
log "no campaign process left after $((waited / 60)) min; verifying what they delivered"

fail=0
check () { # description  test-command
  if eval "$2" > /dev/null 2>&1; then log "  OK   $1"; else log "  MISS $1"; fail=1; fi
}
# C34: the cross-fit matrix must have reached NemoRet, the last and heaviest encoder.
check "C34 cross-fit reached NemoRet in both directions" \
  '[ $(ls -d runs/*nemoret-colembed-3b-v1*_ft-vid19k runs/*nemoret-colembed-3b-v1*_ft-slides 2>/dev/null | wc -l) -ge 2 ]'
check "C34 logged its completion" 'grep -q "C34 both done" data/logs/c34_matrix.log'
# C36: ResQ must have scored, and its runner exits non-zero if any checkpoint contributed none.
# EXACTLY the pre-registered family, not "several". PREREGISTRATION_resq.md fixes it at two
# cells on each of eleven released checkpoints, and a battery assembled from whatever survived
# has a loosened Bonferroni -- which is the failure a lenient count here would wave through.
# ColEmbed's first attempt contributed 0 of its 2 (r1_spectral hard-coded mv_pooled_all, which
# that checkpoint does not have), and a ">= 8" check would have called that finished.
check "C36 ResQ produced all 22 pre-registered cells" \
  '[ $(ls -d runs/*_resq[12] 2>/dev/null | wc -l) -eq 22 ]'
check "C36 logged its completion" 'grep -qh "C36 score done" data/logs/c36_score*.log'
# C37: both pre-projection checkpoints, each with a FILED PREDICTION and an evaluation.
for m in colmodernvbert-pre colsmol-500m-pre colpali-v1.3-pre; do
  check "C37 $m prediction filed"   "[ -f runs/r1_cert/PREREGISTRATION_widening_${m}.md ]"
  check "C37 $m evaluated"          "[ -f runs/r1_cert/widening_eval_${m}.json ]"
done

if [ "$fail" -ne 0 ]; then
  log "REFUSING TO DELETE: at least one campaign did not deliver. Nothing removed."
  log "Re-run the missing stage, then run scripts/cleanup_kajman_data.sh --apply tier1 by hand."
  exit 1
fi

log "every campaign delivered; freeing tier 1 then tier 2"
df -BG --output=target,avail /data | tail -1
bash scripts/cleanup_kajman_data.sh --apply tier1 2>&1 | tail -25
bash scripts/cleanup_kajman_data.sh --apply tier2 2>&1 | tail -12
log "done"
df -BG --output=target,avail /data | tail -1
log "NOT touched: tier 3 (r1_distractors, 459 GB -- the 40k/150k substrate), the"
log "flash-attention ColEmbed index, _r1_fits, _anchor, data/logs and runs/."
