#!/bin/bash
# C9: wait for the last C8 lane, then rebuild the certification battery and the ledger with the
# FIXED r1_frontier.py.
#
# Why this rebuild is not routine. mark_significance groups rows into families and compares each
# method against its family's `full` run. Until now the grouping key on this machine was
# (model, dataset, point, seed) WITHOUT tag_suffix, so language variants, foreign-fit ablations
# and fit-size variants all landed in one family. At vidore_v3/wide19k that family contains no
# plain `full` run -- only full_lfrench, full_lgerman and so on -- so the French run was picked as
# the reference and roughly 110 ColNomic rows received mean_diff = 0.5861, which is that run's
# nDCG rather than any deficit. `noninferior` is derived from mean_diff, so those verdicts were
# wrong too.
#
# The fix (tag_suffix in the grouping key) had been made in the working copy but never reached
# this host, so every rebuild here -- including today's 1,760-row one -- reproduced the bug. The
# corrected script is now in place; this re-derives both artifacts from it.
#
# Blast radius, for the record: the paper's certificates come from runs/r1_cert/noninferiority.json,
# which recomputes p from the run dirs directly and never reads this column, so no certificate in
# the manuscript was affected. What was affected is the ledger that ships as the artifact, and any
# count taken over its `noninferior`/`mean_diff` columns.
set -u
# pipefail is load-bearing here: every stage is written `cmd ... | grep ... || log FAILED`,
# and without it the guard reads grep's or tail's exit status, not python's. tail always
# exits 0, so those guards could never fire at all -- including the ones around the
# battery and ledger rebuilds, which produce every certificate the paper cites.
set -o pipefail
cd /data/prusek/SUJBOT_benchmarks
E="HF_HOME=/data/prusek/SUJBOT_benchmarks/data/hf_cache PYTHONPATH=src:scripts"
VENV=.venv/bin/python
log() { echo "$(date '+%m-%d %H:%M:%S') $*"; }

log "waiting for C8 lane B"
for i in $(seq 1 480); do
  grep -q "C8_LANE_B_DONE" data/logs/c8_laneB.log 2>/dev/null && { log "lane B done"; break; }
  sleep 60
done

log "=== rebuilding the certification battery"
env $E $VENV -u scripts/r1_cert_tests.py || log "!! FAILED cert tests"

log "=== rebuilding the ledger with the fixed grouping key"
env $E $VENV -u scripts/r1_frontier.py || log "!! FAILED frontier"

log "=== verifying the corruption is gone"
env $E $VENV - <<'PY'
import csv
rows = list(csv.DictReader(open("runs/r1_frontier.csv")))
bad = [r for r in rows if r["mean_diff"] and abs(float(r["mean_diff"]) - 0.5860771827159837) < 1e-9]
print(f"rows still carrying the French full-run nDCG as a deficit: {len(bad)}")
w19 = [r for r in rows if r["dataset"] == "vidore_v3" and r["point"] == "wide19k"
       and r["method"] != "full" and r["mean_diff"]]
if w19:
    vals = sorted(float(r["mean_diff"]) for r in w19)
    print(f"wide19k deficits: n={len(vals)} min={vals[0]:+.4f} max={vals[-1]:+.4f}")
print(f"total rows: {len(rows)}")
PY

log "=== C9_DONE"
