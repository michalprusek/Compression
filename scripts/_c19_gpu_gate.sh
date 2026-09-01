#!/bin/bash
# Wait until the GPUs are actually free, then return. Sourced by every _c19 chain.
#
# Why this exists rather than "just launch": on 2026-09-01 both L40S were fully occupied by a
# DIFFERENT project's production sweep (spheroid segmentation, 7 jobs behind a driver that
# launches a new one whenever a slot frees). That driver gates each launch on 10,000 MiB of
# free memory, so a large embed started underneath it does not merely run slowly -- it can
# stall the other campaign's queue for as long as it holds the memory. Waiting is cheap;
# silently halving someone else's throughput is not.
#
# Two conditions, both required:
#   1. no foreign compute process holds either GPU (we look at PIDs, not at utilisation --
#      a job between epochs can read 0% and still own 8 GB and the slot);
#   2. both GPUs report at least MIN_FREE_MIB free.
#
# Our own processes are excluded by name so a second _c19 lane does not deadlock against the
# first: the two lanes are meant to share the machine, and only foreign work is a reason to wait.
set -u
MIN_FREE_MIB=${MIN_FREE_MIB:-30000}
POLL=${POLL:-180}
# Match on the repo path AND on our script names, because a process launched from the repo
# root carries only a RELATIVE script path in its cmdline. Listing individual stages here
# was a bug waiting to happen: the first draft omitted r1_dump_queries and r1_int8_check,
# so one lane would have counted the other lane's query dump as foreign work and waited
# on it. These two patterns cover every stage of every chain, present and future.
OURS_RE=${OURS_RE:-'SUJBOT_benchmarks|scripts/r1_|scripts/_c19'}

gate_log () { echo "$(date '+%m-%d %H:%M:%S') [gate] $*"; }

foreign_gpu_pids () {
  # PIDs with a compute context on any GPU that are neither ours nor gone.
  local pids p cmd out=""
  pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ')
  for p in $pids; do
    [ -z "$p" ] && continue
    cmd=$(ps -o cmd= -p "$p" 2>/dev/null) || continue
    [ -z "$cmd" ] && continue
    echo "$cmd" | grep -qE "$OURS_RE" && continue
    out="$out $p"
  done
  echo "$out" | xargs
}

min_free_mib () {
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | sort -n | head -1
}

wait_for_gpus () {
  local waited=0 foreign free
  while :; do
    foreign=$(foreign_gpu_pids)
    free=$(min_free_mib)
    if [ -z "$foreign" ] && [ "${free:-0}" -ge "$MIN_FREE_MIB" ]; then
      gate_log "GPUs free (min free ${free} MiB, no foreign compute processes) after ${waited}s"
      return 0
    fi
    if [ $((waited % 1800)) -eq 0 ]; then
      gate_log "waiting: foreign pids=[${foreign:-none}], min free ${free} MiB < ${MIN_FREE_MIB} (waited ${waited}s)"
      # Name the owners once every half hour so a human reading the log knows what to blame.
      for p in $foreign; do
        gate_log "    held by pid $p: $(ps -o cmd= -p "$p" 2>/dev/null | cut -c1-90)"
      done
    fi
    sleep "$POLL"
    waited=$((waited + POLL))
  done
}
