#!/bin/bash
# Wait until the GPU this lane wants is actually free, then return. Sourced by every _c19 chain.
#
# Why this exists rather than "just launch": on 2026-09-01 both L40S were fully occupied by a
# DIFFERENT project's production sweep (spheroid segmentation, 7 jobs behind a driver that
# launches a new one whenever a slot frees). That driver gates each launch on 10,000 MiB of
# free memory, so a large embed started underneath it does not merely run slowly -- it can
# stall the other campaign's queue for as long as it holds the memory. Waiting is cheap;
# silently halving someone else's throughput is not.
#
# PER-GPU, and that is the whole design. The first version gated on the MINIMUM free memory
# across both GPUs, which is correct exactly once -- while a foreign job holds both -- and
# starves us the moment our own work starts: lane 0 takes ~20 GB on GPU 0 for a multi-hour
# embed, every lane-1 stage transition re-enters the gate, sees GPU 0's reduced headroom, and
# serialises lane 1 behind lane 0's entire chain while GPU 1 sits idle. Set GATE_GPU to the
# index this lane will use (it must be set BEFORE the call, since CUDA_VISIBLE_DEVICES is
# usually exported after it) and only that device is considered. Unset means every GPU, which
# is the right default for a chain that has not chosen yet.
#
# Two conditions on the target device, both required:
#   1. no foreign compute process holds it -- PIDs, not utilisation, because a job between
#      epochs reads 0% and still owns 8 GB and the slot;
#   2. it reports at least MIN_FREE_MIB free.
set -u
MIN_FREE_MIB=${MIN_FREE_MIB:-30000}
POLL=${POLL:-180}
# Match on the repo path AND on our script names, because a process launched from the repo
# root carries only a RELATIVE script path in its cmdline. Listing individual stages here
# was a bug waiting to happen: the first draft omitted r1_dump_queries and r1_int8_check,
# so one lane would have counted the other lane's query dump as foreign work and waited
# on it. These two patterns cover every stage of every chain, present and future.
OURS_RE=${OURS_RE:-'SUJBOT_benchmarks|scripts/r1_|scripts/_c19'}

gate_log () { echo "$(date '+%m-%d %H:%M:%S') [gate${GATE_GPU:+ gpu$GATE_GPU}] $*"; }

# UUID of the device this lane cares about, or empty for "any". nvidia-smi reports compute
# apps by UUID rather than by index, so the index has to be resolved once.
_gate_uuid () {
  [ -z "${GATE_GPU:-}" ] && return 0
  nvidia-smi --query-gpu=index,uuid --format=csv,noheader 2>/dev/null \
    | awk -F', *' -v i="$GATE_GPU" '$1 == i {print $2}'
}

foreign_gpu_pids () {
  # PIDs with a compute context on the target GPU that are neither ours nor gone.
  local uuid pairs u p cmd out=""
  uuid=$(_gate_uuid)
  pairs=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null)
  while IFS=, read -r u p; do
    u=$(echo "$u" | xargs); p=$(echo "$p" | xargs)
    [ -z "$p" ] && continue
    [ -n "$uuid" ] && [ "$u" != "$uuid" ] && continue
    cmd=$(ps -o cmd= -p "$p" 2>/dev/null) || continue
    [ -z "$cmd" ] && continue
    echo "$cmd" | grep -qE "$OURS_RE" && continue
    out="$out $p"
  done <<< "$pairs"
  echo "$out" | xargs
}

min_free_mib () {
  if [ -n "${GATE_GPU:-}" ]; then
    nvidia-smi -i "$GATE_GPU" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null
  else
    nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | sort -n | head -1
  fi
}

wait_for_gpus () {
  local waited=0 foreign free
  while :; do
    foreign=$(foreign_gpu_pids)
    free=$(min_free_mib)
    if [ -z "$foreign" ] && [ "${free:-0}" -ge "$MIN_FREE_MIB" ]; then
      gate_log "free (${free} MiB, no foreign compute processes) after ${waited}s"
      return 0
    fi
    if [ $((waited % 1800)) -eq 0 ]; then
      gate_log "waiting: foreign pids=[${foreign:-none}], free ${free} MiB < ${MIN_FREE_MIB} (waited ${waited}s)"
      # Name the owners once every half hour so a human reading the log knows what to blame.
      for p in $foreign; do
        gate_log "    held by pid $p: $(ps -o cmd= -p "$p" 2>/dev/null | cut -c1-90)"
      done
    fi
    sleep "$POLL"
    waited=$((waited + POLL))
  done
}
