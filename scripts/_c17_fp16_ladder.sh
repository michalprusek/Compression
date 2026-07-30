#!/bin/bash
# C17: rebuild the truncation ladder at FULL PRECISION, because the int8 version measures the
# wrong thing at one width and therefore cannot be trusted at any.
#
# What went wrong. Each sliced cache was re-quantized to int8 after L2-renormalising the
# truncated vector, so the quantization grid is set by an absmax over that width's coordinates.
# At 2048 the result uses only 51 of 255 available code levels, against 178 at 1024 and 167 at
# 512 -- the truncated vector has a few large coordinates and many small ones, so most tokens
# collapse into a narrow band of codes. That depresses `full` at 2048 (0.6164 against 0.6307 at
# 1024, which keeping FEWER coordinates cannot legitimately produce) and inverts its deficit
# (-0.0147: binarization "beats" full precision because discarding magnitude entirely is not
# hurt by a coarse magnitude grid). The artifact is in the substrate, not in truncation.
#
# fp16 removes the confound: every width then differs only in how many coordinates it keeps,
# which is the variable the ladder exists to sweep. The endpoints will not match the int8
# numbers reported elsewhere in the paper, and the table must say which substrate it is on.
set -u
# pipefail is load-bearing here: every stage is written `cmd ... | grep ... || log FAILED`,
# and without it the guard reads grep's or tail's exit status, not python's. tail always
# exits 0, so those guards could never fire at all -- including the ones around the
# battery and ledger rebuilds, which produce every certificate the paper cites.
set -o pipefail
cd /data/prusek/compression-bench
E="HF_HOME=/data/prusek/compression-bench/data/hf_cache PYTHONPATH=src:scripts"
VENV=.venv/bin/python
CE=nemotron-colembed-v2-8b
ORDER=(finance_fr finance_en computer_science hr energy industrial pharmaceuticals physics)
log() { echo "$(date '+%m-%d %H:%M:%S') $*"; }

log "waiting for the fp16 probe"
for i in $(seq 1 120); do
  grep -q "C16_DONE" data/logs/c16_probe.log 2>/dev/null && { log "probe done"; break; }
  sleep 60
done

# 2048 is built by the probe as f2048; 4096 needs an fp16 copy of its own so the ladder's top
# rung sits on the same substrate as every other rung.
for W in 4096 1024 512 256 128; do
  M=$CE-f$W
  if [ ! -d "data/index/vidore_v3/$M/image" ]; then
    log "=== slicing width $W at full precision"
    env $E $VENV -u scripts/r1_make_trunc_cache.py --src-model $CE --dataset vidore_v3 \
      --width $W --out-model "$M" --fp16 2>&1 | tail -1 || { log "!! FAILED slice $W"; continue; }
  fi
  [ -f "configs/models/$M.yaml" ] || sed -e "s/^name: .*/name: $M/" \
      -e "s/^embedding_dim: .*/embedding_dim: $W/" \
      configs/models/$CE-d512.yaml > configs/models/$M.yaml
done

for W in 4096 2048 1024 512 256 128; do
  M=$CE-f$W
  [ -d "data/index/vidore_v3/$M/image" ] || { log "no cache for $W"; continue; }
  CACHE=()
  for s in "${ORDER[@]}"; do CACHE+=(--cache-dir "data/index/vidore_v3/$M/image/mv_subset_$s"); done
  log "=== usable width at $W (fp16)"
  env $E $VENV scripts/r1_usable_width.py "${CACHE[@]}" --label "$M" --n-pages 200 2>&1 | tail -2
  log "=== retrieval at $W (fp16)"
  env $E $VENV -u scripts/r1_grid.py --transform-workers 12 \
    --model "$M" --dataset vidore_v3 --point all --seed s0 \
    --fit-tag vidore19000s0-colembed --device cuda --only full,bin \
    --queries-npz "data/index/vidore_v3/$M/_queries_english.npz" \
    "${CACHE[@]}" 2>&1 | grep -E "^\[ok\]|Error" || log "!! FAILED grid $W"
done

log "=== C17_DONE"
