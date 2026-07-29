#!/bin/bash
# C13: answer the two hardest objections to the descriptor, both raised in review.
#
# (1) n = 1 IN THE WIDE REGIME. ColEmbed is the only 4,096-d checkpoint, so "wide encoders
#     certify 8x" rests on one observation, and the truncation control adds a NARROW one, not a
#     second wide one. The design is really 4 narrow + 1 wide. Intermediate prefix truncations
#     turn that into a dose-response curve in usable width and localise the threshold, which is
#     a far harder thing to explain away than two bins whose boundary is unknown.
#
#     Built by SLICING the existing cache rather than re-embedding: prefix truncation is a pure
#     function of the stored vectors, and the shortcut was validated at width 128, where it
#     reproduces the d128 checkpoint's usable width exactly (k90 = 100, 78.7%).
#
# (2) USABLE WIDTH MAY BE A PROXY FOR NOMINAL d. Across native checkpoints the two order
#     identically, so the descriptor has not yet been shown to know anything d does not. PCA
#     rotations at 192 and 160 dimensions give representations of the SAME checkpoint whose
#     usable width differs from prefix-128's at comparable quality, so quality and width can be
#     separated. The first pass already showed PCA-128 (75.6%, deficit 0.0145) against
#     prefix-128 (78.7%, 0.0470) at identical d -- but those two also differ in quality, which
#     is the confound these intermediate points exist to break.
set -u
# pipefail is load-bearing here: every stage is written `cmd ... | grep ... || log FAILED`,
# and without it the guard reads grep's or tail's exit status, not python's. tail always
# exits 0, so those guards could never fire at all -- including the ones around the
# battery and ledger rebuilds, which produce every certificate the paper cites.
set -o pipefail
cd /data/prusek/SUJBOT_benchmarks
E="HF_HOME=/data/prusek/SUJBOT_benchmarks/data/hf_cache PYTHONPATH=src:scripts"
VENV=.venv/bin/python
CE=nemotron-colembed-v2-8b
ORDER=(finance_fr finance_en computer_science hr energy industrial pharmaceuticals physics)
log() { echo "$(date '+%m-%d %H:%M:%S') $*"; }

# ---------------------------------------------------------------- (1) truncation dose-response
# r1_grid picks its operator family by native dim, and only 4096 and 128 exist. These widths
# need nothing fit-dependent -- `full` and `bin` are the whole comparison -- so add minimal
# families rather than a full operator grid.
$VENV - <<'PY'
import yaml
p = "configs/r1_grid.yaml"
g = yaml.safe_load(open(p))
added = []
for d in (2048, 1024, 512, 256):
    if str(d) not in g["families"]:
        g["families"][str(d)] = {"binary": [{"pca": 0}], "pools": [[0.5]]}
        added.append(d)
if added:
    yaml.safe_dump(g, open(p, "w"), sort_keys=False)
print("added families:", added or "none needed")
PY

for W in 2048 1024 512 256; do
  M=$CE-t$W
  if [ ! -d "data/index/vidore_v3/$M/image" ]; then
    log "=== slicing cache to width $W"
    env $E $VENV -u scripts/r1_make_trunc_cache.py --src-model $CE --dataset vidore_v3 \
      --width $W 2>&1 | tail -2 || log "!! FAILED slice $W"
  fi
  CACHE=()
  for s in "${ORDER[@]}"; do CACHE+=(--cache-dir "data/index/vidore_v3/$M/image/mv_subset_$s"); done
  DIRS=$(IFS=,; echo "${CACHE[*]//--cache-dir /}")
  log "=== usable width at $W"
  env $E $VENV scripts/r1_usable_width.py "${CACHE[@]}" --label "$M" --n-pages 200 2>&1 | tail -2
  log "=== retrieval at $W (full, bin) on the wide tier"
  env $E $VENV -u scripts/r1_grid.py --transform-workers 12 \
    --model "$M" --dataset vidore_v3 --point all --seed s0 \
    --fit-tag vidore19000s0-colembed --device cuda --only full,bin \
    --queries-npz "data/index/vidore_v3/$M/_queries_english.npz" \
    "${CACHE[@]}" 2>&1 | grep -E "^\[ok\]|Error" || log "!! FAILED grid $W"
done

# ------------------------------------------------- (2) decouple usable width from nominal d
log "=== fitting PCA bases at 192 and 160"
CE_CACHE=()
for s in "${ORDER[@]}"; do CE_CACHE+=(--cache-dir "data/index/vidore_v3/$CE/image/mv_subset_$s"); done
env $E $VENV -u scripts/r1_fit.py "${CE_CACHE[@]}" --fit-tag vidore19000s0-colembed \
  --pca-dims 192 160 2>&1 | tail -3 || log "!! FAILED fit"

$VENV - <<'PY'
import yaml
p = "configs/r1_grid.yaml"
g = yaml.safe_load(open(p))
f = g["families"]["4096"]
for d in (192, 160):
    if d not in f["pca_dims"]:
        f["pca_dims"].append(d)
    if not any(b.get("pca") == d for b in f["binary"]):
        f["binary"].append({"pca": d})
yaml.safe_dump(g, open(p, "w"), sort_keys=False)
print("4096 family pca_dims ->", f["pca_dims"])
PY

log "=== retrieval for the PCA rotations at 192 and 160"
env $E $VENV -u scripts/r1_grid.py --transform-workers 12 \
  --model $CE --dataset vidore_v3 --point all --seed s0 \
  --fit-tag vidore19000s0-colembed --device cuda \
  --only pca192,bin-pca192,pca160,bin-pca160 \
  --queries-npz "data/index/vidore_v3/$CE/_queries_english.npz" \
  "${CE_CACHE[@]}" 2>&1 | grep -E "^\[ok\]|Error" || log "!! FAILED pca grid"

log "=== C13_DONE"
