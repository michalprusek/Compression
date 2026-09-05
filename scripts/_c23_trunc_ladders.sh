#!/bin/bash
# C23: prefix-truncation ladders on NemoRet and 4b-v2, pre-registered in
# runs/r1_cert/PREREGISTRATION_trunc_ladders.md (this script refuses to start without it).
#
# Same protocol as ColEmbed's ladder (_c17_fp16_ladder.sh): slice the int8 ViDoRe-19k cache to
# width W at fp16 (query dump sliced identically), score full and 8x binarization on the slice,
# read the rung's usable width on the INT8 substrate from the source cache (--prefix-width), and
# delete the fp16 slice before the next width -- NemoRet's full-width fp16 slice alone is ~200 GB
# and /data has ~330 GB free. Idempotent: a width whose two run dirs exist is skipped.
#
#   bash scripts/_c23_trunc_ladders.sh smoke nemotron-colembed-v2-4b:128
#   bash scripts/_c23_trunc_ladders.sh run   nemotron-colembed-v2-4b nemoret-colembed-3b-v1
set -u -o pipefail
cd /data/prusek/SUJBOT_benchmarks
export HF_HOME=/data/prusek/SUJBOT_benchmarks/data/hf_cache
export BENCH_DATA_ROOT=/data/prusek/SUJBOT_benchmarks/data
export PYTHONPATH=src:scripts
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=${GPU:-0}
PY=.venv/bin/python
PREREG=runs/r1_cert/PREREGISTRATION_trunc_ladders.md   # the 1B ladder's own file: PREREGISTRATION_trunc_ladder_nemoret1b.md
log () { echo "$(date '+%m-%d %H:%M:%S') [C23] $*"; }
[ -f "$PREREG" ] || { log "REFUSING: $PREREG missing. File the prediction before scoring."; exit 2; }
MODE=${1:-run}; shift || true
declare -A WIDTHS FIT DIM
WIDTHS[nemotron-colembed-v2-4b]="2560 1280 640 320 160 128"; FIT[nemotron-colembed-v2-4b]=vidore19000s0-colembed4b; DIM[nemotron-colembed-v2-4b]=2560
WIDTHS[nemoret-colembed-3b-v1]="3072 1536 768 384 192 128"; FIT[nemoret-colembed-3b-v1]=vidore19000s0-nemoret;    DIM[nemoret-colembed-3b-v1]=3072
# C23b (2026-09-05): the fourth ladder, NemoRet 1B (2,048-d). No 2048 grid family exists, so its
# rungs use the 3072 family (full and bin are identical across families).
WIDTHS[nemoret-colembed-1b-v1]="2048 1024 512 256 192 128"; FIT[nemoret-colembed-1b-v1]=vidore19000s0-nemoret;    DIM[nemoret-colembed-1b-v1]=2048
declare -A FAMILY; FAMILY[nemoret-colembed-1b-v1]=3072
mkdir -p data/logs; echo $$ > data/logs/c23_ladders.pid
for spec in "$@"; do
  M=${spec%%:*}; WS=${WIDTHS[$M]:-}
  [ -n "$WS" ] || { log "unknown model $M"; exit 2; }
  [ "$spec" != "$M" ] && WS=${spec#*:}
  SRC=data/index/vidore_v3/$M/image/mv_pooled_all
  [ -d "$SRC" ] || { log "REFUSING: no source cache $SRC"; exit 2; }
  SRC_MB=$(du -sm "$SRC" | cut -f1)
  for W in $WS; do
    F=$M-f$W
    if ls -d runs/*_${F}_vidore_v3_image_r1_all_s0_bin >/dev/null 2>&1 && \
       ls -d runs/*_${F}_vidore_v3_image_r1_all_s0_full >/dev/null 2>&1; then
      log "skip $F: run dirs exist"; continue
    fi
    NEED_MB=$(( SRC_MB * 2 * W / DIM[$M] + 20000 ))
    FREE_MB=$(df -m --output=avail /data | tail -1 | tr -dc 0-9)
    [ "$FREE_MB" -ge "$NEED_MB" ] || { log "REFUSING $F: need ${NEED_MB}M, free ${FREE_MB}M"; exit 3; }
    [ -f configs/models/$F.yaml ] || sed -e "s/^name: .*/name: $F/" -e "s/native_dim: ${DIM[$M]}/native_dim: $W/" \
        configs/models/$M.yaml > configs/models/$F.yaml
    log "=== $F: usable width on the int8 substrate (source cache, --prefix-width $W)"
    $PY scripts/r1_usable_width.py --cache-dir "$SRC" --label "$F" --n-pages 200 --prefix-width "$W" 2>&1 | tail -2 \
      || { log "FAILED usable width $F"; exit 1; }
    if [ -n "$(ls data/index/vidore_v3/$F/image/mv_pooled_all/mv_*.npz 2>/dev/null)" ]; then
      log "=== $F: fp16 slice already on disk, not re-slicing"
    else
      log "=== $F: slicing at fp16"
      $PY -u scripts/r1_make_trunc_cache.py --src-model "$M" --dataset vidore_v3 --width "$W" --out-model "$F" --fp16 2>&1 | tail -2 \
        || { log "FAILED slice $F"; exit 1; }
    fi
    log "=== $F: full and 8x binarization on the slice"
    # --family: r1_grid dispatches its method family on the CACHE width, and families exist only
    # for the native widths (128, 2560, 3072, 4096), so an intermediate rung must name its
    # parent's family explicitly; with --only full,bin the two specs are identical in every family.
    GLOG=data/logs/c23_grid_$F.log
    $PY -u scripts/r1_grid.py --transform-workers 12 --model "$F" --dataset vidore_v3 --point all --seed s0 \
      --fit-tag "${FIT[$M]}" --family "${FAMILY[$M]:-${DIM[$M]}}" --device cuda --only full,bin \
      --queries-npz "data/index/vidore_v3/$F/_queries_english.npz" \
      --cache-dir "data/index/vidore_v3/$F/image/mv_pooled_all" > "$GLOG" 2>&1
    rc=$?; grep -E "^\[ok\]" "$GLOG"
    [ $rc -eq 0 ] || { log "FAILED grid $F (exit $rc); last lines:"; tail -8 "$GLOG"; exit 1; }
    log "=== $F: deleting the fp16 slice ($(du -sh data/index/vidore_v3/$F/image | cut -f1))"
    rm -rf "data/index/vidore_v3/$F/image"
  done
done
log "DONE ($MODE)"
