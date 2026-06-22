#!/bin/bash
# Self-sequencing PCA-ablation pipeline for the SÚJB ColEmbed dim-reduction study.
# Waits for the matched-truncation grid to free its GPU, then: dumps full-dim query
# patches -> fits the union PCA -> runs all 6 ablation configs (no-center + union @
# 128/256/512). no-center PCA (pca_nocenter.npz) is fitted beforehand on CPU.
set -uo pipefail
cd /data/prusek/SUJBOT_benchmarks
LOG=data/logs
DOCCACHE=data/index/sujb/nemotron-colembed-v2-8b/image/mv_pooled_all
GPU=${GPU:-1}

until grep -qs DT512_EXIT "$LOG/sujb_d512.log"; do sleep 30; done
echo "[abl] matched-truncation grid done -> running ablations on GPU$GPU"

CUDA_VISIBLE_DEVICES=$GPU .venv/bin/python scripts/colembed_dump_query_patches.py \
  --out data/index/sujb/_pca/query_patches.npz > "$LOG/sujb_qdump.log" 2>&1
.venv/bin/python scripts/colembed_pca_fit.py --cache-dir "$DOCCACHE" \
  --extra-npz data/index/sujb/_pca/query_patches.npz \
  --out data/index/sujb/_pca/pca_union.npz --max-dim 512 > "$LOG/sujb_unionfit.log" 2>&1
echo "[abl] union PCA fitted"

for cfg in pcanc128 pcanc256 pcanc512 pcaun128 pcaun256 pcaun512; do
  CUDA_VISIBLE_DEVICES=$GPU .venv/bin/bench run --model "nemotron-colembed-v2-8b-$cfg" \
    --dataset sujb --arm image --scope pooled > "$LOG/sujb_$cfg.log" 2>&1
  echo "${cfg}_EXIT_$?" >> "$LOG/sujb_$cfg.log"
done
echo ABL_ALL_DONE >> "$LOG/sujb_abl_done.log"
echo "[abl] all 6 ablation runs done"
