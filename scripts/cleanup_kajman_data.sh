#!/bin/bash
# Free space under this project's data/ on the GPU host, in tiers, dry-run by default.
#
#   bash scripts/cleanup_kajman_data.sh                 # show what each tier would remove
#   bash scripts/cleanup_kajman_data.sh --apply tier1   # actually remove tier 1
#
# WHY TIERS AND NOT ONE SWEEP. The paper is not submitted (abstract 2026-09-21, full paper
# 2026-10-05) and its battery and ledger are rebuilt FROM the run directories and the fitted
# bases, so a wholesale wipe before submission removes the ability to answer a reviewer. Worse,
# one index here cannot be rebuilt at any price: ColEmbed 8B's ViDoRe cache was embedded under
# flash-attention in an environment that no longer exists, which the paper itself discloses --
# the SDPA re-embed scores 0.6348 against its published 0.6349 and is a different substrate.
# Deleting it would make the headline certificate's substrate unrecoverable.
#
# REFUSES TO RUN WHILE A CAMPAIGN IS LIVE. Every tier reads indexes that a running job may be
# scanning.
set -u
cd /data/prusek/SUJBOT_benchmarks
IDX=data/index
APPLY=""; TIER=""
while [ $# -gt 0 ]; do
  case "$1" in
    --apply) APPLY=1; TIER=${2:?--apply needs a tier}; shift 2 ;;
    *) echo "unknown arg $1"; exit 2 ;;
  esac
done

live=$(pgrep -u "$USER" -f 'scripts/(r1_|_c[0-9])' | wc -l)
if [ "$live" -gt 0 ] && [ -n "$APPLY" ]; then
  echo "REFUSING: $live campaign process(es) still running; they scan these indexes."
  pgrep -u "$USER" -af 'scripts/(r1_|_c[0-9])' | cut -c1-100 | sed 's/^/  /'
  exit 2
fi

show () { # tier-name  note  paths...
  local name=$1 note=$2; shift 2
  local total=0 sz
  echo; echo "=== $name"; echo "    $note"
  for p in "$@"; do
    [ -e "$p" ] || continue
    sz=$(du -sk "$p" 2>/dev/null | cut -f1); total=$((total + sz))
    printf "      %8s  %s\n" "$(du -sh "$p" | cut -f1)" "$p"
  done
  printf "    ---- %s total: %s GB\n" "$name" "$((total / 1024 / 1024))"
  if [ -n "$APPLY" ] && [ "$TIER" = "$name" ]; then
    echo "    REMOVING..."
    for p in "$@"; do [ -e "$p" ] && rm -rf "$p" && echo "      removed $p"; done
  fi
}

# ---- tier1: nothing here costs GPU time to restore -------------------------------------------
# The -f<width> and -t<width> rungs are the same checkpoint with embedding_dim set, i.e. PREFIXES
# of the untruncated fp16 cache -f4096, which tier 1 keeps. Re-materialising any of them is a CPU
# truncation of a cache that is still on disk, not a re-embed.
show tier1 "smoke dirs, a quarantined cache, and ladder rungs that are prefixes of -f4096 (kept)" \
  $IDX/_smoke_* data/quarantine_c5_globorder \
  $IDX/vidore_v3/nemotron-colembed-v2-8b-f2048 \
  $IDX/vidore_v3/nemotron-colembed-v2-8b-f1024 \
  $IDX/vidore_v3/nemotron-colembed-v2-8b-f512 \
  $IDX/vidore_v3/nemotron-colembed-v2-8b-f256 \
  $IDX/vidore_v3/nemotron-colembed-v2-8b-f128 \
  $IDX/vidore_v3/nemotron-colembed-v2-8b-t2048 \
  $IDX/vidore_v3/nemotron-colembed-v2-8b-t1024 \
  $IDX/vidore_v3/nemotron-colembed-v2-8b-t512 \
  $IDX/vidore_v3/nemotron-colembed-v2-8b-t256

# ---- tier2: regenerable, but only by spending GPU hours --------------------------------------
show tier2 "fp16 substrate twins: re-embeddable, roughly a GPU-day each for the two large ones" \
  $IDX/vidore_v3/nemoret-colembed-3b-v1-fp16 \
  $IDX/vidore_v3/nemotron-colembed-v2-8b-fp16 \
  $IDX/vidore_v3/nemotron-colembed-v2-4b-fp16

# ---- tier3: needed while the paper is open ---------------------------------------------------
show tier3 "the size sweep's distractor pool -- delete only once no 40k/150k number will be recomputed" \
  $IDX/r1_distractors

# ---- never ------------------------------------------------------------------------------------
echo; echo "=== NEVER (not listed above, and deliberately not scriptable here)"
cat <<'NOTE'
      data/index/vidore_v3/nemotron-colembed-v2-8b   ColEmbed 8B under flash-attention.
                                                     The paper states this environment cannot be
                                                     reproduced; the SDPA twin is a DIFFERENT
                                                     substrate (0.6348 vs 0.6349). Irreplaceable.
      data/index/_r1_fits                            every PCA / spectral / PQ / ResQ basis a
                                                     published cell was scored through. A fit
                                                     file was already overwritten once here and
                                                     cost a published row its reproducibility.
      data/index/_anchor                             the reproduced published anchors.
      data/logs                                      campaign logs the PAPER_LOG cites.
      runs/                                          (outside data/) the run dirs the ledger,
                                                     the battery and the per-query exports are
                                                     all rebuilt from.
NOTE
echo
df -BG --output=target,size,avail /data | tail -1
[ -z "$APPLY" ] && echo && echo "dry run. Re-run with --apply <tier> to remove one tier."
