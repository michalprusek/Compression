#!/usr/bin/env python3
"""Largest deficit buffer under which a certificate transferred, on our data.

The paper's operating rule says "certify per checkpoint and ship the recipe with the
checkpoint", but four released-encoder recipes plus one truncation control changed verdict
between ViDoRe at 19k and MMDocIR. The defence in Sec. 6 is that the *regime* held. This
script asks the constructive version of the question a reviewer asks next: is there a
buffer b such that every recipe certified with a point deficit <= b on one corpus was still
certified on the other?

Two axes are checked, because a rule that only survives the corpus change is half a rule:

  corpus : ViDoRe high-power 19k   -> MMDocIR high-power
  scale  : ViDoRe high-power 19k   -> ViDoRe high-power 150k

Only the main grid is considered (tag_suffix == ""), which excludes the fit-size and
basis-transfer ablations; those vary the fit, not the corpus, so a flip there would not be
evidence about either axis. The `full` reference rows carry no deficit and drop out.

ViDoRe's high-power 19k tier is recorded under two point labels, "all" and "wide19k" (a
point alias added in the 2026-07-29 ledger rebuild so wide19k methods pair against the
"all" full run). Both are read as the same tier, "all" winning when a recipe carries both.

Usage:  python scripts/r1_buffer_rule.py [--csv runs/r1_frontier.csv]
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict

# Pooling is treated separately, not excluded silently: how far a page compresses into fewer
# tokens is a fact about layout, so a corpus change is expected to move it. The paper says so
# in Sec. 6, and the buffer only makes sense as a rule if that exemption is stated up front.
POOLING_PREFIX = "pool"


def tier(row: dict) -> str | None:
    """Map a ledger row onto a high-power tier, or None if it is not one."""
    if row["dataset"] == "mmdocir" and row["point"] == "all":
        return "mmdocir"
    if row["dataset"] == "vidore_v3" and row["point"] in ("all", "wide19k"):
        return "vidore19k"
    if row["dataset"] == "vidore_v3" and row["point"] == "wide150k":
        return "vidore150k"
    return None


def load(csv_path: str) -> dict[tuple[str, str], dict[str, tuple[float, bool]]]:
    table: dict[tuple[str, str], dict[str, tuple[float, bool]]] = defaultdict(dict)
    with open(csv_path, newline="") as fh:
        for row in csv.DictReader(fh):
            if row["tag_suffix"] or row["method"] == "full" or not row["mean_diff"]:
                continue
            t = tier(row)
            if t is None:
                continue
            key = (row["model"], row["method"])
            # A recipe can appear under both point labels of the same tier; prefer "all".
            if t in table[key] and row["point"] != "all":
                continue
            table[key][t] = (float(row["mean_diff"]), row["noninferior"] == "True")
    return table


def transfers(table, src: str, dst: str):
    """Recipes certified on `src` and also run on `dst`, as (key, src_deficit, dst_deficit, held)."""
    out = []
    for key, cells in table.items():
        if src not in cells or dst not in cells:
            continue
        src_def, src_cert = cells[src]
        if not src_cert:
            continue
        dst_def, dst_cert = cells[dst]
        out.append((key, src_def, dst_def, dst_cert))
    return sorted(out, key=lambda x: x[1])


def report(name: str, pairs) -> dict[str, float | int]:
    flips = [p for p in pairs if not p[3]]
    non_pool_flips = [p for p in flips if not p[0][1].startswith(POOLING_PREFIX)]
    print(f"\n=== {name}: {len(pairs)} certified recipes carried over, {len(flips)} flipped ===")
    for (model, method), sd, dd, held in pairs:
        mark = "" if held else ("  FLIP" if not method.startswith(POOLING_PREFIX) else "  FLIP(pool)")
        print(f"  {model:30s} {method:14s} {sd:+.4f} -> {dd:+.4f}{mark}")
    stats = {
        "n_carried": len(pairs),
        "n_flips": len(flips),
        "min_flip_any": min((p[1] for p in flips), default=float("nan")),
        "min_flip_nonpool": min((p[1] for p in non_pool_flips), default=float("nan")),
    }
    print(f"  smallest flipping deficit, any operator : {stats['min_flip_any']:.4f}")
    print(f"  smallest flipping deficit, no pooling   : {stats['min_flip_nonpool']:.4f}")
    return stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="runs/r1_frontier.csv")
    args = ap.parse_args()

    table = load(args.csv)
    corpus = report("corpus axis, ViDoRe 19k -> MMDocIR", transfers(table, "vidore19k", "mmdocir"))
    scale = report("scale axis, ViDoRe 19k -> ViDoRe 150k", transfers(table, "vidore19k", "vidore150k"))

    # The buffer is the largest value that would have held on BOTH axes: strictly below the
    # smallest deficit at which a certificate failed to transfer. Reported to three decimals
    # because the margin itself is quoted as 0.01 and a buffer finer than 0.001 would claim a
    # resolution 5 flips cannot support.
    worst_any = min(corpus["min_flip_any"], scale["min_flip_any"])
    worst_nonpool = min(corpus["min_flip_nonpool"], scale["min_flip_nonpool"])
    b_any = int(worst_any * 1000) / 1000
    b_nonpool = int(worst_nonpool * 1000) / 1000

    print("\n=== buffer rule ===")
    print(f"smallest non-transferring deficit, all operators : {worst_any:.4f}  -> b = {b_any:.3f}")
    print(f"smallest non-transferring deficit, pooling exempt: {worst_nonpool:.4f}  -> b = {b_nonpool:.3f}")
    print(f"total certified recipes carried over both axes   : "
          f"{corpus['n_carried'] + scale['n_carried']} "
          f"({corpus['n_flips'] + scale['n_flips']} flips)")
    # How many certificates the buffer actually vouches for: a rule that covers two recipes is
    # not a rule. Counted over both axes, pooling exempt, at or below b.
    covered = [p for src, dst in (("vidore19k", "mmdocir"), ("vidore19k", "vidore150k"))
               for p in transfers(table, src, dst)
               if not p[0][1].startswith(POOLING_PREFIX) and p[1] <= b_nonpool]
    n_held = sum(1 for p in covered if p[3])
    print(f"certificates covered by b = {b_nonpool:.3f} (pooling exempt): {n_held}/{len(covered)} held")

    print("\nLaTeX macros:")
    print(f"\\newcommand{{\\bufferB}}{{{b_nonpool:.3f}}}")
    print(f"\\newcommand{{\\bufferPoolFlip}}{{{worst_any:.4f}}}")
    print(f"\\newcommand{{\\bufferCovered}}{{{len(covered)}}}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
