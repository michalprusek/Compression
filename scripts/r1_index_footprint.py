#!/usr/bin/env python3
"""Uncompressed index footprint per encoder, and the ratio to a dense bi-encoder index.

The introduction opens on how much a late-interaction index costs, and that sentence had gone
stale: its "16--381x" range predates NemoRet, whose Eagle2 tiling emits roughly 2.3x more tokens
per page than ColEmbed and therefore carries the largest index in the study despite being
narrower. The range and the absolute footprints must come from the same place, so this script
prints both from the ledger.

The dense reference is the 4,096-dimensional single-vector bi-encoder of Sec. 7, 8,192 B/page
(one fp16 vector), which is what the `dense` rows of the ledger record.

Usage:  python scripts/r1_index_footprint.py [--csv runs/r1_frontier.csv] [--pages 150253]
"""

from __future__ import annotations

import argparse
import csv
import sys

DENSE_BYTES_PAGE = 8192.0  # 4,096-d fp16 single vector; the `dense` rows carry this exactly.

# Display names of the eleven released checkpoints, in the order the storage table lists them.
LABELS = {
    "nemotron-colembed-v2-8b": "ColEmbed (4096-d)",
    "nemoret-colembed-3b-v1": "NemoRet (3072-d)",
    "nemotron-colembed-v2-4b": "4b-v2 (2560-d)",
    "tomoro-colqwen3-8b": "Tomoro-8B (320-d)",
    "tomoro-colqwen3-4b": "Tomoro-4B (320-d)",
    "colnomic-multimodal-7b": "ColNomic (128-d)",
    "colnomic-multimodal-3b": "ColNomic-3B (128-d)",
    "colqwen25-3b": "ColQwen (128-d)",
    "colpali-v1.3": "ColPali (128-d)",
    "colmodernvbert": "ColModernVBERT (128-d)",
    "colsmol-500m": "ColSmol (128-d)",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="runs/r1_frontier.csv")
    ap.add_argument("--pages", type=int, default=150253,
                    help="corpus size the introduction quotes absolute footprints at")
    args = ap.parse_args()

    # Take the LARGEST uncompressed footprint each encoder reaches on ViDoRe: pages differ in
    # token count, so a small pool can read lower than the full corpus, and the introduction
    # quotes the sweep's end.
    per_page: dict[str, float] = {}
    with open(args.csv, newline="") as fh:
        for row in csv.DictReader(fh):
            if row["method"] != "full" or row["dataset"] != "vidore_v3" or not row["bytes_page"]:
                continue
            if row["model"] not in LABELS or row["tag_suffix"].strip():
                continue
            b = float(row["bytes_page"])  # the ledger stores bytes/page
            per_page[row["model"]] = max(per_page.get(row["model"], 0.0), b)

    print(f"dense reference: {DENSE_BYTES_PAGE:.0f} B/page "
          f"= {DENSE_BYTES_PAGE * args.pages / 1e9:.1f} GB at {args.pages:,} pages\n")
    print(f"{'encoder':20s} {'KB/page':>9s} {'MB/page':>8s} {'x dense':>8s} {'GB @ pages':>11s}")
    ratios = {}
    for model, label in LABELS.items():
        assert model in per_page, f"no uncompressed ViDoRe row for {model}"
        b = per_page[model]
        ratios[model] = b / DENSE_BYTES_PAGE
        print(f"{label:20s} {b / 1024:9.1f} {b / 1024 ** 2:8.2f} {ratios[model]:8.1f} "
              f"{b * args.pages / 1e9:11.1f}")

    lo_model = min(ratios, key=ratios.get)
    hi_model = max(ratios, key=ratios.get)
    print(f"\nrange over the {len(ratios)} encoders: {ratios[lo_model]:.0f}x ({LABELS[lo_model]}) "
          f"to {ratios[hi_model]:.0f}x ({LABELS[hi_model]})")
    print("\nLaTeX macros:")
    print(f"\\newcommand{{\\ratioLo}}{{{ratios[lo_model]:.0f}}}")
    print(f"\\newcommand{{\\ratioHi}}{{{ratios[hi_model]:.0f}}}")
    print(f"\\newcommand{{\\ppLo}}{{{per_page[lo_model] / 1024:.0f}}}")
    print(f"\\newcommand{{\\ppHi}}{{{per_page[hi_model] / 1024 ** 2:.1f}}}")
    for m, name in (("colnomic-multimodal-7b", "gbNarrow"), ("nemotron-colembed-v2-8b", "gbWide")):
        print(f"\\newcommand{{\\{name}}}{{{per_page[m] * args.pages / 1e9:.0f}}}")
    print(f"\\newcommand{{\\gbDense}}{{{DENSE_BYTES_PAGE * args.pages / 1e9:.1f}}}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
