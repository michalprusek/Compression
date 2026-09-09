#!/usr/bin/env python3
"""Non-inferiority p-values for the converse manipulation, OUTSIDE the battery.

Section 5 reports that removing a narrow checkpoint's projection moves its 8x binarization
deficit into (or toward) the wide bin, and gives the deficits. It gave no p-values, so
"lands in the wide bin" rested on the size of a deficit rather than on the test this paper
insists on everywhere else. This computes them, with the same margin, the same permutation
count and the same function the battery uses.

DELIBERATELY OUTSIDE THE BATTERY. Adding three cells would grow the pre-registered family
from 344 to 347 and move the Bonferroni threshold for every other test, after the fact.
These are reported at the nominal level and named as outside, exactly as the ColBERTv2 and
query-language checks are.

    BENCH_CERT_NPERM=100000 python scripts/r1_widening_certificates.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path[:0] = ["scripts", "src"]

PAIRS = [("colmodernvbert-pre", "ColModernVBERT"),
         ("colpali-v1.3-pre", "ColPali"),
         ("colsmol-500m-pre", "ColSmol")]


def main() -> int:
    from r1_cert_tests import noninferiority, per_query
    out = {}
    for label, name in PAIRS:
        full = per_query(f"*_{label}_vidore_v3_image_r1_all_s0_full")[1]
        binz = per_query(f"*_{label}_vidore_v3_image_r1_all_s0_bin")[1]
        rec = noninferiority(full, binz)
        out[label] = {"encoder": name, "deficit": rec["mean_deficit"], "p": rec["p"],
                      "n": len(set(full) & set(binz)),
                      "nominal": rec["p"] < 0.05}
        print(f"  {name:16s} deficit {rec['mean_deficit']:+.4f}  p={rec['p']:.2e}  "
              f"n={out[label]['n']}  {'nominal' if out[label]['nominal'] else 'REFUSED'}")
    Path("runs/r1_cert/widening_certificates.json").write_text(json.dumps(
        {"_meta": {"margin": 0.01, "outside_battery": True,
                   "note": "not added to the 344-test family; reported at the nominal level"},
         "cells": out}, indent=1))
    print("\nwrote runs/r1_cert/widening_certificates.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
