#!/usr/bin/env python3
"""Is a head-less binarized index smaller AND better than the one the vendor shipped?

Section 5 shows that removing a narrow checkpoint's projection moves it into the wide regime.
That is a mechanism. This asks the deployment question the mechanism implies: a backbone hidden
state binarized costs d_backbone/8 bytes per token, against 128 bytes for the shipped
128-dimensional index at int8. For a 768-dimensional backbone that is 96 bytes, a QUARTER LESS
than the index its vendor ships -- and the head-less index also scores higher.

So this pairs, per query, the head-less binarized index against the shipped index at full
precision, and runs the same one-sided permutation test the battery uses, here for SUPERIORITY
(margin 0) rather than non-inferiority. Reported outside the battery, like every other check
that is not one of its 344 cells.

    BENCH_CERT_NPERM=100000 python scripts/r1_headless_vs_shipped.py
"""
from __future__ import annotations

import json, os, sys
from pathlib import Path

sys.path[:0] = ["scripts", "src"]

# (-pre label, parent label, backbone width, shipped head width)
PAIRS = [("colmodernvbert-pre", "colmodernvbert", 768, 128, "ColModernVBERT"),
         ("colsmol-500m-pre", "colsmol-500m", 960, 128, "ColSmol"),
         ("colpali-v1.3-pre", "colpali-v1.3", 2048, 128, "ColPali"),
         ("colnomic-multimodal-7b-pre", "colnomic-multimodal-7b", 3584, 128, "ColNomic")]


def main() -> int:
    import numpy as np
    from r1_cert_tests import per_query, perm_p

    n_perm = int(os.environ.get("BENCH_CERT_NPERM", 100_000))
    rng = np.random.default_rng(0)
    out = {}
    for pre, parent, dbb, dhead, name in PAIRS:
        headless = per_query(f"*_{pre}_vidore_v3_image_r1_all_s0_bin")[1]
        shipped = per_query(f"*_{parent}_vidore_v3_image_r1_all_s0_full")[1]
        uids = sorted(set(headless) & set(shipped))
        assert len(uids) > 1000, f"{name}: only {len(uids)} shared queries"
        d = np.array([headless[u] - shipped[u] for u in uids])   # positive = head-less wins
        obs = d.mean()
        # One-sided sign-flip test of H0: mean <= 0, the same reference distribution the
        # battery uses, so the p means what every other p in the paper means.
        flips = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
        null = (flips * d).mean(axis=1)
        p = perm_p(int((null >= obs).sum()), n_perm)
        b_headless, b_shipped = dbb / 8, dhead      # bytes/token: 1 bit vs int8
        out[name] = {"gain": float(obs), "p": float(p), "n": len(uids),
                     "bytes_headless": b_headless, "bytes_shipped": b_shipped,
                     "byte_ratio": b_headless / b_shipped}
        print(f"  {name:16s} gain {obs:+.4f}  p={p:.2e}  n={len(uids)}  "
              f"{b_headless:.0f} B/token vs {b_shipped:.0f} shipped ({b_headless/b_shipped:.2f}x)")
    Path("runs/r1_cert/headless_vs_shipped.json").write_text(json.dumps(
        {"_meta": {"test": "one-sided paired sign-flip for superiority, margin 0",
                   "n_perm": n_perm, "outside_battery": True}, "cells": out}, indent=1))
    print("\nwrote runs/r1_cert/headless_vs_shipped.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
