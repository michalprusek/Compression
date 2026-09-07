#!/usr/bin/env python3
"""Refuse a residual codec that is present but not usable. Exit 1 if anything is wrong.

The campaign used to sanity-check exactly one checkpoint's codec, inside the smoke stage, with
the token width hard-coded to 128 so it could not have been reused for the 320-dimensional or
wide arms. Every checkpoint gets the same check here, and the width is read from the codec.

What it catches, all of which a fit reports as a success:

  * a collapsed grid level -- the codec pays for bits it cannot spend;
  * a fit that memorized its sample -- the held-out residual far larger than the in-sample one,
    which makes every coordinate saturate in an outer bucket at scoring time and reduces the
    codec to plain vector quantization at the full bit cost;
  * centroids nothing generalizes to -- a 10-bit identifier carrying under 3 bits;
  * a codec fitted for another checkpoint, corpus or page subset, which loads as a clean matmul.

    python scripts/r1_check_resq_codec.py --model colnomic-multimodal-7b --bits 2,1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

MAX_HELDOUT_RATIO = 1.5
MIN_CENTROID_COVERAGE = 0.5


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", default="vidore_v3")
    ap.add_argument("--point", default="all")
    ap.add_argument("--bits", default="2,1")
    ap.add_argument("--k", type=int, default=1024)
    ap.add_argument("--fits-root", default="data/index")
    a = ap.parse_args()

    bad = []
    for b in (int(x) for x in a.bits.split(",") if x.strip()):
        stem = Path(a.fits_root) / a.dataset / a.model / "_r1_fits" / f"resq_k{a.k}_b{b}"
        j = stem.with_suffix(".json")
        if not j.exists() or not stem.with_suffix(".npz").exists():
            bad.append(f"b={b}: codec or its metadata is missing ({stem})")
            continue
        m = json.loads(j.read_text())
        checks = [
            ("collapsed grid levels", m.get("dead_levels") == 0, m.get("dead_levels")),
            ("wrong K", m.get("k") == a.k, m.get("k")),
            ("wrong bit width", m.get("bits") == b, m.get("bits")),
            ("fitted for another checkpoint", m.get("model") == a.model, m.get("model")),
            ("fitted on another corpus", m.get("dataset") == a.dataset, m.get("dataset")),
            ("fitted on another page subset", m.get("point") == a.point, m.get("point")),
            ("not the pre-registered sample",
             (m.get("fit_pages"), m.get("fit_seed")) == (200, 0),
             (m.get("fit_pages"), m.get("fit_seed"))),
            ("memorized its fit sample",
             (m.get("heldout_ratio") or 9e9) < MAX_HELDOUT_RATIO, m.get("heldout_ratio")),
            ("centroids do not generalize",
             (m.get("centroid_coverage") or 0) > MIN_CENTROID_COVERAGE, m.get("centroid_coverage")),
        ]
        for name, ok, got in checks:
            if not ok:
                bad.append(f"b={b}: {name} (got {got!r})")
        if not any(f.startswith(f"b={b}:") for f in bad):
            print(f"  codec OK {a.model} b={b}: d={m['d']} "
                  f"held-out {m['heldout_ratio']:.2f}x coverage {m['centroid_coverage']:.0%}")

    for f in bad:
        print(f"  !! {f}", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
