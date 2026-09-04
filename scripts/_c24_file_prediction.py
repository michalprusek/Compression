#!/usr/bin/env python3
"""File the pre-registered prediction for a checkpoint from BOTH descriptors, mechanically.

Extends scripts/_c19_file_prediction.py, whose usable-width branch it imports unchanged, with
the second rule of runs/r1_cert/PREREGISTRATION_colsmol_RULE.md: the share of token energy in
the top uncentered eigendirection (the shared-mean direction). Thresholds are constants here so
this file can be diffed against the RULE text; the only input is a measurement this script does
not produce; an existing prediction file is never overwritten.

    python scripts/_c24_file_prediction.py --label colsmol-500m \
        --rule runs/r1_cert/PREREGISTRATION_colsmol_RULE.md \
        --out  runs/r1_cert/PREREGISTRATION_colsmol.md
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _c19_file_prediction import BAND_HI, BAND_LO, classify as classify_width  # noqa: E402

SHARE_WIDE = 0.50    # wide checkpoints read 0.52-0.87
SHARE_NARROW = 0.15  # narrow checkpoints read 0.06-0.13


def classify_share(s: float) -> str:
    if s >= SHARE_WIDE:
        return "WIDE"
    if s <= SHARE_NARROW:
        return "NARROW"
    return "UNDETERMINED"


def regime_text(regime: str) -> str:
    if regime == "WIDE":
        return ("8x binarization CERTIFIES under Bonferroni correction on ViDoRe at 19,252 pages "
                "(deficit below the 0.01 margin, one-sided non-inferiority null rejected).")
    if regime == "NARROW":
        return ("8x binarization DOES NOT certify, nothing beyond roughly 2-4x does, and EigQ-3 "
                "at 2.7x certifies.")
    return "No regime verdict from this descriptor."


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True)
    ap.add_argument("--rule", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--width-json", default="runs/r1_cert/usable_width.json")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        print(f"[prereg] {out} already exists -- refusing to overwrite a filed prediction.")
        return 0
    if not Path(a.rule).exists():
        print(f"[prereg] RULE file missing: {a.rule}", file=sys.stderr)
        return 2
    widths = json.loads(Path(a.width_json).read_text())
    if a.label not in widths:
        print(f"[prereg] no measurement under {a.label!r} in {a.width_json}", file=sys.stderr)
        return 2
    rec = widths[a.label]
    u, s = float(rec["usable_width_pct"]), float(rec["lambda_top1_share"])
    r1, r1_text = classify_width(u)
    r2 = classify_share(s)
    agree = "agree" if r1 == r2 else ("disagree" if r1 in ("WIDE", "NARROW") else "cannot be compared")
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"""# Pre-registered prediction for `{a.label}` -- filed before any retrieval score exists

Written by `scripts/_c24_file_prediction.py`, which applies `{Path(a.rule).name}` mechanically and
was committed before this checkpoint's index existed. The measurement below is the only input.
Filed {stamp}.

## The reading (200 int8 ViDoRe pages, seed 0)

| quantity | value |
|---|---|
| nominal width `d` | {rec['d_nominal']} |
| tokens in the fit sample | {rec['n_tokens']:,} |
| `k90` (top direction dropped) | {rec['k90_no_top1']} |
| **usable width u** | **{u}%** |
| **top-eigendirection share s** | **{s:.3f}** |

## R1, usable width: {r1} ({'u < ' + str(BAND_LO) if r1 == 'WIDE' else ('u > ' + str(BAND_HI) if r1 == 'NARROW' else f'{BAND_LO} <= u <= {BAND_HI}')}%)

{r1_text}

## R2, mean-direction share: {r2} ({'s >= ' + str(SHARE_WIDE) if r2 == 'WIDE' else ('s <= ' + str(SHARE_NARROW) if r2 == 'NARROW' else f'{SHARE_NARROW} < s < {SHARE_WIDE}')})

{regime_text(r2)}

## The primary prediction

The two descriptors **{agree}**. Per the RULE, the paper's claim is tested by R2: **{r2}**.
{'R1 says otherwise; if the checkpoint follows R2, that is the second native checkpoint on which the usable-width threshold does not transfer.' if agree == 'disagree' else ''}

## What would falsify it

A checkpoint R2 calls WIDE that fails to certify 8x binarization, or one R2 calls NARROW that
certifies it. Recorded as a falsification of the mean-direction ordering on a fourth family.

## Side predictions (from the RULE)

deficit(EigQ-3) < deficit(EigQ-2) < deficit(EigQ-1); the slides regime equals the ViDoRe regime,
pooling and margin-sitting recipes allowed to lapse.
""")
    print(f"[prereg] {a.label}: u = {u}% -> R1 {r1}; s = {s:.3f} -> R2 {r2} ({agree}) -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
