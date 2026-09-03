#!/usr/bin/env python3
"""Turn a measured usable width into the pre-registered prediction file, mechanically.

WHY THIS EXISTS, AND WHY IT IS COMMITTED BEFORE ANY WIDTH IS MEASURED.

The campaign scripts refuse to score until a prediction file exists, which is what makes the
descriptor claim evidence rather than a story told afterwards. Until now that file was written
by hand, so the chain stopped dead between the embed and the scoring and waited for a human --
and a human reading the number before writing the prediction is exactly the freedom the
pre-registration is supposed to remove, even when nobody abuses it.

This script removes both problems at once. It reads the measured width out of
``usable_width.json``, applies the three-way branch of the RULE file verbatim, and writes the
prediction. There is no argument to it that can change the verdict: the thresholds are
constants here, the same 59 / 67 the rule names, and the only input is a number this script
does not produce. Committing it BEFORE the index exists means git can prove the mapping from
width to prediction was fixed in advance, which is the same guarantee the RULE file itself
carries and the reason both are committed rather than merely written.

    python scripts/_c19_file_prediction.py --label nemotron-colembed-v2-4b \
        --rule runs/r1_cert/PREREGISTRATION_colembed4b_RULE.md \
        --out runs/r1_cert/PREREGISTRATION_colembed4b.md

Refuses to overwrite an existing prediction: a re-run after the width moved would silently
replace a filed prediction with a better-informed one, which is the failure this whole
apparatus exists to prevent.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

# The rule's band, as constants, so this file can be diffed against the RULE text. Both
# thresholds are inclusive of the band: u < LO is wide, u > HI is narrow, anything else is the
# crossing band where the rule declines to predict a verdict.
BAND_LO = 59.0
BAND_HI = 67.0
# The band branch predicts a deficit this far from the margin, and the margin is the paper's.
MARGIN = 0.01
BAND_TOL = 0.005


def classify(usable_pct: float) -> tuple[str, str]:
    """(regime, the prediction it licenses) -- the RULE file's three branches, verbatim."""
    if usable_pct < BAND_LO:
        return "WIDE", (
            f"8x binarization CERTIFIES on ViDoRe at high power: its deficit against this "
            f"checkpoint's own uncompressed index stays below the {MARGIN} nDCG@10 margin and "
            f"the pre-registered one-sided non-inferiority null is rejected at alpha = 0.05."
        )
    if usable_pct > BAND_HI:
        return "NARROW", (
            "8x binarization DOES NOT certify, and nothing beyond roughly 2-4x does either."
        )
    return "BAND", (
        f"The crossing band. Predict a deficit within +-{BAND_TOL} of the {MARGIN} margin "
        f"(i.e. {MARGIN - BAND_TOL} to {MARGIN + BAND_TOL}) and record the verdict as genuinely "
        f"undetermined: neither outcome falsifies the descriptor."
    )


def falsifier(regime: str) -> str:
    if regime == "WIDE":
        return (
            f"This checkpoint reads below {BAND_LO}% and FAILS to certify 8x binarization. "
            "That is the descriptor's primary falsifier and it is recorded as one."
        )
    if regime == "NARROW":
        return (
            f"This checkpoint reads above {BAND_HI}% and certifies 8x binarization anyway. "
            "That is the descriptor's primary falsifier and it is recorded as one."
        )
    return (
        f"The deficit lands further than {BAND_TOL} from the margin in either direction "
        f"(below {MARGIN - BAND_TOL} or above {MARGIN + BAND_TOL}). That falsifies the band's "
        "calibration off ColEmbed's truncation ladder, which is the weaker of the two failures "
        "the rule names."
    )


def render(label: str, rec: dict, rule_path: str, regime: str, prediction: str) -> str:
    u = rec["usable_width_pct"]
    return f"""# Pre-registered prediction for `{label}` -- filed before any retrieval score exists

Written by `scripts/_c19_file_prediction.py`, which applies
`{Path(rule_path).name}` mechanically and was itself committed before this checkpoint's index
existed. The measured width below is the only input; the mapping from it to the prediction was
fixed in advance and is not editable here.

Filed {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}.

## The reading

Measured by `scripts/r1_usable_width.py` on 200 int8-cached ViDoRe pages, seed 0 -- the same
script, sample size, seed and substrate as every row of the paper's encoder table.

| quantity | value |
|---|---|
| nominal width `d` | {rec['d_nominal']} |
| tokens in the fit sample | {rec['n_tokens']:,} |
| `k90` (directions holding 90% of energy, top direction dropped) | {rec['k90_no_top1']} |
| **usable width** | **{u}%** |
| share of energy in the top eigendirection | {rec['lambda_top1_share']:.3f} |

## The regime this licenses

**{u}% falls in the {regime} branch** ({'u < ' + str(BAND_LO) if regime == 'WIDE' else ('u > ' + str(BAND_HI) if regime == 'NARROW' else f'{BAND_LO} <= u <= {BAND_HI}')}%).

{prediction}

## What would falsify it

{falsifier(regime)}

## The two side predictions the rule also makes

* **Ordering.** deficit(EigQ-3) < deficit(EigQ-2) < deficit(EigQ-1), monotone in bits per
  coordinate. It has held on every encoder tested so far.
* **Corpus.** The ViDoRe and MMDocIR verdicts agree on the *regime*. Recipes sitting on the
  margin may flip; under the buffer rule a certificate carried at a deficit above 0.003 is the
  one at risk, and pooling is at risk at any deficit.

## What this file does NOT predict

Which operator wins at a matched byte budget, absolute retrieval quality, and where inside its
bin the checkpoint falls. The rule file states why for each.
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True,
                    help="key under which r1_usable_width.py recorded this checkpoint")
    ap.add_argument("--rule", required=True, help="the RULE file this prediction applies")
    ap.add_argument("--out", required=True, help="prediction file to write")
    ap.add_argument("--width-json", default="runs/r1_cert/usable_width.json")
    a = ap.parse_args()

    out = Path(a.out)
    if out.exists():
        # Never overwrite. A second run after a re-measure would replace a filed prediction
        # with a better-informed one, which is precisely what pre-registration forbids.
        print(f"[prereg] {out} already exists -- refusing to overwrite a filed prediction.")
        return 0

    rule = Path(a.rule)
    if not rule.exists():
        print(f"[prereg] RULE file missing: {rule}", file=sys.stderr)
        return 2

    widths = json.loads(Path(a.width_json).read_text())
    if a.label not in widths:
        print(f"[prereg] no width recorded under {a.label!r} in {a.width_json}; "
              f"have {sorted(widths)}", file=sys.stderr)
        return 2
    rec = widths[a.label]
    u = float(rec["usable_width_pct"])
    regime, prediction = classify(u)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(a.label, rec, a.rule, regime, prediction))
    print(f"[prereg] {a.label}: usable width {u}% -> {regime} regime -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
