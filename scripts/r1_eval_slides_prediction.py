#!/usr/bin/env python3
"""Score the third-corpus pre-registration against the battery, mechanically.

runs/r1_cert/PREREGISTRATION_slides_corpus.md predicted, per encoder, a REGIME (wide: 8x
binarization certifies under correction; narrow: it does not, and EigQ-3 does), named the
recipes allowed to lapse, and fixed the battery family. This script reads the rebuilt battery
and reports the confusion matrix the review asked for, so the verdict is computed rather than
read off a table by someone who knows what they hoped for.

    python scripts/r1_eval_slides_prediction.py            # after r1_cert_tests.py has run
    python scripts/r1_eval_slides_prediction.py --json-out runs/r1_cert/slides_prediction_eval.json

Exit 0 when every encoder's observed regime matches its prediction; 1 otherwise; 2 when the
battery does not yet contain the slides cells (nothing to evaluate -- said so, not faked).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r1_gen_cert_table import CONTROLS, ratios_from_ledger  # noqa: E402

# (label, slides family, ledger model, ViDoRe reference family, predicted regime,
#  recipes the pre-registration allows to lapse)
PLAN = [
    ("ColEmbed 8B (SDPA)", "slides-ce", "nemotron-colembed-v2-8b-sdpa", "ce-19k", "wide", ["pool50", "pool33", "pool25"]),
    ("NemoRet 3B", "slides-nr", "nemoret-colembed-3b-v1", "nr-19k", "wide", ["eq2", "pool50"]),
    ("4b-v2", "slides-4b", "nemotron-colembed-v2-4b", "c4b-19k", "wide", ["pool50"]),
    ("ColNomic 7B", "slides-cn", "colnomic-multimodal-7b", "wide19k", "narrow", ["eq2", "pool50"]),
    ("ColQwen 3B", "slides-cq", "colqwen25-3b", "cq-19k", "narrow", []),
    ("ColPali 1.3", "slides-cp", "colpali-v1.3", "colpali19k", "narrow", ["pool50"]),
    ("ColModernVBERT", "slides-cmvb", "colmodernvbert", "cmvb-19k", "narrow", ["eq3"]),
]
# The battery is Bonferroni-corrected over its whole family; a certificate is "corrected" when
# p < 0.05 / N. That is what the regime prediction was made about.


def _cells(cert, fam):
    return {k.split("/", 1)[1]: v for k, v in cert.items()
            if k.split("/", 1)[0] == fam and not k.split("/", 1)[1].startswith(CONTROLS)}


def observed_regime(cells, thr, ratio):
    """The pre-registration's LITERAL reading: wide = 8x binarization corrected; narrow =
    binarization not even nominal and the largest corrected ratio <= 4x; anything in between is
    reported as ambiguous, not rounded."""
    b = cells.get("bin")
    if b and b["p"] < thr:
        return "wide"
    corrected = [(m, ratio.get(m, float("nan"))) for m, v in cells.items() if v["p"] < thr]
    best = max((r for _, r in corrected), default=0.0)
    if (b is None or b["p"] >= 0.05) and best <= 4.05:
        return "narrow"
    return "ambiguous"


def regime_by_ratio(cells, thr, ratio):
    """The PAPER's definition, added after the slides battery was read and therefore reported
    beside the literal one, never instead of it: the regime is the band of ratios an encoder
    certifies under correction, whichever operator gets there. wide = some corrected
    certificate at >= 8x; narrow = none above 4x; between = the crossing band."""
    corrected = [ratio.get(m, float("nan")) for m, v in cells.items() if v["p"] < thr]
    best = max((r for r in corrected if r == r), default=0.0)
    if best >= 7.95:
        return "wide", best
    if best <= 4.05:
        return "narrow", best
    return "between", best


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cert", default="runs/r1_cert/noninferiority.json")
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()
    cert = json.loads(Path(a.cert).read_text())
    meta = cert.pop("_meta", {})
    thr = 0.05 / len(cert)
    ratios = ratios_from_ledger()

    have = [p for p in PLAN if _cells(cert, p[1])]
    if not have:
        print(f"battery ({len(cert)} tests) holds no slides cells yet -- nothing to evaluate")
        return 2

    rows, mismatches, mismatches_ratio = [], 0, 0
    print(f"battery {len(cert)} tests at {meta.get('n_perm', '?')} perms; Bonferroni {thr:.2e}\n")
    print(f"{'encoder':20s} {'pred':7s} {'literal':10s} {'by-ratio':8s} {'bin deficit':>12s} {'eq3 deficit':>12s}  {'best corrected':16s} lapses")
    for label, fam, model, ref_fam, pred, may_lapse in PLAN:
        cells = _cells(cert, fam)
        if not cells:
            print(f"{label:20s} {pred:7s} {'(not run)':10s}")
            rows.append({"encoder": label, "predicted": pred, "observed_literal": None, "observed_by_ratio": None})
            continue
        ratio = ratios.get(model, {})
        obs = observed_regime(cells, thr, ratio)
        obs_ratio, best_r = regime_by_ratio(cells, thr, ratio)
        ref = _cells(cert, ref_fam)
        corrected = sorted(((m, ratio.get(m, float("nan"))) for m, v in cells.items() if v["p"] < thr),
                           key=lambda x: -x[1])
        best = f"{corrected[0][0]} {corrected[0][1]:.1f}x" if corrected else "none"
        # a lapse = corrected on the ViDoRe reference, not corrected on slides
        lapsed = [m for m, v in ref.items() if v["p"] < thr and (m not in cells or cells[m]["p"] >= thr)]
        unexpected = [m for m in lapsed if m not in may_lapse]
        bd = cells["bin"]["mean_deficit"] if "bin" in cells else float("nan")
        ed = cells["eq3"]["mean_deficit"] if "eq3" in cells else float("nan")
        flag = "" if obs == pred else "  <-- MISMATCH (literal)"
        flag2 = "" if obs_ratio == pred else "  <-- MISMATCH (by ratio)"
        mismatches += obs != pred
        mismatches_ratio += obs_ratio != pred
        print(f"{label:20s} {pred:7s} {obs:10s} {obs_ratio:8s} {bd:+12.4f} {ed:+12.4f}  {best:16s} "
              f"{','.join(lapsed) or '-'}{' (UNEXPECTED: ' + ','.join(unexpected) + ')' if unexpected else ''}{flag}{flag2}")
        rows.append({"encoder": label, "family": fam, "predicted": pred, "observed_literal": obs,
                     "observed_by_ratio": obs_ratio, "largest_corrected_ratio": best_r,
                     "bin_deficit": bd, "eq3_deficit": ed, "best_corrected": best,
                     "lapsed": lapsed, "unexpected_lapses": unexpected,
                     "cells": {m: {"p": v["p"], "deficit": v["mean_deficit"], "corrected": v["p"] < thr}
                               for m, v in cells.items()}})
    n_obs = sum(1 for r in rows if r["observed_literal"])
    print(f"\nregime confusion, literal (8x binarization corrected / not): {n_obs - mismatches}/{n_obs} match")
    print(f"regime confusion, by largest corrected ratio (the paper's definition): {n_obs - mismatches_ratio}/{n_obs} match")
    if a.json_out:
        Path(a.json_out).write_text(json.dumps({"battery_n": len(cert), "threshold": thr,
                                                "rows": rows, "mismatches_literal": mismatches,
                                                "mismatches_by_ratio": mismatches_ratio}, indent=1))
        print(f"-> {a.json_out}")
    return 1 if mismatches else 0  # exit code follows the LITERAL reading


if __name__ == "__main__":
    raise SystemExit(main())
