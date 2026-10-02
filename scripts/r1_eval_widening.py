#!/usr/bin/env python3
"""Score the converse manipulation against its pre-registration, mechanically.

`PREREGISTRATION_widening_RULE.md` fixed four things before the pre-projection index existed:
the quality floor, the regime thresholds, P2 (removing the projection moves the checkpoint
TOWARD the wide regime) and P3 (the honest alternative if it does not). This applies them
verbatim. No threshold here is settable from the command line, for the same reason
`_c19_file_prediction.py` has none: the mapping from measurement to verdict was fixed in
advance and must not be re-openable once the measurement exists.

    python scripts/r1_eval_widening.py --label colmodernvbert-pre --parent colmodernvbert
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

# --- the RULE's constants, so this file can be diffed against the RULE text -------------------
FLOOR_FRAC = 0.70          # of the projected parent's uncompressed nDCG@10
WIDE_MAX = 0.002           # 8x binarization deficit at or below this is the wide regime
NARROW_MIN = 0.011         # at or above this is the narrow regime; between is the band edge
P2_MARGIN = 0.0            # P2 asks only that the deficit SHRINK against the parent's


def regime(deficit: float) -> str:
    if deficit <= WIDE_MAX:
        return "WIDE"
    if deficit >= NARROW_MIN:
        return "NARROW"
    return "BAND-EDGE"


def ledger_rows(path: str):
    out = {}
    for r in csv.DictReader(open(path)):
        if r["tag_suffix"] or r["seed"] != "s0" or r["dataset"] != "vidore_v3":
            continue
        if r["point"] not in ("all", "wide19k"):
            continue
        try:
            out[(r["model"], r["method"])] = float(r["ndcg10"])
        except ValueError:
            pass
    return out


def from_logs(paths, label):
    """nDCG per method straight from campaign logs, for cells not yet in the ledger.

    Only lines whose run_name belongs to `label` are read. The first version took the last
    json line per METHOD, whatever checkpoint it came from. On 2026-10-02 the ColNomic-7B run
    logged to its own file while this script was handed the default launcher log, whose last
    lines were ColPali's from 2026-09-07; it printed ColPali-pre's five cells (full 0.4871,
    bin deficit -0.0038) under ColNomic's label. See the note in
    runs/r1_cert/logs/e3_colnomic-7b-pre.log.
    """
    out = {}
    for p in paths:
        if not Path(p).exists():
            continue
        for line in open(p):
            line = line.strip()
            if line.startswith("{") and '"method"' in line:
                d = json.loads(line)
                if f"_{label}_" not in d.get("run_name", ""):
                    continue
                out[d["method"]] = d["ndcg@10"]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True, help="the -pre checkpoint")
    ap.add_argument("--parent", required=True, help="the projected checkpoint it was made from")
    ap.add_argument("--ledger", default="runs/r1_frontier.csv")
    ap.add_argument("--log", action="append", default=[],
                    help="campaign log to read the -pre cells from before a ledger rebuild")
    ap.add_argument("--width-json", default="runs/r1_cert/usable_width.json")
    ap.add_argument("--out", default="runs/r1_cert/widening_eval.json")
    a = ap.parse_args()

    led = ledger_rows(a.ledger)
    pre = from_logs(a.log, a.label)
    if a.log and not pre:
        print(f"note: no scored cell of {a.label} in {a.log}; reading the ledger only")
    for m in ("full", "bin", "eq3", "eq2", "eq1"):
        if m not in pre and (a.label, m) in led:
            pre[m] = led[(a.label, m)]

    missing = [m for m in ("full", "bin") if m not in pre]
    if missing:
        raise SystemExit(f"no {missing} cell for {a.label}; nothing to evaluate")
    par_full, par_bin = led.get((a.parent, "full")), led.get((a.parent, "bin"))
    if par_full is None or par_bin is None:
        raise SystemExit(f"no full/bin ledger rows for the parent {a.parent}")

    floor = FLOOR_FRAC * par_full
    pre_full, pre_bin = pre["full"], pre["bin"]
    informative = pre_full >= floor
    pre_def, par_def = pre_full - pre_bin, par_full - par_bin

    widths = json.loads(Path(a.width_json).read_text())
    wpre, wpar = widths.get(a.label, {}), widths.get(a.parent, {})

    rec = {
        "label": a.label, "parent": a.parent,
        "floor": {"fraction": FLOOR_FRAC, "value": floor, "parent_full": par_full,
                  "pre_full": pre_full, "pct_of_parent": pre_full / par_full,
                  "informative": informative},
        "descriptors": {
            "pre": {"usable_width_pct": wpre.get("usable_width_pct"),
                    "share": wpre.get("lambda_top1_share")},
            "parent": {"usable_width_pct": wpar.get("usable_width_pct"),
                       "share": wpar.get("lambda_top1_share")}},
        "binarization": {"pre_deficit": pre_def, "parent_deficit": par_def,
                         "pre_regime": regime(pre_def), "parent_regime": regime(par_def)},
        "P2_moves_toward_wide": {"holds": pre_def < par_def - P2_MARGIN,
                                 "shrank_by": par_def - pre_def},
        "cells": {m: pre[m] for m in sorted(pre)},
    }
    Path(a.out).write_text(json.dumps(rec, indent=1))

    print(f"=== converse manipulation: {a.label} (from {a.parent}) ===")
    print(f"quality floor  {floor:.4f} = {FLOOR_FRAC:.0%} of the parent's {par_full:.4f}")
    print(f"  uncompressed {pre_full:.4f} = {pre_full / par_full:.0%} of parent"
          f"  -> {'CLEARS, reading counts' if informative else 'BELOW, reading UNINFORMATIVE'}")
    # Not every parent has both descriptors recorded (usable_width.json grew over the study and
    # some early rows predate the share). Print what exists rather than crashing AFTER the
    # artifact has been written, which is what an unguarded format did.
    def _d(rec_, key, fmt):
        v = rec_.get(key)
        return format(v, fmt) if v is not None else "n/a"
    print(f"descriptors    usable width {_d(wpar, 'usable_width_pct', '.1f')}% -> "
          f"{_d(wpre, 'usable_width_pct', '.1f')}%,  share "
          f"{_d(wpar, 'lambda_top1_share', '.3f')} -> {_d(wpre, 'lambda_top1_share', '.3f')}")
    print(f"8x binarization deficit  parent {par_def:+.4f} ({regime(par_def)})"
          f"  ->  pre {pre_def:+.4f} ({regime(pre_def)})")
    print(f"P2 (removing the head moves it toward wide): "
          f"{'HOLDS' if rec['P2_moves_toward_wide']['holds'] else 'FALSIFIED'}"
          f"  (deficit shrank by {rec['P2_moves_toward_wide']['shrank_by']:+.4f})")
    # P3 is conditioned on P2 FAILING, not on the regime falling short of WIDE. An earlier
    # version tested the regime and so printed P3's conclusion on a checkpoint where P2 held and
    # the regime merely landed at the band edge -- which would have put a claim in the report
    # that the RULE does not license.
    held = rec["P2_moves_toward_wide"]["holds"]
    if not informative:
        print("P3 does not arise: the floor was not cleared, so no regime is read.")
    elif not held:
        print("P3: the wide regime needs a head trained at full width, not the absence of one. "
              "Section 5 says so in place of the Limitations sentence.")
    elif regime(pre_def) != "WIDE":
        print(f"P2 holds and the regime lands {regime(pre_def)}, not WIDE: removing the head "
              f"moves this checkpoint a long way toward the wide bin without reaching it. "
              f"Reported as the partial result it is.")
    print("\ncells:")
    for m in ("full", "bin", "eq3", "eq2", "eq1"):
        if m in pre:
            d = "" if m == "full" else f"  deficit {pre_full - pre[m]:+.4f}"
            print(f"  {m:5s} {pre[m]:.4f}{d}")
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
