#!/usr/bin/env python3
"""Score residual quantization against its pre-registration, mechanically.

`PREREGISTRATION_resq.md` filed three predictions before the first cell:

  P1  RQ respects the regime: no 128-d encoder certifies past 4x under correction with it, no
      320-d one past 6.3x. Falsified if any narrow encoder's ResQ-1 (7.4x) certifies corrected.
  P2  At matched bytes on the narrow encoders, ResQ-2 does not beat EigQ-2 by more than 0.002,
      and ResQ-1 does not beat EigQ-1 by more than 0.002.
  P3  On the three wide checkpoints ResQ-1, which spends binarization's bytes, has a deficit
      within 0.002 of binarization's.

Every threshold is a constant here so the file can be diffed against the pre-registration text,
and none is settable from the command line. Verdicts come from the battery's permutation p and
its own Bonferroni threshold, never from the ledger's normal approximation.

    python scripts/r1_eval_resq.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

MARGIN = 0.002          # P2 and P3's tolerance, in nDCG@10
NARROW_CEIL = 4.0       # P1: the largest ratio a 128-d encoder may certify under correction
HEAD_CEIL = 6.3         # P1: the same for a 320-d one

# family prefix -> (label, token width). Copied from r1_gen_cert_table.py's row list so the two
# cannot disagree about which cell belongs to which checkpoint.
ENC = [("ce-19k", "ColEmbed", 4096), ("nr-19k", "NemoRet", 3072), ("c4b-19k", "4b-v2", 2560),
       ("ts8-19k", "Tomoro-8B", 320), ("ts4-19k", "Tomoro-4B", 320),
       ("wide19k", "ColNomic", 128), ("cn3b-19k", "ColNomic-3B", 128),
       ("cq-19k", "ColQwen", 128), ("colpali19k", "ColPali", 128),
       ("cmvb-19k", "ColModernVBERT", 128), ("cs-19k", "ColSmol", 128)]
WIDE = {"ce-19k", "nr-19k", "c4b-19k"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--battery", default="runs/r1_cert/noninferiority.json")
    ap.add_argument("--out", default="runs/r1_cert/resq_eval.json")
    a = ap.parse_args()

    cells = {k: v for k, v in json.loads(Path(a.battery).read_text()).items()
             if not k.startswith("_")}
    bonf = 0.05 / len(cells)

    def cell(fam, meth):
        return cells.get(f"{fam}/{meth}")

    def verdict(rec):
        if rec is None:
            return None
        return "corrected" if rec["p"] < bonf else ("nominal" if rec["p"] < 0.05 else "refused")

    rows, p1_break, p2_break, p3_break = [], [], [], []
    for fam, name, d in ENC:
        r = {"family": fam, "encoder": name, "d": d}
        for meth in ("resq2", "resq1", "eq2", "eq1", "bin"):
            c = cell(fam, meth)
            r[meth] = None if c is None else {"deficit": c["mean_deficit"], "p": c["p"],
                                              "verdict": verdict(c)}
        rows.append(r)

        # P1: ResQ-1 is 7.4x on a 128-d encoder and 8x on a wide one; either way it is past both
        # ceilings, so a corrected ResQ-1 anywhere narrow falsifies the regime claim.
        if d <= 320 and r["resq1"] and r["resq1"]["verdict"] == "corrected":
            p1_break.append(f"{name}: ResQ-1 certifies under correction")

        # P2: only the NARROW encoders, and only where both operators have a cell.
        if d <= 320:
            for rq, eq, ratio in (("resq2", "eq2", "3.85x vs 4x"), ("resq1", "eq1", "7.4x vs 8x")):
                if r[rq] and r[eq]:
                    beat = r[eq]["deficit"] - r[rq]["deficit"]   # positive = ResQ is better
                    if beat > MARGIN:
                        p2_break.append(f"{name}: {rq} beats {eq} by {beat:.4f} ({ratio})")

        # P3: the wide arm, ResQ-1 against binarization at the same bytes.
        if fam in WIDE and r["resq1"] and r["bin"]:
            gap = r["resq1"]["deficit"] - r["bin"]["deficit"]
            if abs(gap) > MARGIN:
                p3_break.append(f"{name}: ResQ-1 is {gap:+.4f} against binarization")

    out = {"_meta": {"battery_cells": len(cells), "bonferroni": bonf, "margin": MARGIN},
           "rows": rows,
           "P1_respects_the_regime": {"holds": not p1_break, "breaks": p1_break},
           "P2_not_stronger_than_eigq": {"holds": not p2_break, "breaks": p2_break},
           "P3_matches_binarization_on_wide": {"holds": not p3_break, "breaks": p3_break}}
    Path(a.out).write_text(json.dumps(out, indent=1))

    print(f"battery {len(cells)} cells, Bonferroni {bonf:.3e}\n")
    print(f"{'encoder':16s} {'d':>5s} {'ResQ-2':>20s} {'ResQ-1':>20s} {'EigQ-2':>10s} {'bin':>10s}")
    for r in rows:
        def f(k):
            c = r[k]
            return "--" if c is None else f"{c['deficit']:+.4f} {c['verdict'][:4]}"
        print(f"{r['encoder']:16s} {r['d']:5d} {f('resq2'):>20s} {f('resq1'):>20s} "
              f"{('--' if not r['eq2'] else format(r['eq2']['deficit'], '+.4f')):>10s} "
              f"{('--' if not r['bin'] else format(r['bin']['deficit'], '+.4f')):>10s}")
    for name, key in (("P1 (respects the regime)", "P1_respects_the_regime"),
                      ("P2 (not stronger than EigQ)", "P2_not_stronger_than_eigq"),
                      ("P3 (matches bin on wide)", "P3_matches_binarization_on_wide")):
        rec = out[key]
        print(f"\n{name}: {'HOLDS' if rec['holds'] else 'FALSIFIED'}")
        for b in rec["breaks"]:
            print(f"    {b}")
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
