#!/usr/bin/env python3
"""Score the EigQ cross-fit pairs directly from run directories, before a ledger rebuild.

The ledger is rebuilt by a full scan of every run dir, which takes long enough that a campaign
in progress cannot be read from it. This reads only the cross-fit runs and pairs each against
the same-corpus deficit already in the ledger, so a partial matrix can be inspected while the rest
is still scoring. It is a READING tool: nothing it prints enters the paper, which takes its
numbers from `r1_crossfit_slides.py` over the rebuilt ledger.

    python scripts/r1_crossfit_eigq_interim.py
"""
from __future__ import annotations

import csv
import glob
import json

import pandas as pd
from ranx import Qrels, Run, evaluate

BAND = 0.006
LEDGER = "runs/r1_frontier.csv"


def ndcg(run_dir: str) -> float:
    """nDCG@10 for one run dir, built by groupby rather than iterrows.

    The obvious per-row loop is ~240,000 iterations per cell (2,419 queries x 100 ranks) and
    turns a minute of work into an hour across the matrix.
    """
    df = pd.read_parquet(run_dir + "/run.parquet")
    qrels = json.load(open(run_dir + "/qrels.json"))
    run = {str(q): dict(zip(g.doc_id.astype(str), g.score.astype(float)))
           for q, g in df.groupby("query_uid")}
    return float(evaluate(Qrels(qrels), Run(run), ["ndcg@10"], make_comparable=True))


def main() -> int:
    led = {}
    for r in csv.DictReader(open(LEDGER)):
        if r["tag_suffix"] or r["seed"] != "s0":
            continue
        try:
            led[(r["model"], r["dataset"], r["point"], r["method"])] = float(r["ndcg10"])
        except ValueError:
            pass

    def full_and_deficit(model, ds, method):
        for pt in ("all", "wide19k"):
            f, v = led.get((model, ds, pt, "full")), led.get((model, ds, pt, method))
            if f is not None and v is not None:
                return f, f - v
        return None, None

    rows = []
    for d in sorted(glob.glob("runs/*_ft-vid19k") + glob.glob("runs/*_ft-slides")):
        m = json.load(open(d + "/meta.json"))
        if not m["method"].startswith(("eq", "uq")):
            continue
        # direction and corpus must agree, or an older ft-* row from another campaign joins in
        if (m["dataset"], m["tag_suffix"]) not in (("realmmrag_slides", "ft-vid19k"),
                                                   ("vidore_v3", "ft-slides")):
            continue
        full, d_in = full_and_deficit(m["model"], m["dataset"], m["method"])
        if full is None:
            continue
        d_x = full - ndcg(d)
        rows.append((m["tag_suffix"], m["model"], m["method"], d_in, d_x, d_x - d_in))

    print(f"{'direction':11s} {'encoder':24s} {'meth':5s} {'in-dom':>8s} {'x-fit':>8s} {'delta':>8s}")
    out = 0
    for t in sorted(rows):
        flag = "  OUT" if abs(t[5]) > BAND else ""
        out += abs(t[5]) > BAND
        print(f"{t[0]:11s} {t[1]:24s} {t[2]:5s} {t[3]:+8.4f} {t[4]:+8.4f} {t[5]:+8.4f}{flag}")
    print(f"\n{len(rows)} EigQ/uq pairs scored; {out} outside the pre-registered +-{BAND} band")
    if rows:
        print(f"largest |delta|: {max(abs(t[5]) for t in rows):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
