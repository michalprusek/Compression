"""Do recall@10 and MRR@10 tell the same story as nDCG@10 across the battery?

The certification battery tests nDCG@10 only; the per-query exports carry nothing else. The
ledger (runs/r1_frontier.csv), however, records recall@10 and MRR@10 beside nDCG@10 for every
scored index. This joins each of the 344 battery cells to its ledger row (through the run
metadata in runs/meta/, which names model, corpus, point, seed and recipe) and to the ledger row
of its uncompressed reference, and compares the three aggregate deficits.

Reported: the sign agreement with the nDCG deficit, overall and on the cells where the nDCG
deficit is large enough for its sign to mean something (|deficit| >= 0.002); the rank correlation;
whether the deficit lands on the same side of the 0.01 margin; and the cells where it does not.
These are AGGREGATE deficits from the ledger, not tests: nothing here is a certificate. The
ledger predates the deterministic tie-break, so its nDCG deficits differ from the battery's by
up to a few 1e-4 (both are written out per cell).

    python scripts/r1_metric_agreement.py        # -> runs/r1_cert/metric_agreement.json
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

MARGIN, SIGN_FLOOR = 0.01, 0.002
LEDGER, BATTERY, META = Path("runs/r1_frontier.csv"), Path("runs/r1_cert/noninferiority.json"), Path("runs/meta")
OUT = Path("runs/r1_cert/metric_agreement.json")


def spearman(x, y):
    def rank(v):
        o = sorted(range(len(v)), key=v.__getitem__)
        r = [0.0] * len(v)
        i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
                j += 1
            for k in range(i, j + 1):
                r[o[k]] = (i + j) / 2.0
            i = j + 1
        return r
    a, b = rank(x), rank(y)
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    num = sum((p - ma) * (q - mb) for p, q in zip(a, b))
    den = (sum((p - ma) ** 2 for p in a) * sum((q - mb) ** 2 for q in b)) ** 0.5
    return num / den


def main() -> None:
    rows = list(csv.DictReader(open(LEDGER)))
    by_key, fulls = {}, defaultdict(list)
    for r in rows:
        by_key[(r["model"], r["dataset"], r["point"], r["seed"], r["method"], r["tag_suffix"])] = r
        if r["method"] == "full":
            fulls[(r["model"], r["dataset"], r["seed"])].append(r)
    bat = json.loads(BATTERY.read_text())
    bat.pop("_meta")
    cells, skipped = {}, {}
    for cell, rec in sorted(bat.items()):
        m = json.loads((META / f"{rec['run_dir']}.json").read_text())
        row = by_key.get((m["model"], m["dataset"], m["point"], m["seed"], m["method"], m.get("tag_suffix", "")))
        if row is None or not row["recall10"] or not row["mrr10"]:
            skipped[cell] = "no ledger row with recall@10 and MRR@10"; continue
        # the reference: the uncompressed row of the same model, corpus and seed whose nDCG@10 is
        # the battery's full_mean (a point alias, e.g. wide19k, scores against the `all` index)
        cand = [f for f in fulls[(m["model"], m["dataset"], m["seed"])] if f["recall10"] and f["mrr10"]
                and abs(float(f["ndcg10"]) - rec["full_mean"]) < 2e-3]
        if not cand:
            skipped[cell] = "no uncompressed ledger row matching the battery's reference"; continue
        full = min(cand, key=lambda f: abs(float(f["ndcg10"]) - rec["full_mean"]))
        d = {k: float(full[c]) - float(row[c]) for k, c in (("ndcg10", "ndcg10"), ("recall10", "recall10"), ("mrr10", "mrr10"))}
        cells[cell] = {"deficit_ndcg10_battery": rec["mean_deficit"], "deficit_ndcg10_ledger": d["ndcg10"],
                       "deficit_recall10": d["recall10"], "deficit_mrr10": d["mrr10"],
                       "corrected": rec["corrected"]}
    sign = lambda v: (v > 0) - (v < 0)  # noqa: E731
    summary = {}
    for name in ("recall10", "mrr10"):
        key = f"deficit_{name}"
        allc = list(cells.values())
        big = [c for c in allc if abs(c["deficit_ndcg10_ledger"]) >= SIGN_FLOOR]
        cert = [c for c in allc if c["corrected"]]
        side = [(c["deficit_ndcg10_ledger"] < MARGIN) == (c[key] < MARGIN) for c in allc]
        summary[name] = {
            "sign_agrees_all": sum(sign(c[key]) == sign(c["deficit_ndcg10_ledger"]) for c in allc), "n_all": len(allc),
            "sign_agrees_where_ndcg_deficit_ge_0.002": sum(sign(c[key]) == sign(c["deficit_ndcg10_ledger"]) for c in big),
            "n_where_ndcg_deficit_ge_0.002": len(big),
            "spearman_with_ndcg_deficit": spearman([c["deficit_ndcg10_ledger"] for c in allc], [c[key] for c in allc]),
            "same_side_of_margin": sum(side), "other_side_of_margin": [k for k, s in zip(cells, side) if not s],
            "corrected_cells": len(cert), "corrected_cells_with_deficit_below_margin": sum(c[key] < MARGIN for c in cert),
            "max_deficit_on_corrected_cells": max(c[key] for c in cert),
        }
    OUT.write_text(json.dumps({"_meta": {"margin": MARGIN, "sign_floor": SIGN_FLOOR, "battery_cells": len(bat),
                                         "joined": len(cells), "skipped": skipped,
                                         "note": "aggregate ledger deficits (full minus compressed); descriptive, not tests"},
                               "summary": summary, "cells": cells}, indent=1))
    for name, s in summary.items():
        print(f"{name}: sign agrees on {s['sign_agrees_where_ndcg_deficit_ge_0.002']}/{s['n_where_ndcg_deficit_ge_0.002']} cells with "
              f"|nDCG deficit| >= {SIGN_FLOOR} ({s['sign_agrees_all']}/{s['n_all']} overall), Spearman {s['spearman_with_ndcg_deficit']:.3f}, "
              f"same side of the margin on {s['same_side_of_margin']}/{s['n_all']}; on the {s['corrected_cells']} corrected cells "
              f"{s['corrected_cells_with_deficit_below_margin']} stay below the margin (max {s['max_deficit_on_corrected_cells']:+.4f})")
    print(f"joined {len(cells)}/{len(bat)} cells, skipped {len(skipped)} -> {OUT}")


if __name__ == "__main__":
    main()
