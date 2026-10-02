"""The cells on the edge of the Monte-Carlo resolution window, re-run for completeness.

PREREGISTRATION_mc_resolution.md re-runs at B = 1e7 every cell whose B = 1e5 hit count lies
within three Monte-Carlo standard errors of the Bonferroni threshold t = 0.05/344,
|hits/B - t| <= 3 sqrt(t (1 - t) / B), and glosses that as "hits in [3, 26]". The formula gives
[3.098, 25.97]; the implementation (scripts/r1_recompute_ties.py) followed the formula, so cells
with exactly 3 or 26 hits were NOT re-run. The formula governs; the bracket was an integer
rounding of it. This script re-runs those edge cells anyway, with the same B and seed as the
rule, and records that no corrected verdict would have changed had the bracket been taken
literally. The battery itself is not modified.

    python scripts/r1_mc_edge_cells.py       # -> runs/r1_cert/mc_edge_cells.json
"""
import csv
import gzip
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts"); sys.path.insert(0, "src")
from r1_cert_tests import perm_p, signflip_hits  # noqa: E402

CERT = Path("runs/r1_cert")
MARGIN, B0, B1, SEED = 0.01, 100_000, 10_000_000, 20261001


def _run(cell):
    full, meth = {}, {}
    with gzip.open(CERT / "per_query" / f"{cell.replace('/', '__')}.csv.gz", "rt") as fh:
        for r in csv.DictReader(fh):
            full[r["query_uid"]] = float(r["ndcg10_full"]); meth[r["query_uid"]] = float(r["ndcg10_compressed"])
    uids = sorted(set(full) & set(meth))
    dd = np.array([full[u] - meth[u] for u in uids])
    return cell, signflip_hits(dd, MARGIN, B1, seed=SEED, chunk=20_000)


def main() -> None:
    bat = json.loads((CERT / "noninferiority.json").read_text())
    meta = bat.pop("_meta")
    t = 0.05 / len(bat)
    half = 3 * math.sqrt(t * (1 - t) / B0)
    lo, hi = (t - half) * B0, (t + half) * B0
    edge = sorted(k for k, r in bat.items() if r["n_perm"] == B0 and r["hits"] in (math.floor(lo), math.ceil(hi)))
    print(f"window by the formula: hits in [{lo:.3f}, {hi:.3f}]; glossed as [{math.floor(lo)}, {math.ceil(hi)}]; edge cells: {edge}")
    with Pool(min(len(edge), 4) or 1) as pool:
        res = dict(pool.map(_run, edge))
    out = {"_meta": {"threshold": t, "window_by_formula_hits": [lo, hi], "window_as_glossed": [math.floor(lo), math.ceil(hi)],
                     "n_perm": B1, "seed": SEED, "cells_resolved_by_the_rule": len(meta["mc_resolution"]["cells"]),
                     "note": "not part of the battery; the formula governs and these cells keep their B=1e5 record"}}
    for cell, hits in sorted(res.items()):
        r = bat[cell]; p = perm_p(hits, B1)
        out[cell] = {"hits_1e5": r["hits"], "p_1e5": r["p"], "corrected_1e5": r["corrected"],
                     "hits_1e7": hits, "p_1e7": p, "corrected_1e7": bool(p < t),
                     "verdict_unchanged": bool(p < t) == r["corrected"]}
        print(f"  {cell:24s} 1e5: hits {r['hits']:2d} p {r['p']:.3e} corrected={r['corrected']}   "
              f"1e7: hits {hits} p {p:.3e} corrected={p < t}")
    (CERT / "mc_edge_cells.json").write_text(json.dumps(out, indent=1))
    print(f"-> {CERT / 'mc_edge_cells.json'}")


if __name__ == "__main__":
    main()
