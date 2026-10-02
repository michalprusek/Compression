"""Negative deficits in the battery: how many, how large, and whether any is distinguishable
from zero.

A negative deficit (the compressed index scoring above the uncompressed one) is not a gain
unless it is distinguishable from zero. For every cell of runs/r1_cert/noninferiority.json
with mean_deficit < 0 this script reads the per-query export and reports

    * the mean deficit and a two-sided 95% interval for it, three ways: normal approximation
      (mean +- 1.96 se), Student t, and a percentile bootstrap (10,000 resamples, seed 0);
    * a two-sided sign-flip p-value for H0: E[d] = 0 (100,000 flips, seed 0,
      p = (hits + 1) / (B + 1)), compared with 0.05 and with the battery's corrected
      threshold 0.05 / 344.

Expected by chance: if every one of the k negative cells had a true deficit of exactly zero,
0.05 k of their 95% intervals would exclude zero.

    python scripts/r1_negative_deficits.py
Writes runs/r1_cert/negative_deficits.json.
"""
import csv
import gzip
import json
from pathlib import Path

import numpy as np

BATTERY = Path("runs/r1_cert/noninferiority.json")
EXPORTS = Path("runs/r1_cert/per_query")
OUT = Path("runs/r1_cert/negative_deficits.json")
N_TESTS = 344
B_BOOT, B_FLIP, SEED = 10_000, 100_000, 0
T975 = {1658: 1.961397, 2406: 1.960951, 2419: 1.960946}  # Student t 0.975 quantile, n-1 d.o.f.


def load_dd(cell):
    full, meth = {}, {}
    with gzip.open(EXPORTS / f"{cell.replace('/', '__')}.csv.gz", "rt") as fh:
        for r in csv.DictReader(fh):
            full[r["query_uid"]] = float(r["ndcg10_full"])
            meth[r["query_uid"]] = float(r["ndcg10_compressed"])
    return np.array([full[u] - meth[u] for u in sorted(set(full) & set(meth))])


def main():
    bat = json.loads(BATTERY.read_text())
    bat.pop("_meta")
    assert len(bat) == N_TESTS
    cells = {}
    for cell, v in bat.items():
        if v["mean_deficit"] >= 0:
            continue
        d = load_dd(cell)
        n, mean = len(d), float(d.mean())
        assert n == v["n"] and abs(mean - v["mean_deficit"]) < 1e-6, cell
        se = float(d.std(ddof=1) / np.sqrt(n))
        rng = np.random.default_rng(SEED)
        boot = np.array([d[rng.integers(0, n, n)].mean() for _ in range(B_BOOT)])
        rng = np.random.default_rng(SEED)
        hits, done = 0, 0
        while done < B_FLIP:
            f = rng.choice(np.array([-1, 1], dtype=np.int8), size=(10_000, n))
            hits += int((np.abs(f @ d) / n >= abs(mean)).sum())
            done += 10_000
        p = (hits + 1) / (B_FLIP + 1)
        t = T975[n]
        ci = {"normal": [mean - 1.96 * se, mean + 1.96 * se],
              "student_t": [mean - t * se, mean + t * se],
              "bootstrap": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}
        cells[cell] = {"n": n, "mean_deficit": mean, "se": se, "ci95": ci,
                       "excludes_zero": {k: bool(hi < 0) for k, (lo, hi) in ci.items()},
                       "p_two_sided_signflip": p,
                       "significant_nominal": bool(p < 0.05),
                       "significant_corrected": bool(p < 0.05 / N_TESTS)}
    k = len(cells)
    worst = min(cells, key=lambda c: cells[c]["mean_deficit"])
    out = {"_meta": {"source": str(BATTERY), "n_tests": N_TESTS,
                     "threshold_corrected": 0.05 / N_TESTS,
                     "bootstrap": {"resamples": B_BOOT, "seed": SEED},
                     "signflip": {"n_perm": B_FLIP, "seed": SEED, "p": "(hits + 1) / (B + 1)"},
                     "script": "scripts/r1_negative_deficits.py"},
           "summary": {
               "n_negative": k,
               "most_negative_cell": worst,
               "most_negative_deficit": cells[worst]["mean_deficit"],
               "n_ci95_excluding_zero": {m: sum(c["excludes_zero"][m] for c in cells.values())
                                         for m in ("normal", "student_t", "bootstrap")},
               "cells_ci95_excluding_zero": sorted(c for c, r in cells.items()
                                                   if r["excludes_zero"]["normal"]),
               "n_signflip_p_below_0.05": sum(c["significant_nominal"] for c in cells.values()),
               "expected_by_chance_if_all_zero": 0.05 * k,
               "min_p_two_sided": min(c["p_two_sided_signflip"] for c in cells.values()),
               "n_surviving_correction": sum(c["significant_corrected"] for c in cells.values())},
           "cells": dict(sorted(cells.items(), key=lambda kv: kv[1]["mean_deficit"]))}
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["summary"], indent=1))
    for c, r in out["cells"].items():
        print(f"  {c:40s} {r['mean_deficit']:+.5f}  normal CI [{r['ci95']['normal'][0]:+.5f}, "
              f"{r['ci95']['normal'][1]:+.5f}]  p={r['p_two_sided_signflip']:.4f}")


if __name__ == "__main__":
    main()
