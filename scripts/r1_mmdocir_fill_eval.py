"""Evaluate the MMDocIR cells of PREREGISTRATION_mmdocir_fill.md (Tomoro-8B, Tomoro-4B,
ColNomic-3B), outside the 344-test family.

For every recipe scored by scripts/_c52_mmdocir_fill.sh: paired per-query nDCG@10 against the
checkpoint's own uncompressed int8 index on MMDocIR, deterministic tie-break, one-sided
non-inferiority sign-flip test at margin 0.01 with p = (hits+1)/(B+1), B = 1e5, seed 0. For the
8x binarization cell also the 95% and family-adjusted (0.05/344) bounds by inverting the same
test (scripts/r1_probe_bounds.py), the verdict code of the paper's probe table, and the two filed
predictions. Needs the run directories. Writes runs/r1_cert/mmdocir_fill.json and the per-query
exports under runs/r1_cert/per_query_fill/.

    PYTHONPATH=src:scripts python scripts/r1_mmdocir_fill_eval.py
"""
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from _e12_analyse import noninferiority, per_query

# The bound machinery below is that of scripts/r1_probe_bounds.py (same seed, flips and
# inversion), repeated here so this evaluation runs where only the run directories are.
DELTA, N_PERM, N_TESTS, TOL = 0.01, 100_000, 344, 2e-7
LEVELS = {"95": 0.05, "adj": 0.05 / N_TESTS}


def max_hits(alpha, exact=True, n_perm=N_PERM):
    """Largest flip count that still rejects at level alpha (strict p < alpha, exact p)."""
    k = int(np.floor(alpha * (n_perm + 1) - 1))
    while (k + 1) / (n_perm + 1) >= alpha:
        k -= 1
    return k


class Flips:
    def __init__(self, n, seed=0, chunk=10_000, n_perm=N_PERM):
        rng = np.random.default_rng(seed)
        self.F = np.vstack([rng.choice(np.array([-1, 1], dtype=np.int8), size=(min(chunk, n_perm - s), n))
                            for s in range(0, n_perm, chunk)]).astype(np.float64)

    def hits_upper(self, dd, m):
        sh = dd - m
        return int(((self.F @ np.abs(sh)) / len(sh) <= sh.mean()).sum())

    def hits_lower(self, dd, m):
        sh = dd - m
        return int(((self.F @ np.abs(sh)) / len(sh) >= sh.mean()).sum())


def invert(fn, k, lo, hi, want_small_m):
    assert (fn(hi) <= k) if want_small_m else (fn(lo) <= k)
    while hi - lo > TOL:
        mid = 0.5 * (lo + hi)
        ok = fn(mid) <= k
        if want_small_m:
            hi, lo = (mid, lo) if ok else (hi, mid)
        else:
            lo, hi = (mid, hi) if ok else (lo, mid)
    return hi if want_small_m else lo

MODELS = {"tomoro-colqwen3-8b": "Tomoro-8B", "tomoro-colqwen3-4b": "Tomoro-4B",
          "colnomic-multimodal-3b": "ColNomic-3B"}
HEADLESS_MAX_MMDOCIR = 0.0029   # largest head-less loss on MMDocIR in the probe table (prediction P1)
P1_FLOOR, P1_FALSIFY = 0.0068, 0.004
OUT = Path("runs/r1_cert/mmdocir_fill.json")
PQ = Path("runs/r1_cert/per_query_fill")


def bounds(dd):
    fl = Flips(len(dd))
    mean = float(dd.mean())
    lo, hi = mean - 0.06, mean + 0.06
    rec = {}
    for lv, a in LEVELS.items():
        k = max_hits(a, True, N_PERM)
        rec[f"ub_{lv}_exact"] = invert(lambda m: fl.hits_upper(dd, m), k, lo, hi, True)
        rec[f"lb_{lv}_exact"] = invert(lambda m: fl.hits_lower(dd, m), k, lo, hi, False)
    rec["verdict"] = ("Pass" if rec["ub_adj_exact"] < DELTA else
                      "Nom." if rec["ub_95_exact"] < DELTA else
                      "Fail" if rec["lb_adj_exact"] > DELTA else "?")
    return rec


def main():
    PQ.mkdir(parents=True, exist_ok=True)
    out = {"_design": {"prereg": "runs/r1_cert/PREREGISTRATION_mmdocir_fill.md", "margin": DELTA,
                       "n_perm": N_PERM, "seed": 0, "threshold_corrected": LEVELS["adj"],
                       "family": "outside the 344-test family"}}
    for model, name in MODELS.items():
        fdir, full = per_query(f"*_{model}_mmdocir_image_r1_all_s0_full")
        rec = {"name": name, "run_full": fdir, "n": len(full), "full_ndcg": float(np.mean(list(full.values()))),
               "cells": {}}
        for d in sorted(glob.glob(f"runs/*_{model}_mmdocir_image_r1_all_s0_*")):
            method = os.path.basename(d).rsplit("_s0_", 1)[1]
            if method == "full":
                continue
            _, comp = per_query(f"*_{model}_mmdocir_image_r1_all_s0_{method}")
            ni = noninferiority(full, comp)
            uids = sorted(set(full) & set(comp))
            pd.DataFrame({"query_uid": uids, "ndcg10_full": [full[u] for u in uids],
                          "ndcg10_compressed": [comp[u] for u in uids]}).to_csv(
                PQ / f"{model}-mmdocir__{method}.csv.gz", index=False)
            cell = {"run": d, "ndcg": float(np.mean([comp[u] for u in uids])), **ni,
                    "certified_corrected": ni["p"] < LEVELS["adj"], "certified_nominal": ni["p"] < 0.05}
            if method == "bin":
                cell.update(bounds(np.array([full[u] - comp[u] for u in uids])))
            rec["cells"][method] = cell
        b = rec["cells"]["bin"]
        rec["P1_loss_at_least_0.0068"] = b["mean_deficit"] >= P1_FLOOR
        rec["P2_not_certified_corrected"] = not b["certified_corrected"]
        rec["falsified"] = b["mean_deficit"] <= P1_FALSIFY or b["certified_corrected"]
        out[model] = rec
        print(f"{name:12s} n={rec['n']} full {rec['full_ndcg']:.4f}  bin loss {b['mean_deficit']:+.4f} "
              f"p={b['p']:.3g} ub95 {b['ub_95_exact']:.4f} ubadj {b['ub_adj_exact']:.4f} "
              f"lbadj {b['lb_adj_exact']:.4f} -> {b['verdict']}  P1 {rec['P1_loss_at_least_0.0068']} "
              f"P2 {rec['P2_not_certified_corrected']}", flush=True)
        for m, c in rec["cells"].items():
            if m != "bin":
                print(f"   {m:14s} loss {c['mean_deficit']:+.4f} p={c['p']:.3g} "
                      f"{'corrected' if c['certified_corrected'] else 'nominal' if c['certified_nominal'] else '-'}")
    OUT.write_text(json.dumps(out, indent=1))
    print("->", OUT)


if __name__ == "__main__":
    main()
