"""Confidence bounds and the three-outcome verdict for every cell of the fixed-probe table.

Table 3 of the paper prints, per encoder and corpus, the 8x-binarization deficit with one-sided
upper confidence bounds obtained by inverting the battery's sign-flip test over the margin:
ub(alpha) = the smallest margin m at which the test of H0: E[d] >= m rejects at level alpha.
This script recomputes those bounds from the per-query exports under both p-value estimators,

    exact:   p = (hits + 1) / (B + 1)      (the battery's estimator from 2026-09-30)
    floored: p = max(hits / B, 1 / B)      (the estimator the printed table was built with),

so the floored column reproduces the printed table and the exact column replaces it. It also
inverts the mirror-image test, H0: E[d] <= m against E[d] > m (sign flips of d - m, upper
tail), for a LOWER bound lb(alpha), which the certificate alone cannot give: a refused
certificate is not evidence of a loss above the margin. With both bounds each cell falls in
one of three outcomes at delta = 0.01 and level alpha:

    non-inferior   ub(alpha) < delta          (the certificate)
    inferior       lb(alpha) > delta          (positive evidence of a loss above the margin)
    inconclusive   otherwise

reported at the nominal level (0.05) and under the battery's Bonferroni correction (0.05/344).

The flip stream is the battery's (seed 0, rng.choice([-1, 1]) rows), shared by every margin, so
hits(m) is monotone in m up to floating-point ties and bisection is exact to its tolerance.

    PYTHONPATH=src:scripts python scripts/r1_probe_bounds.py
Writes runs/r1_cert/probe_three_outcome.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
from r1_rebuild_battery_pvalues import load_dd  # noqa: E402

DELTA = 0.01
N_PERM = 100_000
N_TESTS = 344
LEVELS = {"95": 0.05, "adj": 0.05 / N_TESTS}
TOL = 2e-7
ROWS = [  # (encoder, head, {corpus: battery cell}) in the table's order
    ("ColEmbed", "none", {"vidore": "ce-19k/bin", "mmdocir": "ce-mmdocir/bin", "slides": "slides-ce/bin"}),
    ("NemoRet", "none", {"vidore": "nr-19k/bin", "mmdocir": "nr-mmdocir/bin", "slides": "slides-nr/bin"}),
    ("4b-v2", "none", {"vidore": "c4b-19k/bin", "mmdocir": "c4b-mmdocir/bin", "slides": "slides-4b/bin"}),
    ("Tomoro-8B", "320", {"vidore": "ts8-19k/bin", "slides": "slides-ts8/bin"}),
    ("Tomoro-4B", "320", {"vidore": "ts4-19k/bin", "slides": "slides-ts4/bin"}),
    ("ColNomic", "128", {"slides": "slides-cn/bin"}),
    ("ColNomic-3B", "128", {"vidore": "cn3b-19k/bin", "slides": "slides-cn3b/bin"}),
    ("ColQwen", "128", {"vidore": "cq-19k/bin", "mmdocir": "cq-mmdocir/bin", "slides": "slides-cq/bin"}),
    ("ColPali", "128", {"vidore": "colpali19k/bin", "mmdocir": "cp-mmdocir/bin", "slides": "slides-cp/bin"}),
    ("ColModernVBERT", "128", {"vidore": "cmvb-19k/bin", "mmdocir": "cmvb-mmdocir/bin", "slides": "slides-cmvb/bin"}),
    ("ColSmol", "128", {"vidore": "cs-19k/bin", "slides": "slides-cs/bin"}),
    ("ColEmbed-d128", "prefix", {"vidore": "d128-19k/bin", "mmdocir": "d128-mmdocir/bin"}),
]


def max_hits(alpha, exact, n_perm=N_PERM):
    """Largest flip count that still rejects at level alpha (strict p < alpha, as the battery)."""
    k = int(np.floor(alpha * (n_perm + 1) - 1)) if exact else int(np.floor(alpha * n_perm))
    while (((k + 1) / (n_perm + 1)) if exact else max(k / n_perm, 1 / n_perm)) >= alpha:
        k -= 1
    return k


# Cells the pre-registered Monte-Carlo rule re-ran at 1e7 (runs/r1_cert/
# PREREGISTRATION_mc_resolution.md) get their printed bounds from 1e6 flips of the same
# independent stream, so a bound and the verdict beside it rest on comparable resolution.
HIRES_N, HIRES_SEED = 1_000_000, 20261001


class Flips:
    def __init__(self, n, seed=0, chunk=10_000, n_perm=N_PERM):
        rng = np.random.default_rng(seed)
        dtype = np.float64 if n_perm <= N_PERM else np.float32
        self.F = np.vstack([rng.choice(np.array([-1, 1], dtype=np.int8), size=(min(chunk, n_perm - s), n))
                            for s in range(0, n_perm, chunk)]).astype(dtype)

    def hits_upper(self, dd, m):
        """Count of flips as far into the NON-inferior tail as observed, for H0: E[d] >= m."""
        sh = dd - m
        return int(((self.F @ np.abs(sh)) / len(sh) <= sh.mean()).sum())

    def hits_lower(self, dd, m):
        """Count of flips as far into the INFERIOR tail as observed, for H0: E[d] <= m."""
        sh = dd - m
        return int(((self.F @ np.abs(sh)) / len(sh) >= sh.mean()).sum())


def invert(fn, k, lo, hi, want_small_m):
    """Bisection for the boundary margin where fn(m) <= k switches."""
    # upper bound: smallest m with fn(m) <= k (fn decreasing in m)
    # lower bound: largest m with fn(m) <= k (fn increasing in m)
    assert (fn(hi) <= k) if want_small_m else (fn(lo) <= k)
    while hi - lo > TOL:
        mid = 0.5 * (lo + hi)
        ok = fn(mid) <= k
        if want_small_m:
            hi, lo = (mid, lo) if ok else (hi, mid)
        else:
            lo, hi = (mid, hi) if ok else (lo, mid)
    return hi if want_small_m else lo


def main():
    out = {"_design": {"delta": DELTA, "n_perm": N_PERM, "n_tests": N_TESTS, "levels": LEVELS,
                       "seed": 0, "tolerance": TOL,
                       "max_hits": {f"{lv}_{'exact' if ex else 'floored'}": max_hits(a, ex)
                                    for lv, a in LEVELS.items() for ex in (True, False)}}}
    bat_meta = json.loads(Path("runs/r1_cert/noninferiority.json").read_text()).get("_meta", {})
    hires = set(bat_meta.get("mc_resolution", {}).get("cells", []))
    for enc, head, cells in ROWS:
        for corpus, cell in cells.items():
            dd = load_dd(f"runs/r1_cert/per_query/{cell.replace('/', '__')}.csv.gz")
            n_perm = HIRES_N if cell in hires else N_PERM
            fl = (Flips(len(dd), seed=HIRES_SEED, chunk=50_000, n_perm=HIRES_N) if cell in hires
                  else Flips(len(dd)))
            mean = float(dd.mean())
            lo, hi = mean - 0.06, mean + 0.06
            rec = {"encoder": enc, "head": head, "corpus": corpus, "n": len(dd),
                   "mean_deficit": mean, "bound_n_perm": n_perm}
            for lv, a in LEVELS.items():
                for exact in (True, False):
                    tag = f"{lv}_{'exact' if exact else 'floored'}"
                    k = max_hits(a, exact, n_perm)
                    rec[f"ub_{tag}"] = invert(lambda m: fl.hits_upper(dd, m), k, lo, hi, True)
                    rec[f"lb_{tag}"] = invert(lambda m: fl.hits_lower(dd, m), k, lo, hi, False)
            for lv in LEVELS:
                ub, lb = rec[f"ub_{lv}_exact"], rec[f"lb_{lv}_exact"]
                rec[f"outcome_{lv}"] = ("non-inferior" if ub < DELTA else
                                        "inferior" if lb > DELTA else "inconclusive")
            out[cell] = rec
            print(f"{enc:15s} {corpus:8s} d={mean:+.4f}  ub95 {rec['ub_95_exact']:.5f} "
                  f"(floored {rec['ub_95_floored']:.5f})  ubadj {rec['ub_adj_exact']:.5f} "
                  f"(floored {rec['ub_adj_floored']:.5f})  lbadj {rec['lb_adj_exact']:.5f}  "
                  f"{rec['outcome_95']:>12s} / {rec['outcome_adj']}", flush=True)
            del fl
    Path("runs/r1_cert/probe_three_outcome.json").write_text(json.dumps(out, indent=1))
    print("-> runs/r1_cert/probe_three_outcome.json")


if __name__ == "__main__":
    main()
