"""Confidence bounds and the three-outcome verdict for the 40k and 150k cells of the scale table.

The scale table prints, per encoder and corpus size, the 8x-binarization deficit with a one-sided
upper confidence bound and a verdict at delta = 0.01. The 19k column takes its bounds from
runs/r1_cert/probe_three_outcome.json (scripts/r1_probe_bounds.py). This script applies the same
inversion of the battery's sign-flip test to the six binarization cells of the 40k and 150k
distractor pools, from the shipped per-query exports:

    ub(alpha) = the smallest margin m at which the test of H0: E[d] >= m rejects at level alpha
    lb(alpha) = the largest margin m at which the mirror test of H0: E[d] <= m rejects

at the nominal level (0.05) and under the battery's Bonferroni correction (0.05/344), with the
exact estimator p = (hits + 1) / (B + 1) and, for reference, the floored one. The flip stream is
the battery's (seed 0, 10^5 flips). None of the six cells is on the pre-registered Monte-Carlo
re-run list (runs/r1_cert/noninferiority.json, _meta.mc_resolution); the script asserts that.

Record keys are those of probe_three_outcome.json, plus `pool` and `full_mean` (uncompressed
nDCG@10 on the same queries, asserted equal to the battery's to the exports' six decimals).

    PYTHONPATH=src:scripts python scripts/r1_scale_bounds.py
Writes runs/r1_cert/scale_three_outcome.json (CPU only, a few minutes).
"""
import csv
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, "scripts")
from r1_probe_bounds import DELTA, LEVELS, N_PERM, N_TESTS, TOL, Flips, invert, max_hits  # noqa: E402
from r1_rebuild_battery_pvalues import load_dd  # noqa: E402

CERT = Path("runs/r1_cert")
OUT = CERT / "scale_three_outcome.json"
ROWS = [  # (encoder, head, {pool: battery cell}) in the table's order
    ("ColEmbed", "none", {"40k": "ce-wide40k/bin", "150k": "ce-wide150k/bin"}),
    ("NemoRet", "none", {"40k": "nr-wide40k/bin"}),
    ("4b-v2", "none", {"40k": "c4b-wide40k/bin"}),
    ("ColQwen", "128", {"40k": "cq-wide40k/bin", "150k": "cq-wide150k/bin"}),
]


def full_mean(path):
    """Mean uncompressed nDCG@10 over the export's queries."""
    with gzip.open(path, "rt") as fh:
        v = [float(r["ndcg10_full"]) for r in csv.DictReader(fh)]
    return sum(v) / len(v)


def main():
    battery = json.loads((CERT / "noninferiority.json").read_text())
    hires = set(battery["_meta"].get("mc_resolution", {}).get("cells", []))
    out = {"_design": {"delta": DELTA, "n_perm": N_PERM, "n_tests": N_TESTS, "levels": LEVELS,
                       "seed": 0, "tolerance": TOL,
                       "max_hits": {f"{lv}_{'exact' if ex else 'floored'}": max_hits(a, ex)
                                    for lv, a in LEVELS.items() for ex in (True, False)}}}
    for enc, head, cells in ROWS:
        for pool, cell in cells.items():
            assert cell not in hires, f"{cell} is on the MC re-run list; seed 0 / 1e5 would not match"
            path = CERT / "per_query" / f"{cell.replace('/', '__')}.csv.gz"
            dd = load_dd(path)
            mean = float(dd.mean())
            b = battery[cell]
            # the export is the one the battery scored: same n, same means. The exports carry
            # six decimals per query, so the means agree to rounding, not bit for bit.
            assert b["n"] == len(dd) and abs(b["mean_deficit"] - mean) < 1e-6, (cell, b["n"], mean)
            assert abs(b["full_mean"] - full_mean(path)) < 1e-6, (cell, b["full_mean"])
            fl = Flips(len(dd))
            lo, hi = mean - 0.06, mean + 0.06
            rec = {"encoder": enc, "head": head, "corpus": "vidore", "pool": pool, "n": len(dd),
                   "mean_deficit": mean, "full_mean": full_mean(path), "bound_n_perm": N_PERM}
            for lv, a in LEVELS.items():
                for exact in (True, False):
                    tag = f"{lv}_{'exact' if exact else 'floored'}"
                    k = max_hits(a, exact)
                    rec[f"ub_{tag}"] = invert(lambda m: fl.hits_upper(dd, m), k, lo, hi, True)
                    rec[f"lb_{tag}"] = invert(lambda m: fl.hits_lower(dd, m), k, lo, hi, False)
            for lv in LEVELS:
                ub, lb = rec[f"ub_{lv}_exact"], rec[f"lb_{lv}_exact"]
                rec[f"outcome_{lv}"] = ("non-inferior" if ub < DELTA else
                                        "inferior" if lb > DELTA else "inconclusive")
            out[cell] = rec
            print(f"{enc:9s} {pool:5s} n={len(dd)} full {rec['full_mean']:.4f} d={mean:+.4f}  "
                  f"ub95 {rec['ub_95_exact']:.4f}  ubadj {rec['ub_adj_exact']:.4f}  "
                  f"lbadj {rec['lb_adj_exact']:.4f}  {rec['outcome_95']} / {rec['outcome_adj']}",
                  flush=True)
            del fl
    OUT.write_text(json.dumps(out, indent=1))
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
