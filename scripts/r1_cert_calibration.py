"""Calibration of the sign-flip non-inferiority test at the null boundary.

The battery's test (scripts/r1_cert_tests.py: noninferiority) sign-flips
margin-shifted paired per-query nDCG@10 differences. Sign-flipping is exact
under symmetry, which per-query nDCG differences do not have; the paper
therefore reports the test's false-certification rate under the boundary null.
This script IS that check, fully specified so a reader can rerun it:

  * Source populations: the real per-query difference vectors of four battery
    cells shipped in the artifact's per-query export, chosen for shape
    diversity (heavy zero mass, certified floor, clear refusal, negative
    deficit). Their zero fraction, skewness and excess kurtosis are recorded,
    since a zero point mass alone does not establish asymmetry.
  * Boundary null: each population is translated so its true mean deficit
    equals the margin exactly, d0 = d - mean(d) + 0.01. Translation preserves
    every shape property the symmetry assumption is worried about.
  * One replicate: draw n queries iid with replacement from d0, run the same
    statistic as the battery (B sign-flip patterns on the absolute shifted
    differences, p = (hits + 1) / (B + 1)), certify if p < alpha.
  * Levels: nominal 0.05 and 0.01, and the Bonferroni threshold 0.05/344 the
    corrected certificates actually use -- calibration near 0.05 does not
    establish calibration there, which is the point of this file.
  * n = 92 (the sweep's query count; drawn from the high-power populations,
    the sweep's own per-query exports not being part of the battery) and the
    population's native n. False-certification rates carry exact
    Clopper--Pearson 95% intervals.

B = 50,000 flips per replicate (p-floor 2e-5) against the shipped battery's
100,000; both floors sit below the corrected threshold, so the certification
event differs only in Monte-Carlo granularity. Flip patterns are regenerated
per chunk of replicates; the flip GEMM runs in float32 (documented, its
rounding is orders of magnitude below the Monte-Carlo noise).

    BENCH_ARTIFACT=/path/to/artifact .venv/bin/python scripts/r1_cert_calibration.py

Writes runs/r1_cert/calibration.json.
"""

import json
import os
import zlib
from pathlib import Path

import numpy as np
from scipy import stats

MARGIN = 0.01
N_TESTS = 344
LEVELS = {"nominal_05": 0.05, "nominal_01": 0.01, "corrected": 0.05 / N_TESTS}
B_FLIPS = 50_000
REPS_92 = 200_000
REPS_NATIVE = 30_000
SOURCES = ["ce-19k/bin", "wide19k/eq3", "mmdocir/eq1", "colpali19k/eq3"]


def load_cell(artifact, cell):
    import csv
    import gzip

    f = artifact / "runs/r1_cert/per_query" / (cell.replace("/", "__") + ".csv.gz")
    full, meth = {}, {}
    with gzip.open(f, "rt") as fh:
        for r in csv.DictReader(fh):
            full[r["query_uid"]] = float(r["ndcg10_full"])
            meth[r["query_uid"]] = float(r["ndcg10_compressed"])
    uids = sorted(set(full) & set(meth))
    return np.array([full[u] - meth[u] for u in uids])


def false_cert_rates(d0, n, reps, rng, rep_chunk=250, flip_chunk=5000):
    """Fraction of boundary-null replicates certified at each level.

    The p-value is (hits + 1) / (B + 1), the estimator the battery now uses
    (scripts/r1_cert_tests.perm_p). The previous floored estimator max(hits / B, 1 / B) is
    evaluated on the SAME flip counts and reported beside it as `certified_floored`, so the
    change is measured on identical draws rather than on a fresh Monte-Carlo run.
    """
    thresholds = np.array(sorted(LEVELS.values()))
    counts = np.zeros(len(thresholds), dtype=np.int64)
    counts_floored = np.zeros(len(thresholds), dtype=np.int64)
    done = 0
    while done < reps:
        r = min(rep_chunk, reps - done)
        x = rng.choice(d0, size=(n, r)).astype(np.float32) - np.float32(MARGIN)
        a = np.abs(x)
        obs = x.sum(axis=0)  # certify when few flip patterns score <= obs
        below = np.zeros(r, dtype=np.int64)
        for start in range(0, B_FLIPS, flip_chunk):
            c = min(flip_chunk, B_FLIPS - start)
            f = (rng.integers(0, 2, size=(c, n), dtype=np.int8) * 2 - 1).astype(np.float32)
            below += (f @ a <= obs).sum(axis=0)
        p = (below + 1) / (B_FLIPS + 1)
        p_floored = np.maximum(below / B_FLIPS, 1.0 / B_FLIPS)
        counts += (p[None, :] < thresholds[:, None]).sum(axis=1)
        counts_floored += (p_floored[None, :] < thresholds[:, None]).sum(axis=1)
        done += r
    out = {}
    order = list(sorted(LEVELS.values()))
    for name, alpha in LEVELS.items():
        k = int(counts[order.index(alpha)])
        kf = int(counts_floored[order.index(alpha)])
        ci = stats.binomtest(k, reps).proportion_ci(0.95, method="exact")
        out[name] = {"alpha": alpha, "certified": k, "reps": reps,
                     "rate": k / reps, "ci95": [ci.low, ci.high],
                     "certified_floored": kf, "rate_floored": kf / reps}
    return out


def main():
    artifact = Path(os.environ.get("BENCH_ARTIFACT", "."))
    results = {"_design": {
        "margin": MARGIN, "n_flips": B_FLIPS, "p_floor": 1.0 / (B_FLIPS + 1),
        "p_estimator": "(hits + 1) / (B + 1); rate_floored = max(hits / B, 1 / B) on the same draws",
        "boundary_null": "d - mean(d) + margin (translation, shape preserved)",
        "levels": LEVELS, "reps": {"n=92": REPS_92, "native": REPS_NATIVE},
        "sources": SOURCES, "seed": 0,
        "note": ("n=92 draws from the high-power populations; the 92-query sweep's "
                 "own per-query exports are not part of the battery. Shipped battery "
                 "uses 100,000 flips; both p-floors lie below the corrected threshold."),
    }}
    for cell in SOURCES:
        d = load_cell(artifact, cell)
        d0 = d - d.mean() + MARGIN
        rec = {"n_native": len(d), "mean_deficit": float(d.mean()),
               "zero_fraction": float((d == 0).mean()),
               "skewness": float(stats.skew(d)),
               "excess_kurtosis": float(stats.kurtosis(d))}
        for label, n, reps in (("n=92", 92, REPS_92), ("native", len(d), REPS_NATIVE)):
            rng = np.random.default_rng(zlib.crc32(f"{cell}|{label}".encode()))
            rec[label] = false_cert_rates(d0, n, reps, rng)
            for lname, r in rec[label].items():
                print(f"{cell:16s} {label:7s} {lname:10s} alpha={r['alpha']:.2e} "
                      f"rate={r['rate']:.2e} [{r['ci95'][0]:.2e}, {r['ci95'][1]:.2e}] "
                      f"({r['certified']}/{r['reps']})", flush=True)
        results[cell] = rec
    out = Path("runs/r1_cert/calibration.json")
    out.write_text(json.dumps(results, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
