"""Robustness of the certification battery to the choice of test statistic.

The pre-registered non-inferiority test is a sign-flip permutation test on
margin-shifted paired per-query nDCG@10 differences (scripts/r1_cert_tests.py).
Sign-flipping assumes symmetry under the null, which per-query nDCG differences
do not have (many are exactly zero), so the paper reports a resampling
calibration of the false-certification rate. This script adds the conventional
robustness pass a reviewer would ask for next: for every battery cell that ships
a per-query export, it re-runs the same one-sided non-inferiority hypothesis
(H0: E[d_q] >= 0.01) with

  * a paired one-sided Student t-test, and
  * a studentized (bootstrap-t) test, B resamples of the margin-shifted
    differences, p = P*(t* <= t_obs), floored at 1/B,

and compares certification verdicts with the shipped permutation battery at both
the nominal 0.05 level and the pre-registered Bonferroni threshold 0.05/n_tests.
The battery itself is NOT re-derived here; the shipped p-values are the
reference (scripts/r1_recert_from_export.py rebuilds them exactly).

Inputs: an artifact checkout carrying runs/r1_cert/per_query/*.csv.gz and
runs/r1_cert/noninferiority.json (the public artifact ships both).

    BENCH_ARTIFACT=/path/to/artifact BENCH_BOOT_B=100000 \
        .venv/bin/python scripts/r1_cert_robustness.py

Writes runs/r1_cert/robustness.json: per-cell p-values and verdicts plus the
frontier-agreement summary quoted in the paper.
"""

import csv
import glob
import gzip
import json
import os
from pathlib import Path

import numpy as np
from scipy import stats

MARGIN = 0.01
ALPHA = 0.05


def load_cell(path):
    full, meth = {}, {}
    with gzip.open(path, "rt") as fh:
        for r in csv.DictReader(fh):
            full[r["query_uid"]] = float(r["ndcg10_full"])
            meth[r["query_uid"]] = float(r["ndcg10_compressed"])
    uids = sorted(set(full) & set(meth))
    return np.array([full[u] - meth[u] for u in uids])


def boot_t_p(x, n_boot, seed=0, chunk=4000):
    """One-sided bootstrap-t p-value for H0: mean(x) >= 0 vs mean(x) < 0.

    t*_b = (mean*_b - mean(x)) / se*_b approximates the null distribution of the
    t statistic without assuming normality or symmetry; p = P*(t* <= t_obs).
    Degenerate resamples (all elements equal, se* = 0) are dropped rather than
    scored, matching how a t statistic is undefined there.
    """
    n = len(x)
    mean, se = x.mean(), x.std(ddof=1) / np.sqrt(n)
    t_obs = mean / se
    rng = np.random.default_rng(seed)
    below = kept = 0
    for start in range(0, n_boot, chunk):
        c = min(chunk, n_boot - start)
        xs = x[rng.integers(0, n, size=(c, n))]
        se_b = xs.std(axis=1, ddof=1) / np.sqrt(n)
        ok = se_b > 0
        t_b = (xs.mean(axis=1)[ok] - mean) / se_b[ok]
        below += int((t_b <= t_obs).sum())
        kept += int(ok.sum())
    return max(below / kept, 1.0 / n_boot), float(t_obs)


def main():
    artifact = Path(os.environ.get("BENCH_ARTIFACT", "."))
    n_boot = int(os.environ.get("BENCH_BOOT_B", 100_000))
    import sys
    reuse = None
    if "--reuse" in sys.argv:
        prev = json.loads(Path("runs/r1_cert/robustness.json").read_text())
        reuse = {k: v for k, v in prev.items() if not k.startswith("_")}
        n_boot = prev["_summary"]["n_boot"]
    shipped = json.loads((artifact / "runs/r1_cert/noninferiority.json").read_text())
    n_tests = shipped["_meta"]["n_tests"]
    corrected = ALPHA / n_tests
    files = sorted(glob.glob(str(artifact / "runs/r1_cert/per_query/*.csv.gz")))
    if not files:
        raise SystemExit(f"no exports under {artifact}/runs/r1_cert/per_query/")

    cells, disagree = {}, {"nominal": [], "corrected": []}
    for f in files:
        cell = Path(f).name[: -len(".csv.gz")].replace("__", "/")
        ref = shipped.get(cell)
        if ref is None:
            print(f"{cell:32s} not in shipped battery, skipped")
            continue
        d = load_cell(f)
        x = d - MARGIN
        if reuse is not None and cell in reuse:
            # --reuse: the t-test and bootstrap-t p-values do not depend on the permutation
            # estimator, so a battery rebuilt under (hits + 1) / (n_perm + 1) only needs the
            # verdict comparison redone, not 322 x B bootstrap resamples.
            p_t, p_b, t_obs = reuse[cell]["p_t"], reuse[cell]["p_boot"], reuse[cell]["t_obs"]
        else:
            p_t = float(stats.ttest_1samp(x, 0.0, alternative="less").pvalue)
            p_b, t_obs = boot_t_p(x, n_boot)
        rec = {"n": len(d), "mean_deficit": float(d.mean()), "p_perm": ref["p"],
               "p_t": p_t, "p_boot": p_b, "t_obs": t_obs}
        for level, thr in (("nominal", ALPHA), ("corrected", corrected)):
            v = {"perm": ref["p"] < thr, "t": p_t < thr, "boot": p_b < thr}
            rec[f"verdict_{level}"] = v
            if len(set(v.values())) > 1:
                disagree[level].append(cell)
        cells[cell] = rec
        print(f"{cell:32s} n={len(d):4d} deficit={d.mean():+.4f} "
              f"p_perm={ref['p']:.2e} p_t={p_t:.2e} p_boot={p_b:.2e}")

    missing = sorted(k for k in shipped if k != "_meta" and k not in cells)
    summary = {
        "n_tests_family": n_tests,
        "n_cells_with_export": len(cells),
        "cells_without_export": missing,
        "bonferroni_threshold": corrected,
        "n_boot": n_boot,
        "certified": {m: {lvl: sum(c[f"verdict_{lvl}"][m] for c in cells.values())
                          for lvl in ("nominal", "corrected")}
                      for m in ("perm", "t", "boot")},
        "disagreements": disagree,
    }
    out = Path("runs/r1_cert/robustness.json")
    out.write_text(json.dumps({"_summary": summary, **cells}, indent=1))
    print(f"\nfamily {n_tests}, exports {len(cells)}, missing {len(missing)}")
    for m in ("perm", "t", "boot"):
        c = summary["certified"][m]
        print(f"  {m:5s}: {c['nominal']} nominal, {c['corrected']} corrected")
    for lvl in ("nominal", "corrected"):
        print(f"  {lvl} disagreements: {len(disagree[lvl])}")
        for c in disagree[lvl]:
            r = cells[c]
            print(f"    {c}: p_perm={r['p_perm']:.2e} p_t={r['p_t']:.2e} "
                  f"p_boot={r['p_boot']:.2e} deficit={r['mean_deficit']:+.4f}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
