"""Archive the R1 certification evidence as JSON: one record per (corpus, method)
non-inferiority test (margin 0.01, sign-flip permutation of margin-shifted paired
per-query differences, 10^4 flips) plus deep-ladder scale-interaction slopes
(per-query OLS on log2 size, Student-t Upper95, within-query permutation p) for the
new operators. Written to runs/r1_cert/*.json so certificates cited in the paper are
reproducible artifacts, not transcript lore.

    PYTHONPATH=src:scripts .venv/bin/python scripts/r1_cert_tests.py
"""

import glob
import json
from pathlib import Path

import numpy as np


def per_query(pattern):
    import pandas as pd
    from ranx import Qrels, Run, evaluate

    hits = sorted(glob.glob(f"runs/{pattern}"))
    assert hits, pattern
    d = hits[-1]
    df = pd.read_parquet(f"{d}/run.parquet")
    qrels = json.load(open(f"{d}/qrels.json"))
    rd = {}
    for q, g in df.groupby("query_uid"):
        rd[str(q)] = dict(zip(g.doc_id.astype(str), g.score))
    q = Qrels({k: {dk: int(dv) for dk, dv in v.items()} for k, v in qrels.items()})
    return d, dict(zip(list(rd.keys()), evaluate(q, Run(rd), "ndcg@10", return_mean=False)))


def noninferiority(full, method, margin=0.01, n_perm=10_000, seed=0):
    cm = sorted(set(full) & set(method))
    dd = np.array([full[u] - method[u] for u in cm])
    sh = dd - margin
    rng = np.random.default_rng(seed)
    flips = rng.choice([-1, 1], size=(n_perm, len(dd)))
    p = max(float(((flips * np.abs(sh)).mean(axis=1) <= sh.mean()).mean()), 1.0 / n_perm)
    return {"n": len(cm), "mean_deficit": float(dd.mean()), "margin": margin,
            "p": p, "certified": bool(p < 0.05)}


def ladder_slopes(model, method, points=(500, 2000, 8000, 19000), seeds=("s0", "s1", "s2")):
    """Per-query OLS slope of paired degradation on log2 size over seed-mean
    trajectories; mean slope, Student-t one-sided 95% upper bound, within-query
    permutation p (size labels shuffled per query, two-sided)."""
    from scipy import stats

    per_point = {}
    for pt in points:
        fs, ms = [], []
        for s in seeds:
            _, f = per_query(f"*{model}*vidore_v3_image_r1_{pt}_{s}_full")
            _, m = per_query(f"*{model}*vidore_v3_image_r1_{pt}_{s}_{method}")
            fs.append(f)
            ms.append(m)
        uids = sorted(set(fs[0]) & set(ms[0]))
        per_point[pt] = {u: np.mean([f[u] for f in fs]) - np.mean([m[u] for m in ms])
                         for u in uids}
    uids = sorted(set.intersection(*(set(v) for v in per_point.values())))
    x = np.log2(np.array(points, dtype=float))
    xc = x - x.mean()
    y = np.array([[per_point[pt][u] for pt in points] for u in uids])  # [nq, npts]
    slopes = (y * xc).sum(axis=1) / (xc ** 2).sum()
    n = len(slopes)
    mean, se = float(slopes.mean()), float(slopes.std(ddof=1) / np.sqrt(n))
    upper95 = mean + float(stats.t.ppf(0.95, n - 1)) * se
    rng = np.random.default_rng(0)
    obs = mean
    perm = np.empty(10_000)
    for i in range(10_000):
        yp = np.take_along_axis(y, rng.permuted(np.tile(np.arange(len(points)), (n, 1)), axis=1), axis=1)
        perm[i] = ((yp * xc).sum(axis=1) / (xc ** 2).sum()).mean()
    p = max(float((np.abs(perm) >= abs(obs)).mean()), 1e-4)
    t_p = float(stats.ttest_1samp(slopes, 0.0).pvalue)
    w_p = float(stats.wilcoxon(slopes).pvalue)
    return {"n_queries": n, "slope": mean, "upper95": upper95, "perm_p": p,
            "t_p": t_p, "wilcoxon_p": w_p}


def main():
    out = Path("runs/r1_cert")
    out.mkdir(parents=True, exist_ok=True)
    cn = "colnomic-multimodal-7b"
    corpora = {
        "czreg": (f"*{cn}*sujb_image_r1_all_s0_full", f"*{cn}*sujb_image_r1_all_s0_{{m}}"),
        "mmdocir": (f"*{cn}*mmdocir_image_r1_all_s0_full", f"*{cn}*mmdocir_image_r1_all_s0_{{m}}"),
        "wide19k": (f"*{cn}*vidore_v3_image_r1_all_s0_full", f"*{cn}*vidore_v3_image_r1_wide19k_s0_{{m}}"),
        "wide40k": (f"*{cn}*vidore_v3_image_r1_wide40k_s0_full", f"*{cn}*vidore_v3_image_r1_wide40k_s0_{{m}}"),
        "wide150k": (f"*{cn}*vidore_v3_image_r1_wide150k_s0_full", f"*{cn}*vidore_v3_image_r1_wide150k_s0_{{m}}"),
    }
    methods = ["eq1", "eq2", "eq3", "xb2", "pool50", "rq2", "rq3"]
    cert = {}
    for cname, (fp, mp) in corpora.items():
        try:
            _, full = per_query(fp)
        except AssertionError:
            continue
        for m in methods:
            try:
                run_dir, meth = per_query(mp.format(m=m))
            except AssertionError:
                continue
            rec = noninferiority(full, meth)
            rec["run_dir"] = Path(run_dir).name
            cert[f"{cname}/{m}"] = rec
            print(f"{cname:9s} {m:7s} deficit={rec['mean_deficit']:+.4f} p={rec['p']:.4f} cert={rec['certified']}")
    (out / "noninferiority.json").write_text(json.dumps(cert, indent=1))

    slopes = {}
    for m in ["eq3", "xb2"]:
        try:
            slopes[m] = ladder_slopes(cn, m)
            print(f"slope {m}: {slopes[m]}")
        except AssertionError as e:
            print(f"slope {m}: missing runs ({e})")
    (out / "interaction_new_ops.json").write_text(json.dumps(slopes, indent=1))
    print(f"-> {out}/noninferiority.json, {out}/interaction_new_ops.json")


if __name__ == "__main__":
    main()
