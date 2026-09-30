"""Analyse E1 and E2 exactly as pre-registered.

  E1: runs/r1_cert/PREREGISTRATION_matched_width_heads.md   -> runs/r1_cert/matched_width_heads.json
  E2: runs/r1_cert/PREREGISTRATION_head_vs_untrained_128.md -> runs/r1_cert/head_vs_untrained_128.json

Binarization-only deficit per query, each arm against ITS OWN full-precision projected index
(never the ledger's mean_diff, which is against the native index). Trained comparators come
from the battery's shipped per-query exports (runs/r1_cert/per_query/<cell>__bin.csv.gz).

    PYTHONPATH=src:scripts .venv/bin/python scripts/_e12_analyse.py [--e1] [--e2]
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from r1_cert_tests import noninferiority, per_query

B_BOOT = 100_000
N_PERM = 100_000
EQ_BAND = 0.005
PQ_DIR = Path("runs/r1_cert/per_query")


def export(cell: str, method: str, full: dict, comp: dict) -> str:
    """Ship the paired per-query scores in the battery's own export format."""
    PQ_DIR.mkdir(parents=True, exist_ok=True)
    uids = sorted(set(full) & set(comp))
    p = PQ_DIR / f"{cell}__{method}.csv.gz"
    pd.DataFrame({"query_uid": uids, "ndcg10_full": [full[u] for u in uids],
                  "ndcg10_compressed": [comp[u] for u in uids]}).to_csv(p, index=False)
    return str(p)


def shipped_deficit(cell: str) -> dict:
    d = pd.read_csv(PQ_DIR / f"{cell}__bin.csv.gz")
    return dict(zip(d.query_uid.astype(str), d.ndcg10_full - d.ndcg10_compressed)), \
        float(d.ndcg10_full.mean())


def paired_ci(a: dict, b: dict, alpha: float, seed: int = 0) -> dict:
    """Delta = mean_q[a_q - b_q] with a two-sided percentile paired-bootstrap CI at 1-alpha."""
    uids = sorted(set(a) & set(b))
    assert len(uids) >= 1000, f"only {len(uids)} paired queries"
    x = np.array([a[u] - b[u] for u in uids])
    rng = np.random.default_rng(seed)
    means = np.empty(B_BOOT)
    for i in range(0, B_BOOT, 5000):
        idx = rng.integers(0, len(x), size=(min(5000, B_BOOT - i), len(x)))
        means[i:i + len(idx)] = x[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    if lo >= -EQ_BAND and hi <= EQ_BAND:
        verdict = "equivalent (untrained ~ trained)"
    elif lo > 0:
        verdict = "head-specific: trained head binarizes better"
    elif hi < 0:
        verdict = "trained head binarizes worse"
    else:
        verdict = "inconclusive"
    return {"n": len(x), "delta": float(x.mean()), "ci_level": 1 - alpha,
            "ci": [float(lo), float(hi)], "verdict": verdict}


def ni(full: dict, comp: dict) -> dict:
    r = noninferiority(full, comp, margin=0.01, n_perm=N_PERM, seed=0)
    c = round(r["p"] * N_PERM) if r["p"] > 1.0 / N_PERM else 0
    r["p_plus1"] = (c + 1) / (N_PERM + 1)
    return r


def cell_pair(model: str, method: str, suffix: str):
    fd, f = per_query(f"*_{model}_vidore_v3_image_r1_all_s0_{method}_{suffix}")
    bd, b = per_query(f"*_{model}_vidore_v3_image_r1_all_s0_bin-{method}_{suffix}")
    return fd, f, bd, b


def e1():
    pairs = [("nemotron-colembed-v2-8b", "ce", "ts8-19k", "Tomoro-8B"),
             ("nemotron-colembed-v2-4b", "c4b", "ts4-19k", "Tomoro-4B")]
    out = {"prereg": "runs/r1_cert/PREREGISTRATION_matched_width_heads.md", "cells": {},
           "primary": {}, "secondary": {}}
    for model, short, tcell, tname in pairs:
        head_d, head_full = shipped_deficit(tcell)
        for k in (320, 256, 128):
            fd, f, bd, b = cell_pair(model, f"pca{k}", "mwidth")
            d = {u: f[u] - b[u] for u in set(f) & set(b)}
            key = f"{short}/pca{k}"
            out["cells"][key] = {"run_full": fd, "run_bin": bd,
                                 "ndcg_pca": float(np.mean(list(f.values()))),
                                 "ndcg_bin_pca": float(np.mean(list(b.values()))),
                                 "bin_only_deficit": float(np.mean(list(d.values()))),
                                 "export": export(f"e1-{short}", f"bin-pca{k}", f, b)}
            out["secondary"][key] = ni(f, b)
            if k == 320:
                r = paired_ci(d, head_d, alpha=0.05 / 2)
                r.update({"untrained": key, "trained": f"{tcell}/bin ({tname})",
                          "trained_deficit": float(np.mean(list(head_d.values())))})
                out["primary"][f"{short}-pca320_vs_{tname}"] = r
    thr = 0.05 / len(out["secondary"])
    for r in out["secondary"].values():
        r["certified_family"] = bool(r["p_plus1"] <= thr)
    out["secondary_threshold"] = thr
    Path("runs/r1_cert/matched_width_heads.json").write_text(json.dumps(out, indent=1))
    return out


def e2():
    models = [("colmodernvbert-pre", "cmvb-19k"), ("colsmol-500m-pre", "cs-19k"),
              ("colpali-v1.3-pre", "colpali19k")]
    out = {"prereg": "runs/r1_cert/PREREGISTRATION_head_vs_untrained_128.md", "cells": {},
           "hook_validation": {}, "primary": {}, "secondary_delta": {}, "secondary_ni": {}}
    for model, hcell in models:
        head_d, head_full = shipped_deficit(hcell)
        arms = {}
        for arm in ("headW", "pca", "haar"):
            fd, f, bd, b = cell_pair(model, "pca128", f"e2{arm}")
            d = {u: f[u] - b[u] for u in set(f) & set(b)}
            arms[arm] = d
            key = f"{model}/{arm}"
            out["cells"][key] = {"run_full": fd, "run_bin": bd,
                                 "ndcg_proj": float(np.mean(list(f.values()))),
                                 "ndcg_bin_proj": float(np.mean(list(b.values()))),
                                 "bin_only_deficit": float(np.mean(list(d.values()))),
                                 "export": export(f"e2-{model}-{arm}", "bin-pca128", f, b)}
            out["secondary_ni"][key] = ni(f, b)
            if arm == "headW":
                gap = out["cells"][key]["ndcg_proj"] - head_full
                proj = Path(f"runs/r1_cert/e2_projections_{model}.json")
                out["hook_validation"][model] = {
                    "shipped_full_ndcg": head_full, "headW_full_ndcg": out["cells"][key]["ndcg_proj"],
                    "gap": gap, "reproduces_within_0.002": bool(abs(gap) <= 0.002),
                    "projection_info": json.loads(proj.read_text()) if proj.exists() else None}
        out["primary"][f"{model}: PCA-128 vs shipped head"] = {
            **paired_ci(arms["pca"], head_d, alpha=0.05 / 3),
            "trained_deficit": float(np.mean(list(head_d.values())))}
        for arm, lab in (("haar", "Haar-128"), ("headW", "head W offline")):
            out["secondary_delta"][f"{model}: {lab} vs shipped head"] = paired_ci(
                arms[arm], head_d, alpha=0.05 / 6)
    thr = 0.05 / len(out["secondary_ni"])
    for r in out["secondary_ni"].values():
        r["certified_family"] = bool(r["p_plus1"] <= thr)
    out["secondary_ni_threshold"] = thr
    Path("runs/r1_cert/head_vs_untrained_128.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--e1", action="store_true")
    ap.add_argument("--e2", action="store_true")
    a = ap.parse_args()
    if a.e1:
        r = e1()
        print(json.dumps({"primary": r["primary"], "cells": {k: v["bin_only_deficit"] for k, v in r["cells"].items()}}, indent=1))
    if a.e2:
        r = e2()
        print(json.dumps({"primary": r["primary"], "hook": r["hook_validation"],
                          "cells": {k: v["bin_only_deficit"] for k, v in r["cells"].items()}}, indent=1, default=str))
