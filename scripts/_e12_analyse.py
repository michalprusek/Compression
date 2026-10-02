"""Analyse E1 and E2 exactly as pre-registered.

  E1: runs/r1_cert/PREREGISTRATION_matched_width_heads.md   -> runs/r1_cert/matched_width_heads.json
  E2: runs/r1_cert/PREREGISTRATION_head_vs_untrained_128.md -> runs/r1_cert/e2_head_vs_pca_vs_haar.json

Binarization-only deficit per query, each arm against ITS OWN full-precision projected index
(never the ledger's mean_diff, which is against the native index). Every cell, the trained
comparators included, is re-scored here from its run dir with deterministic tie-breaking
(score desc, doc_id asc) and Phipson-Smyth p = (hits+1)/(n_perm+1).

    PYTHONPATH=src:scripts .venv/bin/python scripts/_e12_analyse.py [--e1] [--e2]
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

import glob
import os

from ranx import Qrels, Run, evaluate

B_BOOT = 100_000
N_PERM = 100_000
EQ_BAND = 0.005
PQ_DIR = Path("runs/r1_cert/per_query")


def tie_break(run: dict) -> dict:
    """Deterministic order among tied scores: score descending, then doc_id ascending; scores
    replaced by strictly decreasing ranks so no downstream (unstable) sort can reorder ties.
    Byte-identical duplicate pages get bit-identical scores, and an arbitrary order among them
    is paired noise between a full and a compressed run. Rank metrics depend only on order."""
    out = {}
    for q, docs in run.items():
        items = sorted(docs.items(), key=lambda kv: (-float(kv[1]), str(kv[0])))
        out[q] = {str(d): float(len(items) - i) for i, (d, _) in enumerate(items)}
    return out


def per_query(pattern: str):
    """(run_dir, {query_uid: nDCG@10}) for exactly one configuration, tie-aware."""
    hits = sorted(glob.glob(f"runs/{pattern}"))
    assert hits, pattern
    configs = {os.path.basename(h).split("_", 1)[1] for h in hits}
    assert len(configs) == 1, f"{pattern!r} matched {sorted(configs)}"
    d = hits[-1]
    df = pd.read_parquet(f"{d}/run.parquet")
    qrels = json.load(open(f"{d}/qrels.json"))
    rd = {str(q): dict(zip(g.doc_id.astype(str), g.score)) for q, g in df.groupby("query_uid")}
    rd = tie_break(rd)
    q = Qrels({k: {dk: int(dv) for dk, dv in v.items()} for k, v in qrels.items()})
    return d, dict(zip(list(rd.keys()), evaluate(q, Run(rd), "ndcg@10", return_mean=False)))


def noninferiority(full: dict, comp: dict, margin: float = 0.01, n_perm: int = 100_000,
                   seed: int = 0) -> dict:
    """The paper's test (shift by the margin, sign-flip), p = (hits+1)/(n_perm+1)."""
    uids = sorted(set(full) & set(comp))
    assert len(uids) >= 30
    dd = np.array([full[u] - comp[u] for u in uids])
    sh = dd - margin
    rng = np.random.default_rng(seed)
    hits = 0
    for i in range(0, n_perm, 10_000):
        flips = rng.choice([-1, 1], size=(min(10_000, n_perm - i), len(dd)))
        hits += int(((flips * np.abs(sh)).mean(axis=1) <= sh.mean()).sum())
    p = (hits + 1) / (n_perm + 1)
    return {"n": len(uids), "mean_deficit": float(dd.mean()), "margin": margin, "hits": hits,
            "p": p, "p_estimator": "(hits+1)/(n_perm+1)"}


def export(cell: str, method: str, full: dict, comp: dict) -> str:
    """Ship the paired per-query scores in the battery's own export format."""
    PQ_DIR.mkdir(parents=True, exist_ok=True)
    uids = sorted(set(full) & set(comp))
    p = PQ_DIR / f"{cell}__{method}.csv.gz"
    pd.DataFrame({"query_uid": uids, "ndcg10_full": [full[u] for u in uids],
                  "ndcg10_compressed": [comp[u] for u in uids]}).to_csv(p, index=False)
    return str(p)


def shipped_deficit(model: str) -> tuple:
    """Trained comparator, recomputed tie-aware from the shipped checkpoint's own run dirs."""
    _, f = per_query(f"*_{model}_vidore_v3_image_r1_all_s0_full")
    _, b = per_query(f"*_{model}_vidore_v3_image_r1_all_s0_bin")
    return {u: f[u] - b[u] for u in set(f) & set(b)}, float(np.mean(list(f.values())))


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
    return noninferiority(full, comp, margin=0.01, n_perm=N_PERM, seed=0)


def cell_pair(model: str, method: str, suffix: str):
    fd, f = per_query(f"*_{model}_vidore_v3_image_r1_all_s0_{method}_{suffix}")
    bd, b = per_query(f"*_{model}_vidore_v3_image_r1_all_s0_bin-{method}_{suffix}")
    return fd, f, bd, b


def e1():
    pairs = [("nemotron-colembed-v2-8b", "ce", "tomoro-colqwen3-8b", "Tomoro-8B"),
             ("nemotron-colembed-v2-4b", "c4b", "tomoro-colqwen3-4b", "Tomoro-4B")]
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
                r.update({"untrained": key, "trained": f"{tcell} full vs bin ({tname})",
                          "trained_deficit": float(np.mean(list(head_d.values())))})
                out["primary"][f"{short}-pca320_vs_{tname}"] = r
    thr = 0.05 / len(out["secondary"])
    for r in out["secondary"].values():
        r["certified_family"] = bool(r["p"] <= thr)
    out["secondary_threshold"] = thr
    Path("runs/r1_cert/matched_width_heads.json").write_text(json.dumps(out, indent=1))
    return out


def e2():
    models = [("colmodernvbert-pre", "colmodernvbert"), ("colsmol-500m-pre", "colsmol-500m"),
              ("colpali-v1.3-pre", "colpali-v1.3")]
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
        r["certified_family"] = bool(r["p"] <= thr)
    out["secondary_ni_threshold"] = thr
    Path("runs/r1_cert/e2_head_vs_pca_vs_haar.json").write_text(json.dumps(out, indent=1))
    return out


def e3():
    """Widening evaluation for colnomic-multimodal-7b-pre (PREREGISTRATION_widening_RULE.md and
    the filed PREREGISTRATION_widening_colnomic-multimodal-7b-pre.md: primary R2 = NARROW)."""
    M, P = "colnomic-multimodal-7b-pre", "colnomic-multimodal-7b"
    fd, f = per_query(f"*_{M}_vidore_v3_image_r1_all_s0_full")
    out = {"prereg": f"runs/r1_cert/PREREGISTRATION_widening_{M}.md",
           "rule": "runs/r1_cert/PREREGISTRATION_widening_RULE.md", "run_full": fd,
           "full_ndcg": float(np.mean(list(f.values()))), "cells": {}}
    for m in ("bin", "eq1", "eq2", "eq3"):
        md, c = per_query(f"*_{M}_vidore_v3_image_r1_all_s0_{m}")
        r = noninferiority(f, c, margin=0.01, n_perm=N_PERM, seed=0)
        r.update({"run": md, "ndcg": float(np.mean(list(c.values()))),
                  "export": export(f"e3-{M}", m, f, c)})
        out["cells"][m] = r
    # parent: its own full and bin runs, re-scored tie-aware (the battery carries only a ledger
    # aggregate, no test, for this cell)
    pd_, pf = per_query(f"*_{P}_vidore_v3_image_r1_all_s0_full")
    _, pb = per_query(f"*_{P}_vidore_v3_image_r1_all_s0_bin")
    par = {u: pf[u] - pb[u] for u in set(pf) & set(pb)}
    _, b = per_query(f"*_{M}_vidore_v3_image_r1_all_s0_bin")
    pre = {u: f[u] - b[u] for u in set(f) & set(b)}
    out["parent"] = {"run_full": pd_, "full_ndcg": float(np.mean(list(pf.values()))),
                     "bin_deficit": float(np.mean(list(par.values())))}
    out["quality_ratio_pre_over_parent"] = out["full_ndcg"] / out["parent"]["full_ndcg"]
    out["P2_deficit_falls"] = paired_ci(pre, par, alpha=0.05)
    out["P2_held"] = bool(out["cells"]["bin"]["mean_deficit"] < out["parent"]["bin_deficit"])
    certified = out["cells"]["bin"]["p"] <= 0.05
    out["primary_R2_NARROW"] = {"bin_certifies_nominal": certified,
                                "prediction_held": not certified,
                                "falsifier": "R2 NARROW but 8x binarization certifies"}
    d = {m: out["cells"][m]["mean_deficit"] for m in ("eq3", "eq2", "eq1")}
    out["side_eigq_order_held"] = bool(d["eq3"] < d["eq2"] < d["eq1"])
    Path(f"runs/r1_cert/widening_eval_{M}.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--e1", action="store_true")
    ap.add_argument("--e2", action="store_true")
    ap.add_argument("--e3", action="store_true")
    a = ap.parse_args()
    if a.e1:
        r = e1()
        print(json.dumps({"primary": r["primary"], "cells": {k: v["bin_only_deficit"] for k, v in r["cells"].items()}}, indent=1))
    if a.e2:
        r = e2()
        print(json.dumps({"primary": r["primary"], "hook": r["hook_validation"],
                          "cells": {k: v["bin_only_deficit"] for k, v in r["cells"].items()}}, indent=1, default=str))
    if a.e3:
        r = e3()
        print(json.dumps({k: v for k, v in r.items() if k != "cells"}, indent=1, default=str))
        print({m: (round(c["ndcg"], 4), round(c["mean_deficit"], 4), c["p"]) for m, c in r["cells"].items()})
