"""Evaluate PREREGISTRATION_defres.md: the three Qwen2.5-VL projected checkpoints at their shipped
resolution against the raised resolution the paper's main runs used.

Per checkpoint and resolution: native nDCG@10, patches/page and KB/page from the int8 cache (d=128,
one byte per dimension, the paper's accounting), and for each recipe the paired per-query deficit
with the one-sided non-inferiority test (H0: E[d] >= delta) and the one-sided inferiority test
(H0: E[d] <= delta), both sign-flip, p = (hits+1)/(B+1), B = 1e5, seed 0 -- reported outside the
344-test family. Runs on kajman from the repo root:

    PYTHONPATH=scripts:scripts/_rp_eval .venv/bin/python scripts/r1_defres_eval.py
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, "scripts/_rp_eval")
from r1_cert_tests import per_query, perm_p  # noqa: E402  (Phipson-Smyth version)

DELTA, B = 0.01, 100_000
PAIRS = [  # (label, raised model, raised point, defres model)
    ("ColNomic 7B", "colnomic-multimodal-7b", "all", "colnomic-multimodal-7b-defres"),
    ("ColNomic 3B", "colnomic-multimodal-3b", "all", "colnomic-multimodal-3b-defres"),
    ("ColQwen", "colqwen25-3b", "wide19k", "colqwen25-3b-defres"),
]
METHODS = ["bin", "pool50", "eq3"]
OUT = "runs/r1_cert/defres.json"


def tests(d):
    """Non-inferiority and inferiority p for per-query deficits d, same flip stream for both."""
    rng = np.random.default_rng(0)
    sh = d - DELTA
    obs = sh.mean()
    hits_ni = hits_inf = 0
    for _ in range(B // 10_000):
        f = rng.choice(np.array([-1, 1], dtype=np.int8), size=(10_000, len(d)))
        m = (f * np.abs(sh)).mean(axis=1)
        hits_ni += int((m <= obs).sum())
        hits_inf += int((m >= obs).sum())
    return perm_p(hits_ni, B), perm_p(hits_inf, B)


def cache_stats(model):
    lens = []
    for f in sorted(glob.glob(f"data/index/vidore_v3/{model}/image/mv_pooled_all/mv_*.npz")):
        lens.append(np.load(f)["lens"])
    lens = np.concatenate(lens) if lens else np.array([])
    return {"pages": int(len(lens)), "patches_per_page": float(lens.mean()) if len(lens) else None,
            "kb_per_page": float(lens.mean() * 128 / 1024) if len(lens) else None}


def pq(model, point, method):
    pat = f"*_{model}_vidore_v3_image_r1_{point}_s0_{method}"
    if not glob.glob(f"runs/{pat}"):
        return None, None
    return per_query(pat)


def main():
    out = {"_meta": {"prereg": "runs/r1_cert/PREREGISTRATION_defres.md", "delta": DELTA, "B": B,
                     "p_estimator": "(hits+1)/(B+1)", "outside_battery": True}}
    for label, raised, rpoint, defres in PAIRS:
        rec = {}
        for res, model, point in (("raised", raised, rpoint), ("default", defres, "all")):
            dfull, full = pq(model, point, "full")
            if full is None and res == "raised":
                dfull, full = pq(model, "all", "full")
            r = {"model": model, **cache_stats(model)}
            if full is None:
                r["status"] = "not run"
                rec[res] = r
                continue
            r["native_ndcg10"] = float(np.mean(list(full.values())))
            for m in METHODS:
                dm, comp = pq(model, point, m)
                if comp is None and res == "raised" and m == "eq3":
                    dm, comp = pq(model, "wide19k", m)
                if comp is None:
                    continue
                uids = sorted(set(full) & set(comp))
                d = np.array([full[u] - comp[u] for u in uids])
                p_ni, p_inf = tests(d)
                r[m] = {"n": len(d), "deficit": float(d.mean()), "p_noninferior": p_ni,
                        "p_inferior": p_inf, "certified_nominal": bool(p_ni < 0.05),
                        "inferior_nominal": bool(p_inf < 0.05), "run_full": os.path.basename(dfull),
                        "run": os.path.basename(dm)}
            rec[res] = r
        b = rec.get("default", {}).get("bin")
        rec["prediction_holds"] = None if b is None else bool(b["deficit"] > DELTA and not b["certified_nominal"])
        out[label] = rec
        print(label, json.dumps(rec, indent=1))
    json.dump(out, open(OUT, "w"), indent=1)
    print("->", OUT)


if __name__ == "__main__":
    main()
