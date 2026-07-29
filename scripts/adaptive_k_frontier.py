#!/usr/bin/env python
"""nDCG-vs-k frontier: which method maximizes nDCG@k at the smallest k on dense cosine,
and where is the production knee?

Compares deployable families against the per-query ORACLE:
  fixed-k           sweep k
  abs-thresh tau    keep docs with cosine score >= tau (one global threshold)
  rel-thresh a*max  keep docs with score >= a * max_score(query)  (per-query scale calib.)
  z-thresh m+z*sd   keep docs with score >= mean+z*std over the pool (per-query noise calib.)
  oracle-ndcg       per query argmax_k nDCG@k        (label-aware ceiling for nDCG@k)
  oracle-recall@R   per query minimal k with recall>=R (label-aware ceiling for recall)

Everything via per-query prefix arrays -> all sweeps are cheap. Metrics are means over
the 2419 EN queries, matching the earlier ladder (nDCG@k linear gain, recall vs all relevant).
"""

import json

import numpy as np
import pandas as pd

from bench.paths import RUNS_DIR
from bench.schema import load_qrels, load_queries, qrels_to_ranx_dict

COSINE_RUN = "20260616-143915_qwen3-vl-embedding-8b_vidore_v3_image_subset_top1k"
DATASET = "vidore_v3"


def build(run, qrels, qset):
    """Per query: gains in rank order, dcg/idcg prefix sums, recall prefix, scores, rel_total."""
    df = pd.read_parquet(RUNS_DIR / run / "run.parquet")
    df = df[df["query_uid"].isin(qset)]
    out = []
    for quid, g in df.groupby("query_uid", sort=False):
        g = g.sort_values("rank")
        rel = qrels.get(quid, {})
        rel_total = sum(1 for v in rel.values() if v > 0)
        if rel_total == 0:
            continue
        gains = np.array([rel.get(d, 0) for d in g["doc_id"]], float)
        scores = g["score"].to_numpy(float)
        n = len(gains)
        disc = 1.0 / np.log2(np.arange(2, n + 2))
        dcg_pref = np.cumsum(gains * disc)
        ideal = np.sort(np.fromiter((v for v in rel.values()), float))[::-1]
        idisc = 1.0 / np.log2(np.arange(2, len(ideal) + 2))
        idcg_pref = np.cumsum(ideal * idisc)
        recall_pref = np.cumsum(gains > 0) / rel_total
        out.append(dict(scores=scores, dcg=dcg_pref, idcg=idcg_pref,
                        rec=recall_pref, rel_total=rel_total, gains=gains, n=n))
    return out


def eval_k_per_query(q, k):
    k = max(1, min(k, q["n"]))
    nrel = len(q["idcg"])
    ndcg = q["dcg"][k - 1] / q["idcg"][min(k, nrel) - 1] if nrel else 0.0
    rec = q["rec"][k - 1]
    hit = float((q["gains"][:k] > 0).sum())
    prec = hit / k
    return ndcg, rec, prec, k


def agg(per):  # per: list of (ndcg,rec,prec,k)
    a = np.array(per, float)
    ks = a[:, 3]
    return dict(ndcg=float(a[:, 0].mean()), recall=float(a[:, 1].mean()),
                prec=float(a[:, 2].mean()), mean_k=float(ks.mean()),
                p50=int(np.percentile(ks, 50)), p90=int(np.percentile(ks, 90)),
                kmax=int(ks.max()))


def fmt(label, s):
    return (f"{label:<22} mean-k={s['mean_k']:7.2f}  nDCG@k={s['ndcg']:.4f}  "
            f"recall@k={s['recall']:.3f}  prec@k={s['prec']:.3f}  "
            f"k(p50/p90/max)={s['p50']}/{s['p90']}/{s['kmax']}")


def main():
    qrels = qrels_to_ranx_dict(load_qrels(DATASET))
    en = set(load_queries(DATASET, ["english"])["query_uid"])
    Q = build(COSINE_RUN, qrels, en)
    print(f"queries={len(Q)}")

    rows = {}

    # fixed-k
    print(f"\n=== fixed-k sweep ===")
    for k in [1, 2, 3, 5, 7, 10, 15, 20, 30, 50]:
        s = agg([eval_k_per_query(q, k) for q in Q])
        rows[f"fixed@{k}"] = s
        print(" " + fmt(f"fixed@{k}", s))

    # absolute threshold tau
    print(f"\n=== abs-threshold tau (keep score>=tau) ===")
    for tau in [0.30, 0.32, 0.34, 0.36, 0.38, 0.40, 0.42, 0.44, 0.46]:
        per = []
        for q in Q:
            k = int((q["scores"] >= tau).sum())
            per.append(eval_k_per_query(q, max(1, k)))
        s = agg(per)
        rows[f"tau={tau}"] = s
        print(" " + fmt(f"tau={tau}", s))

    # relative threshold a*max
    print(f"\n=== rel-threshold a*max_score (per-query scale) ===")
    for a in [0.80, 0.85, 0.88, 0.90, 0.92, 0.94, 0.96]:
        per = []
        for q in Q:
            k = int((q["scores"] >= a * q["scores"][0]).sum())
            per.append(eval_k_per_query(q, max(1, k)))
        s = agg(per)
        rows[f"rel={a}"] = s
        print(" " + fmt(f"a={a}", s))

    # z-score threshold mean+z*std over pool
    print(f"\n=== z-threshold mean+z*std (per-query noise calib.) ===")
    for z in [1.0, 1.5, 2.0, 2.5, 3.0, 3.5]:
        per = []
        for q in Q:
            thr = q["scores"].mean() + z * q["scores"].std()
            k = int((q["scores"] >= thr).sum())
            per.append(eval_k_per_query(q, max(1, k)))
        s = agg(per)
        rows[f"z={z}"] = s
        print(" " + fmt(f"z={z}", s))

    # oracle: argmax_k nDCG@k per query
    print(f"\n=== ORACLE (label-aware ceilings) ===")
    per = []
    for q in Q:
        nrel = len(q["idcg"])
        kk = np.arange(1, q["n"] + 1)
        idcg_k = q["idcg"][np.minimum(kk, nrel) - 1]
        ndcg_curve = q["dcg"] / idcg_k
        kstar = int(np.argmax(ndcg_curve)) + 1
        per.append(eval_k_per_query(q, kstar))
    s = agg(per)
    rows["oracle-ndcg"] = s
    print(" " + fmt("oracle argmax nDCG@k", s))

    for R in [0.8, 0.9, 1.0]:
        per = []
        for q in Q:
            idx = np.argmax(q["rec"] >= R)  # first index reaching R (0 if never -> handle)
            k = int(idx + 1) if q["rec"][idx] >= R else q["n"]
            per.append(eval_k_per_query(q, k))
        s = agg(per)
        rows[f"oracle-recall>={R}"] = s
        print(" " + fmt(f"oracle min-k recall>={R}", s))

    # efficiency: nDCG@k per mean-k, and "knee" = max nDCG gain per doc vs fixed@1
    print(f"\n=== efficiency (nDCG@k gain per mean doc above k=1) ===")
    base = rows["fixed@1"]["ndcg"]
    cand = {k: v for k, v in rows.items() if not k.startswith("oracle")}
    for name, s in sorted(cand.items(), key=lambda kv: kv[1]["ndcg"] - 0.0):
        eff = (s["ndcg"] - base) / max(1e-9, s["mean_k"] - 1) if s["mean_k"] > 1 else 0.0
        rows[name]["eff_vs_k1"] = round(eff, 5)

    (RUNS_DIR / "adaptive_k_frontier.json").write_text(json.dumps(rows, indent=2))
    print(f"\nwrote {RUNS_DIR/'adaptive_k_frontier.json'}")


if __name__ == "__main__":
    main()
