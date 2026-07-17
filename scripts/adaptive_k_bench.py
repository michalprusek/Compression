#!/usr/bin/env python
"""Adaptive-K cutoff benchmark on dense cosine scores vs reranker scores.

Compares principled ways of choosing K (how many top pages to keep) directly from
the score distribution, per query, against fixed top-k and against the reranker:

  fixed-k            baseline (k = 1/3/5/10)
  otsu               Otsu between-class variance threshold on the pool's scores
  gap                largest first-difference gap (no safeguards)
  adaptive-k         Adaptive-k, EMNLP 2025 (gap in top-90%, +buffer B=5)
  taa-k              Tail-Aware Adaptive-k, ECML-PKDD 2026 (knee -> GPD+CvM tail stability)

Two experiments:
  (A) POOL ROBUSTNESS on cosine: each method on top-{20,50,100,1000} of the cosine
      top-1000 run, over all 2419 EN queries. Tests whether mean-k stays stable or
      scales with the pool (Otsu's failure mode).
  (B) MATCHED reranker comparison: on the 200 queries that have a reranker run,
      cosine-cutoff vs reranker-cutoff with the same methods.

Metrics are simple means over queries (matches the earlier Otsu ladder):
  mean-k, recall@k (vs all relevant), precision@k, nDCG@k (linear gain, ranx-style),
  plus k percentiles p50/p90/max.
"""

import json
import math
import sys
from collections import defaultdict
from multiprocessing import Pool, cpu_count

import numpy as np
import pandas as pd

from bench.paths import RUNS_DIR
from bench.schema import load_qrels, load_queries, qrels_to_ranx_dict

COSINE_RUN = "20260616-143915_qwen3-vl-embedding-8b_vidore_v3_image_subset_top1k"
RERANK_RUN = "20260616-142251_rerank_qwen3-vl-reranker-8b_vidore_v3_see-image_d20"
DATASET = "vidore_v3"
POOLS = [20, 50, 100, 1000]
RERANK_DEPTH = 20  # only the top-20 reranker scores are real cross-encoder scores


# ----------------------------- cutoff methods --------------------------------
# input: scores sorted descending (np.ndarray); output: k >= 1 (count kept)
def k_otsu(s: np.ndarray) -> int:
    n = len(s)
    if n < 2:
        return n
    csum = np.cumsum(s)
    total = csum[-1]
    ks = np.arange(1, n)
    w0 = ks / n
    mu0 = csum[:-1] / ks
    mu1 = (total - csum[:-1]) / (n - ks)
    bcv = w0 * (1 - w0) * (mu0 - mu1) ** 2
    return int(np.argmax(bcv) + 1)


def k_gap(s: np.ndarray, top_frac: float = 1.0, buffer: int = 0) -> int:
    n = len(s)
    if n < 2:
        return n
    g = s[:-1] - s[1:]
    lim = max(1, int(top_frac * len(g)))
    i = int(np.argmax(g[:lim]))
    return min(n, i + 1 + buffer)


def k_adaptive(s: np.ndarray) -> int:
    # Adaptive-k (EMNLP 2025): largest gap restricted to top 90%, + fixed buffer B=5
    return k_gap(s, top_frac=0.9, buffer=5)


def k_taa(s: np.ndarray, n_min: int = 5) -> int:
    # Tail-Aware Adaptive-k (ECML-PKDD 2026), Algorithm 1.
    from scipy.stats import cramervonmises, genpareto

    n = len(s)
    if n < n_min + 2:
        return n
    s = np.asarray(s, float)
    rng = s[0] - s[-1]
    if rng <= 0:
        return n
    # coarse: knee = argmax_i (y_i - x_i), x_i=i/N, y_i=(s_i-s_N)/(s_1-s_N)
    i_arr = np.arange(1, n + 1)
    d = (s - s[-1]) / rng - i_arr / n
    k_knee = int(np.argmax(d)) + 1  # 1-based
    delta = math.ceil(math.sqrt(n * math.log(n)))
    lo = max(1, k_knee - delta)
    hi = min(n, k_knee + delta)
    best_k, best_cvm = n, np.inf
    for k in range(lo, hi + 1):
        tail = s[k:]  # ranks k+1..n (i>k)
        if len(tail) < n_min:
            continue
        l_k = s[k - 1]  # score at rank k
        z = l_k - tail  # reflected positive exceedances (>=0)
        z = z[z >= 0]
        if len(z) < n_min or z.max() <= 0:
            continue
        try:
            c, _, scale = genpareto.fit(z, floc=0)
            if scale <= 0:
                continue
            cvm = cramervonmises(z, "genpareto", args=(c, 0, scale)).statistic
        except Exception:
            continue
        if cvm < best_cvm:
            best_cvm, best_k = cvm, k
    return best_k


# ----------------------------- metrics ---------------------------------------
def metrics_at_k(docs: list[str], k: int, rel: dict[str, int]) -> tuple[float, float, float]:
    sel = docs[:k]
    gains = np.array([rel.get(d, 0) for d in sel], float)
    n_rel = sum(1 for v in rel.values() if v > 0)
    hit = int((gains > 0).sum())
    recall = hit / n_rel if n_rel else 0.0
    prec = hit / k if k else 0.0
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float((gains * disc).sum())
    ideal = np.sort(np.fromiter((v for v in rel.values()), float))[::-1][:k]
    idcg = float((ideal / np.log2(np.arange(2, len(ideal) + 2))).sum()) if len(ideal) else 0.0
    ndcg = dcg / idcg if idcg > 0 else 0.0
    return recall, prec, ndcg


# methods that run per-pool on cosine
COSINE_METHODS = {
    "fixed@1": lambda s: 1,
    "fixed@3": lambda s: min(3, len(s)),
    "fixed@5": lambda s: min(5, len(s)),
    "fixed@10": lambda s: min(10, len(s)),
    "otsu": k_otsu,
    "gap(raw)": lambda s: k_gap(s, 1.0, 0),
    "adaptive-k": k_adaptive,
    "taa-k": k_taa,
}
ADAPTIVE_METHODS = {"otsu", "gap(raw)", "adaptive-k", "taa-k"}  # the shape-driven ones


def _worker_cosine(arg):
    docs, scores, rel = arg
    out = {}
    for P in POOLS:
        sP = scores[:P]
        dP = docs[:P]
        for name, fn in COSINE_METHODS.items():
            # fixed-k is pool-independent; compute once at the largest pool only
            if name.startswith("fixed@") and P != POOLS[-1]:
                continue
            k = int(fn(sP))
            out[(name, P)] = (*metrics_at_k(dP, k, rel), k)
    return out


def _worker_rerank(arg):
    docs, scores, rel = arg
    out = {}
    for name in ["fixed@1", "fixed@3", "fixed@5", "fixed@10", "otsu", "gap(raw)", "adaptive-k", "taa-k"]:
        fn = COSINE_METHODS[name]
        k = int(fn(scores))
        out[name] = (*metrics_at_k(docs, k, rel), k)
    return out


def build_perquery(run_dir, qrels, query_set, depth=None):
    df = pd.read_parquet(RUNS_DIR / run_dir / "run.parquet")
    df = df[df["query_uid"].isin(query_set)]
    rows = []
    for quid, g in df.groupby("query_uid", sort=False):
        g = g.sort_values("rank")
        if depth:
            g = g.head(depth)
        docs = g["doc_id"].tolist()
        scores = g["score"].to_numpy(float)
        rows.append((docs, scores, qrels.get(quid, {})))
    return rows


def summarize(results, key):
    recs, precs, ndcgs, ks = [], [], [], []
    for r in results:
        rec, pr, nd, k = r[key]
        recs.append(rec)
        precs.append(pr)
        ndcgs.append(nd)
        ks.append(k)
    ks = np.array(ks)
    return dict(
        mean_k=float(ks.mean()),
        recall=float(np.mean(recs)),
        prec=float(np.mean(precs)),
        ndcg=float(np.mean(ndcgs)),
        p50=int(np.percentile(ks, 50)),
        p90=int(np.percentile(ks, 90)),
        kmax=int(ks.max()),
    )


def fmt(name, s):
    return (f"{name:<16} mean-k={s['mean_k']:7.2f}  recall@k={s['recall']:.3f}  "
            f"prec@k={s['prec']:.3f}  nDCG@k={s['ndcg']:.3f}  "
            f"k(p50/p90/max)={s['p50']}/{s['p90']}/{s['kmax']}")


def main():
    qrels = qrels_to_ranx_dict(load_qrels(DATASET))
    en = set(load_queries(DATASET, ["english"])["query_uid"])
    nproc = min(32, cpu_count())

    # ---- Experiment A: pool robustness on cosine, all EN queries ----
    print(f"\n{'='*78}\n  (A) POOL ROBUSTNESS · cosine · ViDoRe v3 EN (n queries below)\n{'='*78}")
    rows = build_perquery(COSINE_RUN, qrels, en)
    print(f"  queries={len(rows)}  procs={nproc}")
    with Pool(nproc) as pool:
        res = pool.map(_worker_cosine, rows, chunksize=8)

    P_last = POOLS[-1]
    print(f"\n  -- fixed-k baselines (pool-independent) --")
    for name in ["fixed@1", "fixed@3", "fixed@5", "fixed@10"]:
        print("   " + fmt(name, summarize(res, (name, P_last))))
    for name in ["otsu", "gap(raw)", "adaptive-k", "taa-k"]:
        print(f"\n  -- {name} across pools --")
        for P in POOLS:
            print(f"   pool={P:<5}" + fmt("", summarize(res, (name, P))))

    # ---- Experiment B: matched reranker comparison, 200 queries ----
    print(f"\n\n{'='*78}\n  (B) MATCHED · reranker vs cosine · 200 reranked EN queries\n{'='*78}")
    rr_df = pd.read_parquet(RUNS_DIR / RERANK_RUN / "run.parquet")
    rr_qset = set(rr_df["query_uid"].unique())
    rr_qset &= en
    print(f"  matched queries={len(rr_qset)}")

    rr_rows = build_perquery(RERANK_RUN, qrels, rr_qset, depth=RERANK_DEPTH)
    cos_rows = build_perquery(COSINE_RUN, qrels, rr_qset, depth=100)  # cosine top-100 pool
    with Pool(nproc) as pool:
        rr_res = pool.map(_worker_rerank, rr_rows, chunksize=8)
        cos_res = pool.map(_worker_rerank, cos_rows, chunksize=8)

    print("\n  -- reranker scores (top-20 cross-encoder) --")
    for name in ["fixed@1", "fixed@3", "fixed@5", "fixed@10", "otsu", "gap(raw)", "adaptive-k", "taa-k"]:
        print("   " + fmt(name, summarize(rr_res, name)))
    print("\n  -- cosine scores (top-100 pool), SAME 200 queries --")
    for name in ["fixed@1", "fixed@3", "fixed@5", "fixed@10", "otsu", "gap(raw)", "adaptive-k", "taa-k"]:
        print("   " + fmt(name, summarize(cos_res, name)))

    # ---- dump JSON ----
    cos_robust = {}
    for name in ["fixed@1", "fixed@3", "fixed@5", "fixed@10"]:
        cos_robust[f"{name}"] = summarize(res, (name, P_last))
    for name in ADAPTIVE_METHODS:
        for P in POOLS:
            cos_robust[f"{name}@pool{P}"] = summarize(res, (name, P))
    out = {
        "cosine_pool_robustness": cos_robust,
        "matched_reranker": {name: summarize(rr_res, name) for name in COSINE_METHODS},
        "matched_cosine_top100": {name: summarize(cos_res, name) for name in COSINE_METHODS},
        "n_en_queries": len(rows),
        "n_matched": len(rr_qset),
    }
    outp = RUNS_DIR / "adaptive_k_bench.json"
    outp.write_text(json.dumps(out, indent=2))
    print(f"\n  wrote {outp}")


if __name__ == "__main__":
    main()
