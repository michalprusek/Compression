#!/usr/bin/env python
"""Latency-budgeted reranking: under a hard cap on reranker depth d (because each
(query,page) pair costs ~357ms image / ~252ms text), what quality do we get?

The reranker can only REORDER the cosine top-d, so cosine recall@d is the hard ceiling.
Simulates depth d by taking the cosine top-d docs, using their real reranker scores
(valid for d<=20, the reranked block), re-sorting, then final cutoff (keep-all-d / Otsu).

Compares image vs text reranker at matched depth, on the 200 matched EN queries.
"""

import json

import numpy as np
import pandas as pd

from bench.paths import RUNS_DIR
from bench.schema import load_qrels, load_queries, qrels_to_ranx_dict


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

COSINE = "20260616-143915_qwen3-vl-embedding-8b_vidore_v3_image_subset_top1k"
RR = {
    "image": "20260616-142251_rerank_qwen3-vl-reranker-8b_vidore_v3_see-image_d20",
    "text": "20260616-141555_rerank_qwen3-vl-reranker-8b_vidore_v3_see-text-provided_d20",
}
# Measured, not assumed: meta.rerank_ms_per_pair of the two reranker runs named in RR, whose
# results.json are shipped as runs/r1_latency/rerank_timing_<run>.json (200 English queries,
# depth 20, one L40S: 1,426.5 s for the image arm = 7,132.5 ms per query = 356.62 ms per pair).
MS_PER_PAIR = {"image": 356.62, "text": 252.42}
DEPTHS = [5, 8, 10, 15, 20]
DATASET = "vidore_v3"


def ndcg_recall_prec(docs, k, rel):
    sel = docs[:k]
    gains = np.array([rel.get(d, 0) for d in sel], float)
    n_rel = sum(1 for v in rel.values() if v > 0)
    hit = int((gains > 0).sum())
    recall = hit / n_rel if n_rel else 0.0
    prec = hit / k if k else 0.0
    # Discount must be as long as the candidate list, not as long as k: a reranked list shorter
    # than k (the tail of a pool, or an aggressive adaptive cutoff) otherwise raises a broadcast
    # error rather than scoring. Verified against ranx on graded and binary fixtures; with this
    # length fix the two agree exactly, so this script's nDCG is the project's nDCG.
    disc = 1.0 / np.log2(np.arange(2, len(sel) + 2))
    dcg = float((gains * disc).sum())
    ideal = np.sort(np.fromiter((v for v in rel.values()), float))[::-1][:k]
    idcg = float((ideal / np.log2(np.arange(2, len(ideal) + 2))).sum()) if len(ideal) else 0.0
    return recall, prec, (dcg / idcg if idcg > 0 else 0.0)


def main():
    qrels = qrels_to_ranx_dict(load_qrels(DATASET))
    en = set(load_queries(DATASET, ["english"])["query_uid"])

    cos = pd.read_parquet(RUNS_DIR / COSINE / "run.parquet")
    cos = cos[cos["query_uid"].isin(en)]
    cos_order = {q: g.sort_values("rank")["doc_id"].tolist() for q, g in cos.groupby("query_uid", sort=False)}

    rr_score = {}
    rr_q = {}
    for name, run in RR.items():
        df = pd.read_parquet(RUNS_DIR / run / "run.parquet")
        df = df[df["query_uid"].isin(en)]
        rr_q[name] = set(df["query_uid"].unique())
        sc = {}
        for q, g in df.groupby("query_uid", sort=False):
            sc[q] = dict(zip(g["doc_id"], g["score"]))
        rr_score[name] = sc

    matched = rr_q["image"] & rr_q["text"] & set(cos_order)
    print(f"matched queries = {len(matched)}\n")

    print(f"{'depth':>5} {'latency_s(img/txt)':>20} {'cos-recall@d':>13}  "
          f"{'mode':>5}  {'rerank fixed@d nDCG/rec':>26}  {'rerank+Otsu  k / rec / prec / nDCG':>34}")
    out = {}
    for d in DEPTHS:
        lat_img = MS_PER_PAIR["image"] * d / 1000
        lat_txt = MS_PER_PAIR["text"] * d / 1000
        # cosine ceiling recall@d
        ceil = []
        for q in matched:
            docs = cos_order[q][:d]
            r, _, _ = ndcg_recall_prec(docs, d, qrels.get(q, {}))
            ceil.append(r)
        ceil = float(np.mean(ceil))
        line_head = f"{d:>5} {lat_img:>8.2f}/{lat_txt:<10.2f} {ceil:>13.3f}"
        for name in ("text", "image"):
            sc = rr_score[name]
            fx_r, fx_n, ot_k, ot_r, ot_p, ot_n = [], [], [], [], [], []
            for q in matched:
                rel = qrels.get(q, {})
                cand = cos_order[q][:d]
                # re-sort the cosine top-d by reranker score (real for d<=20)
                ranked = sorted(cand, key=lambda x: sc[q].get(x, -1e9), reverse=True)
                r, p, n = ndcg_recall_prec(ranked, d, rel)
                fx_r.append(r); fx_n.append(n)
                scores = np.array([sc[q].get(x, -1e9) for x in ranked], float)
                k = k_otsu(scores)
                r2, p2, n2 = ndcg_recall_prec(ranked, k, rel)
                ot_k.append(k); ot_r.append(r2); ot_p.append(p2); ot_n.append(n2)
            tag = name[:3]
            print(f"{line_head if name=='text' else ' '*len(line_head.rstrip()):>{len(line_head)}}  "
                  f"{tag:>5}  fixed@{d}: nDCG={np.mean(fx_n):.3f} rec={np.mean(fx_r):.3f}   "
                  f"Otsu: k={np.mean(ot_k):4.2f} rec={np.mean(ot_r):.3f} prec={np.mean(ot_p):.3f} nDCG={np.mean(ot_n):.3f}")
            out[f"d{d}_{name}"] = dict(
                latency_s=round(lat_txt if name == "text" else lat_img, 2),
                cos_recall_ceiling=round(ceil, 3),
                fixed_ndcg=round(float(np.mean(fx_n)), 3), fixed_recall=round(float(np.mean(fx_r)), 3),
                otsu_k=round(float(np.mean(ot_k)), 2), otsu_recall=round(float(np.mean(ot_r)), 3),
                otsu_prec=round(float(np.mean(ot_p)), 3), otsu_ndcg=round(float(np.mean(ot_n)), 3))
        print()
    (RUNS_DIR / "rerank_budget.json").write_text(json.dumps(out, indent=2))
    print(f"wrote {RUNS_DIR/'rerank_budget.json'}")


if __name__ == "__main__":
    main()
