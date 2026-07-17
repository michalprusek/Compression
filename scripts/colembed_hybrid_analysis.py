#!/usr/bin/env python
"""Final pipeline comparison on the same 200 EN queries, under the <4s budget.

Pipelines:
  bi-enc alone            Qwen3-VL-Embedding image (single vector)            ~0.01s
  ColEmbed alone          Nemotron ColEmbed v2 multi-vector MaxSim            ~0.68s   [CC-BY-NC]
  bi-enc -> rerank dD     Qwen cosine topD reordered by Qwen3-VL-Reranker     ~0.01+0.252D s
  ColEmbed -> rerank dD   ColEmbed topD reordered by Qwen3-VL-Reranker        ~0.68+0.252D s  (hybrid)

Latency note: ColEmbed (0.68s) + rerank leaves ~3.3s -> depth ~13 within 4s.
"""

import numpy as np
import pandas as pd

from bench.paths import RUNS_DIR
from bench.schema import load_qrels, load_queries, qrels_to_ranx_dict

QWEN = "20260616-143915_qwen3-vl-embedding-8b_vidore_v3_image_subset_top1k"
COLEMBED = "20260612-015629_nemotron-colembed-v2-8b_vidore_v3_image_subset"
QWEN_RR = "20260616-141555_rerank_qwen3-vl-reranker-8b_vidore_v3_see-text-provided_d20"
COL_RR = "20260617-083508_rerank_qwen3-vl-reranker-8b_vidore_v3_see-text-provided_d20"
DATASET = "vidore_v3"


def metrics_at_k(docs, k, rel):
    sel = docs[:k]
    gains = np.array([rel.get(d, 0) for d in sel], float)
    n_rel = sum(1 for v in rel.values() if v > 0)
    hit = int((gains > 0).sum())
    recall = hit / n_rel if n_rel else 0.0
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float((gains * disc).sum())
    ideal = np.sort(np.fromiter((v for v in rel.values()), float))[::-1][:k]
    idcg = float((ideal / np.log2(np.arange(2, len(ideal) + 2))).sum()) if len(ideal) else 0.0
    return (dcg / idcg if idcg > 0 else 0.0), recall


def order(run, qset):
    df = pd.read_parquet(RUNS_DIR / run / "run.parquet")
    df = df[df["query_uid"].isin(qset)]
    return {q: g.sort_values("rank")["doc_id"].tolist() for q, g in df.groupby("query_uid", sort=False)}


def scores(run, qset):
    df = pd.read_parquet(RUNS_DIR / run / "run.parquet")
    df = df[df["query_uid"].isin(qset)]
    return {q: dict(zip(g["doc_id"], g["score"])) for q, g in df.groupby("query_uid", sort=False)}


def report(name, orders, qset, qrels, lat):
    out = []
    for k in (5, 10):
        nd, rc = zip(*[metrics_at_k(orders[q], k, qrels.get(q, {})) for q in qset])
        out.append((k, np.mean(nd), np.mean(rc)))
    s = "   ".join(f"nDCG@{k}={n:.3f} R@{k}={r:.3f}" for k, n, r in out)
    print(f"  {name:<28} {s}   [{lat}]")


def main():
    qrels = qrels_to_ranx_dict(load_qrels(DATASET))
    en = set(load_queries(DATASET, ["english"])["query_uid"])
    qw = order(QWEN, en)
    col = order(COLEMBED, en)
    qw_rr = scores(QWEN_RR, en)
    col_rr = scores(COL_RR, en)
    matched = sorted(set(qw) & set(col) & set(qw_rr) & set(col_rr))
    print(f"matched EN queries = {len(matched)}\n")

    def rr(order_map, score_map, depth):
        return {q: sorted(order_map[q][:depth], key=lambda d: score_map[q].get(d, -1e9), reverse=True)
                for q in matched}

    print("=== single stage ===")
    report("bi-enc (Qwen img)", qw, matched, qrels, "~0.01s  Apache")
    report("ColEmbed v2 (maxsim)", col, matched, qrels, "~0.68s  CC-BY-NC")
    print("\n=== bi-enc -> Qwen3-VL-Reranker (text) ===")
    for d in (10, 14):
        report(f"bi-enc -> rerank d{d}", rr(qw, qw_rr, d), matched, qrels, f"~{0.01+0.252*d:.1f}s  Apache")
    print("\n=== ColEmbed -> Qwen3-VL-Reranker (text) [HYBRID] ===")
    for d in (10, 13, 14, 20):
        fits = "FITS<4s" if 0.68 + 0.252 * d <= 4.0 else "OVER 4s"
        report(f"ColEmbed -> rerank d{d}", rr(col, col_rr, d), matched, qrels, f"~{0.68+0.252*d:.1f}s {fits}")


if __name__ == "__main__":
    main()
