#!/usr/bin/env python
"""ColEmbed v2 (late-interaction, single stage) vs bi-encoder+reranker, under the <4s budget.

Head-to-head on the SAME 200 queries the reranker run covers (so the latency-constrained
reranker is comparable), plus the full-EN headline for ColEmbed vs the bi-encoder.

Latency (measured): bi-enc cosine ~11 ms/q; reranker 252 ms/pair (text) -> depth 14 ~3.5s;
ColEmbed MaxSim ~0.67 s/q (brute force, subset corpus; PLAID would be faster).
"""

import json

import numpy as np
import pandas as pd

from bench.paths import RUNS_DIR
from bench.schema import load_qrels, load_queries, qrels_to_ranx_dict

COLEMBED = "20260612-015629_nemotron-colembed-v2-8b_vidore_v3_image_subset"
QWEN = "20260616-143915_qwen3-vl-embedding-8b_vidore_v3_image_subset_top1k"
RERANK = "20260616-141555_rerank_qwen3-vl-reranker-8b_vidore_v3_see-text-provided_d20"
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


def load_order(run, qset):
    df = pd.read_parquet(RUNS_DIR / run / "run.parquet")
    df = df[df["query_uid"].isin(qset)]
    return {q: g.sort_values("rank")["doc_id"].tolist() for q, g in df.groupby("query_uid", sort=False)}


def load_scores(run, qset):
    df = pd.read_parquet(RUNS_DIR / run / "run.parquet")
    df = df[df["query_uid"].isin(qset)]
    return {q: dict(zip(g["doc_id"], g["score"])) for q, g in df.groupby("query_uid", sort=False)}


def report(name, orders, qset, qrels, ks=(5, 10), lat=""):
    rows = []
    for k in ks:
        nd, rc = [], []
        for q in qset:
            n, r = metrics_at_k(orders[q], k, qrels.get(q, {}))
            nd.append(n); rc.append(r)
        rows.append((k, np.mean(nd), np.mean(rc)))
    s = "  ".join(f"@{k}: nDCG={n:.3f} recall={r:.3f}" for k, n, r in rows)
    print(f"  {name:<34} {s}   {lat}")


def main():
    qrels = qrels_to_ranx_dict(load_qrels(DATASET))
    en = set(load_queries(DATASET, ["english"])["query_uid"])

    col = load_order(COLEMBED, en)
    qw = load_order(QWEN, en)
    rr_sc = load_scores(RERANK, en)
    matched = sorted(set(rr_sc) & set(col) & set(qw))
    print(f"matched (reranker) EN queries = {len(matched)}\n")

    # build qwen+rerank(text) depth-14 order on matched
    def rerank_order(q, depth):
        cand = qw[q][:depth]
        return sorted(cand, key=lambda d: rr_sc[q].get(d, -1e9), reverse=True)

    print("=== HEAD-TO-HEAD on 200 matched EN queries (constrained: reranker depth<=14) ===")
    report("qwen bi-enc (image), no rerank", qw, matched, qrels, lat="~0.01s/q")
    report("ColEmbed v2 (maxsim), single stage", col, matched, qrels, lat="~0.68s/q")
    rr10 = {q: rerank_order(q, 10) for q in matched}
    rr14 = {q: rerank_order(q, 14) for q in matched}
    report("qwen + text-rerank depth-10", rr10, matched, qrels, lat="~2.5s/q")
    report("qwen + text-rerank depth-14", rr14, matched, qrels, lat="~3.5s/q")

    print("\n=== FULL EN headline (ColEmbed vs bi-enc), 2419 queries ===")
    full = sorted(set(col) & set(qw) & set(qrels))
    report("qwen bi-enc (image)", qw, full, qrels, ks=(5, 10), lat="~0.01s/q")
    report("ColEmbed v2 (maxsim)", col, full, qrels, ks=(5, 10), lat="~0.68s/q")


if __name__ == "__main__":
    main()
