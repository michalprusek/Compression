"""BM25 sparse retrieval over a text arm (bm25s) + RRF fusion with a dense run.

BM25 is lexical: cross-lingual query->document matching (e.g. German query over English
pages) is expected to collapse — the per-language breakdown is part of the result.
"""

import logging

import numpy as np
import pandas as pd

from bench import paths
from bench.schema import load_corpus, load_ocr_texts, load_qrels, load_queries

log = logging.getLogger(__name__)


def _payloads(dataset: str, arm: str, corpus: pd.DataFrame) -> list[str]:
    if arm == "text-provided":
        return corpus["text_provided"].fillna("").tolist()
    ocr = load_ocr_texts(dataset, arm.removeprefix("text-"))
    return [ocr.get(d, "") for d in corpus["doc_id"]]


def bm25_run(
    dataset: str, arm: str, scope: str = "subset", languages: list[str] | None = None, top_k: int = 100
) -> tuple[str, dict]:
    import bm25s

    from bench.runio import save_run

    corpus = load_corpus(dataset)
    queries = load_queries(dataset, languages)
    qrels_df = load_qrels(dataset)
    texts = _payloads(dataset, arm, corpus)
    doc_ids = corpus["doc_id"].tolist()
    doc_subsets = corpus["subset"].to_numpy()

    groups = (
        [(s, queries[queries["subset"] == s]) for s in queries["subset"].unique()]
        if scope == "subset"
        else [(None, queries)]
    )
    run_dict: dict[str, dict[str, float]] = {}
    for subset_name, qgroup in groups:
        mask = doc_subsets == subset_name if subset_name is not None else np.ones(len(doc_ids), dtype=bool)
        sub_ids = [d for d, m in zip(doc_ids, mask) if m]
        sub_texts = [t for t, m in zip(texts, mask) if m]
        retriever = bm25s.BM25()
        retriever.index(bm25s.tokenize(sub_texts, stopwords="en", show_progress=False))
        q_tokens = bm25s.tokenize(qgroup["text"].tolist(), stopwords="en", show_progress=False)
        k = min(top_k, len(sub_ids))
        idx, scores = retriever.retrieve(q_tokens, k=k, show_progress=False)
        for qi, quid in enumerate(qgroup["query_uid"]):
            run_dict[quid] = {sub_ids[int(idx[qi, r])]: float(scores[qi, r]) for r in range(k)}
        log.info("bm25 %s: %d queries over %d docs", subset_name or "pooled", len(qgroup), len(sub_ids))

    return save_run(
        ["bm25", dataset, arm, scope],
        queries,
        qrels_df,
        run_dict,
        {"model": "bm25", "dataset": dataset, "arm": f"bm25-{arm}", "scope": scope,
         "languages": languages, "top_k": top_k, "smoke": False, "scoring": "bm25"},
    )


def rrf_fuse(
    run_a: str, run_b: str, k_rrf: int = 60, top_k: int = 100, weight_b: float = 0.5
) -> tuple[str, dict]:
    """Reciprocal rank fusion of two run dirs (must share dataset/queries).
    weight_b: weight of run_b's contribution (run_a gets 1-weight_b)."""
    import json

    from bench.runio import save_run

    metas, ranks = [], []
    for name in (run_a, run_b):
        d = paths.RUNS_DIR / name
        metas.append(json.loads((d / "results.json").read_text())["meta"])
        df = pd.read_parquet(d / "run.parquet")
        ranks.append({q: dict(zip(g["doc_id"], g["rank"])) for q, g in df.groupby("query_uid")})

    dataset = metas[0]["dataset"]
    queries = load_queries(dataset, metas[0].get("languages"))
    common = set(ranks[0]) & set(ranks[1])
    queries = queries[queries["query_uid"].isin(common)].reset_index(drop=True)
    qrels_df = load_qrels(dataset)

    weights = (1.0 - weight_b, weight_b)
    run_dict: dict[str, dict[str, float]] = {}
    for quid in common:
        scores: dict[str, float] = {}
        for w, r in zip(weights, ranks):
            for did, rank in r[quid].items():
                scores[did] = scores.get(did, 0.0) + w / (k_rrf + rank)
        top = sorted(scores.items(), key=lambda x: -x[1])[:top_k]
        run_dict[quid] = dict(top)

    arm = f"rrf({metas[0]['arm']}+{metas[1]['arm']})"
    return save_run(
        ["fuse", dataset, metas[0]["arm"], metas[1]["arm"], metas[0].get("scope", "pooled")],
        queries,
        qrels_df,
        run_dict,
        {"model": "rrf-fusion", "dataset": dataset, "arm": arm, "scope": metas[0].get("scope"),
         "languages": metas[0].get("languages"), "top_k": top_k, "smoke": False,
         "scoring": "rrf", "fused_runs": [run_a, run_b]},
    )
