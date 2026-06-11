"""ranx-based metrics with per-subset and per-language breakdowns."""

import pandas as pd
from ranx import Qrels, Run, evaluate

METRICS = ["ndcg@5", "ndcg@10", "recall@1", "recall@5", "recall@10", "recall@100", "mrr@10", "map@100"]


def _slice_eval(qrels_dict: dict, run_dict: dict, query_uids: list[str]) -> dict | None:
    q = {k: v for k, v in qrels_dict.items() if k in query_uids}
    r = {k: v for k, v in run_dict.items() if k in q}
    if not q or not r:
        return None
    scores = evaluate(Qrels(q), Run(r), METRICS, make_comparable=True)
    return {m: round(float(s), 4) for m, s in scores.items()} | {"n_queries": len(q)}


def evaluate_all(
    queries: pd.DataFrame, qrels_dict: dict[str, dict[str, int]], run_dict: dict[str, dict[str, float]]
) -> dict:
    """Overall + per-language + per-subset metric tables for one run."""
    uids = queries["query_uid"].tolist()
    results: dict = {"overall": _slice_eval(qrels_dict, run_dict, uids)}
    for col in ("language", "subset"):
        results[f"per_{col}"] = {
            value: _slice_eval(qrels_dict, run_dict, group["query_uid"].tolist())
            for value, group in queries.groupby(col)
        }
    return results
