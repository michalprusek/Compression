"""ranx-based metrics with per-subset and per-language breakdowns."""

import pandas as pd
from ranx import Qrels, Run, evaluate

METRICS = ["ndcg@5", "ndcg@10", "recall@1", "recall@5", "recall@10", "recall@100", "mrr@10", "map@100"]


def _slice_eval(qrels_dict: dict, run_dict: dict, query_uids: list[str]) -> dict | None:
    q = {k: v for k, v in qrels_dict.items() if k in query_uids}
    r = {k: v for k, v in run_dict.items() if k in q}
    if not q or not r:
        return None
    from bench.eval.ties import deterministic_run
    scores = evaluate(Qrels(q), Run(deterministic_run(r)), METRICS, make_comparable=True)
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
    results["official"] = official_macro(queries, qrels_dict, run_dict)
    return results


def official_macro(
    queries: pd.DataFrame, qrels_dict: dict[str, dict[str, int]], run_dict: dict[str, dict[str, float]]
) -> dict:
    """ViDoRe/MTEB aggregation: per-subset score = mean over query languages,
    benchmark score = macro-mean over subsets (matches published leaderboard numbers)."""
    per_subset: dict[str, float] = {}
    for subset, group in queries.groupby("subset"):
        lang_scores = []
        for _, lang_group in group.groupby("language"):
            r = _slice_eval(qrels_dict, run_dict, lang_group["query_uid"].tolist())
            if r:
                lang_scores.append(r["ndcg@10"])
        if lang_scores:
            per_subset[str(subset)] = round(sum(lang_scores) / len(lang_scores), 4)
    macro = round(sum(per_subset.values()) / len(per_subset), 4) if per_subset else None
    return {"per_subset_ndcg@10": per_subset, "macro_ndcg@10": macro}
