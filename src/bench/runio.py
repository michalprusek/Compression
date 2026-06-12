"""Shared helper: persist a retrieval run dir (run.parquet + qrels.json + results.json)
in the exact format `bench run` produces, so report/compare work uniformly."""

import json
from datetime import datetime, timezone

import pandas as pd

from bench import paths
from bench.eval.metrics import evaluate_all
from bench.schema import qrels_to_ranx_dict


def save_run(
    name_parts: list[str],
    queries: pd.DataFrame,
    qrels_df: pd.DataFrame,
    run_dict: dict[str, dict[str, float]],
    meta_extra: dict,
) -> tuple[str, dict]:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_name = "_".join([ts, *name_parts])
    out = paths.RUNS_DIR / run_name
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for quid, docs in run_dict.items():
        for rank, (did, score) in enumerate(sorted(docs.items(), key=lambda x: -x[1]), start=1):
            rows.append((quid, did, rank, score))
    pd.DataFrame(rows, columns=["query_uid", "doc_id", "rank", "score"]).to_parquet(
        out / "run.parquet", index=False
    )
    qrels_dict = qrels_to_ranx_dict(qrels_df[qrels_df["query_uid"].isin(set(queries["query_uid"]))])
    (out / "qrels.json").write_text(json.dumps(qrels_dict))
    metrics = evaluate_all(queries, qrels_dict, run_dict)
    meta = {"n_query_rows": len(queries), "timestamp": ts, **meta_extra}
    (out / "results.json").write_text(json.dumps({"meta": meta, "metrics": metrics}, indent=2))
    return run_name, metrics
