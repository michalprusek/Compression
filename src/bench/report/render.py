"""Aggregate runs/*/results.json into comparison tables (+ paired significance tests)."""

import json
from pathlib import Path

import pandas as pd

from bench.paths import RUNS_DIR

KEY_METRICS = ["ndcg@10", "ndcg@5", "recall@10", "mrr@10"]


def collect_results(runs_dir: Path = RUNS_DIR) -> pd.DataFrame:
    rows = []
    for f in sorted(runs_dir.glob("*/results.json")):
        r = json.loads(f.read_text())
        meta, overall = r["meta"], r["metrics"]["overall"]
        rows.append(
            {
                "run": f.parent.name,
                "model": meta["model"],
                "dataset": meta["dataset"],
                "arm": meta["arm"],
                "languages": ",".join(meta["languages"]) if meta.get("languages") else "all",
                "n_queries": overall["n_queries"],
                **{m: overall[m] for m in KEY_METRICS},
            }
        )
    return pd.DataFrame(rows)


def comparison_table(df: pd.DataFrame, metric: str = "ndcg@10") -> pd.DataFrame:
    """datasets x arms pivot for one metric (latest run wins on duplicates)."""
    df = df.sort_values("run").drop_duplicates(subset=["model", "dataset", "arm"], keep="last")
    return df.pivot_table(index=["dataset", "model"], columns="arm", values=metric)


def per_language_table(run_name: str, metric: str = "ndcg@10") -> pd.DataFrame:
    r = json.loads((RUNS_DIR / run_name / "results.json").read_text())
    rows = [
        {"language": lang, metric: vals[metric], "n_queries": vals["n_queries"]}
        for lang, vals in r["metrics"]["per_language"].items()
        if vals
    ]
    return pd.DataFrame(rows).sort_values(metric, ascending=False)


def significance(run_names: list[str], names: list[str] | None = None) -> str:
    """Paired Fisher randomization test across N runs on the same query set."""
    from ranx import Qrels, Run, compare

    runs = []
    qrels_dict: dict = {}
    for i, name in enumerate(run_names):
        d = RUNS_DIR / name
        df = pd.read_parquet(d / "run.parquet")
        run_dict: dict[str, dict[str, float]] = {}
        for row in df.itertuples(index=False):
            run_dict.setdefault(row.query_uid, {})[row.doc_id] = float(row.score)
        r = Run(run_dict, name=(names[i] if names else name))
        runs.append(r)
        qrels_dict.update(json.loads((d / "qrels.json").read_text()))
    report = compare(Qrels(qrels_dict), runs, KEY_METRICS, stat_test="fisher", make_comparable=True)
    return str(report)
