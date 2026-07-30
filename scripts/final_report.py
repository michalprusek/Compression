"""Build runs/EXPERIMENT1_REPORT.md: arm/model comparison tables + Fisher significance + sensitivity analysis.

Run on kajman inside the bench venv:  python scripts/final_report.py
"""

import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from bench.paths import RUNS_DIR  # noqa: E402
from bench.schema import load_corpus, load_ocr_texts, load_qrels  # noqa: E402

KEY = ["ndcg@5", "ndcg@10", "recall@10", "recall@100", "mrr@10"]


def collect() -> pd.DataFrame:
    rows = []
    for f in sorted(RUNS_DIR.glob("*/results.json")):
        r = json.loads(f.read_text())
        meta = r["meta"]
        if meta.get("smoke"):
            continue
        # skip subset-restricted parser-comparison runs (finance_en only) — they belong in
        # EXTENSIONS.md, not the full-corpus core report
        if "_finen" in f.parent.name:
            continue
        o = r["metrics"]["overall"]
        rows.append(
            {
                "run": f.parent.name,
                "model": meta["model"],
                "dataset": meta["dataset"],
                "arm": meta["arm"] + ("+maxp" if meta.get("maxp") else ""),
                "scope": meta.get("scope", "pooled"),
                "macro": r["metrics"].get("official", {}).get("macro_ndcg@10"),
                "per_language": r["metrics"]["per_language"],
                **{m: o[m] for m in KEY},
                "n_queries": o["n_queries"],
            }
        )
    df = pd.DataFrame(rows).sort_values("run").drop_duplicates(
        subset=["model", "dataset", "arm", "scope"], keep="last"
    )
    return df


def load_run_dict(run_name: str) -> dict:
    df = pd.read_parquet(RUNS_DIR / run_name / "run.parquet")
    out: dict[str, dict[str, float]] = {}
    for row in df.itertuples(index=False):
        out.setdefault(row.query_uid, {})[row.doc_id] = float(row.score)
    return out


def significance_block(df: pd.DataFrame, dataset: str, scope: str, model: str) -> str:
    from ranx import Qrels, Run, compare

    sel = df[(df.dataset == dataset) & (df.scope == scope) & (df.model == model)]
    if len(sel) < 2:
        return ""
    runs, qrels_dict = [], {}
    for row in sel.itertuples(index=False):
        runs.append(Run(load_run_dict(row.run), name=row.arm))
        qrels_dict.update(json.loads((RUNS_DIR / row.run / "qrels.json").read_text()))
    rep = compare(Qrels(qrels_dict), runs, ["ndcg@10", "recall@10", "mrr@10"], stat_test="fisher", make_comparable=True)
    return f"\n#### {model} / {dataset} / scope={scope}\n```\n{rep}\n```\n"


def cross_model_block(df: pd.DataFrame, dataset: str, scope: str, arm: str) -> str:
    from ranx import Qrels, Run, compare

    sel = df[(df.dataset == dataset) & (df.scope == scope) & (df.arm == arm)]
    if len(sel) < 2:
        return ""
    runs, qrels_dict = [], {}
    for row in sel.itertuples(index=False):
        runs.append(Run(load_run_dict(row.run), name=row.model))
        qrels_dict.update(json.loads((RUNS_DIR / row.run / "qrels.json").read_text()))
    rep = compare(Qrels(qrels_dict), runs, ["ndcg@10", "recall@10", "mrr@10"], stat_test="fisher", make_comparable=True)
    return f"\n#### models on {dataset} / {arm} / scope={scope}\n```\n{rep}\n```\n"


def mineru_sensitivity(df: pd.DataFrame, dataset: str) -> str:
    """Metrics restricted to queries whose gold pages all have non-empty MinerU text
    (controls for MinerU's cross-page table merge leaving continuation pages empty)."""
    from ranx import Qrels, Run, evaluate

    mineru = load_ocr_texts(dataset, "mineru")
    corpus = load_corpus(dataset)
    nonempty = {d for d in corpus["doc_id"] if mineru.get(d, "").strip()}
    qrels = load_qrels(dataset)
    ok_uids = set(qrels.groupby("query_uid")["doc_id"].apply(lambda ds: all(d in nonempty for d in ds)).pipe(lambda s: s[s].index))
    sel = df[(df.dataset == dataset) & (df.scope == "pooled") & (df.model == "qwen3-vl-embedding-8b")]
    lines = [f"queries with all gold pages non-empty in mineru: {len(ok_uids)}"]
    for row in sel.itertuples(index=False):
        qd = {k: v for k, v in json.loads((RUNS_DIR / row.run / "qrels.json").read_text()).items() if k in ok_uids}
        rd = {k: v for k, v in load_run_dict(row.run).items() if k in qd}
        if not qd:
            continue
        # ranx returns a bare float for a single metric, a dict for several
        score = evaluate(Qrels(qd), Run(rd), ["ndcg@10", "recall@10"], make_comparable=True)
        lines.append(f"  {row.arm:>15}: ndcg@10 = {score['ndcg@10']:.4f}  recall@10 = {score['recall@10']:.4f}")
    return "\n".join(lines)


def main() -> None:
    df = collect()
    out = ["# Benchmark — Experiment 1 report", ""]

    for dataset in sorted(df.dataset.unique()):
        out.append(f"\n## {dataset}\n")
        for scope in ("pooled", "subset"):
            sub = df[(df.dataset == dataset) & (df.scope == scope)]
            if sub.empty:
                continue
            out.append(f"\n### scope={scope}\n")
            cols = ["model", "arm", "ndcg@10", "ndcg@5", "recall@10", "recall@100", "mrr@10", "macro", "n_queries"]
            out.append(sub[cols].sort_values(["model", "ndcg@10"], ascending=[True, False]).to_markdown(index=False))

    out.append("\n## Per-language (vidore_v3, best image vs best text arms, subset scope)\n")
    vid = df[(df.dataset == "vidore_v3") & (df.scope == "subset")]
    for row in vid.itertuples(index=False):
        langs = {
            lang: vals["ndcg@10"] for lang, vals in row.per_language.items() if vals
        }
        out.append(f"- **{row.model} / {row.arm}**: " + ", ".join(f"{k}={v}" for k, v in sorted(langs.items())))

    out.append("\n## Significance (paired Fisher randomization, ranx)\n")
    for dataset in sorted(df.dataset.unique()):
        for scope in ("pooled", "subset"):
            for model in sorted(df.model.unique()):
                out.append(significance_block(df, dataset, scope, model))
    out.append(cross_model_block(df, "vidore_v3", "subset", "image"))
    out.append(cross_model_block(df, "mmdocir", "pooled", "image"))

    out.append("\n## MinerU empty-page sensitivity\n")
    for dataset in sorted(df.dataset.unique()):
        out.append(f"### {dataset}\n```\n{mineru_sensitivity(df, dataset)}\n```")

    report = "\n".join(s for s in out if s is not None)
    (RUNS_DIR / "REPORT.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
