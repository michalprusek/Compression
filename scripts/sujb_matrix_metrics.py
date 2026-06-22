"""Retrieval metrics for the SÚJB bundle's *precomputed* similarity matrices.

This is the validation-gate reference: the bundle already ships Qwen3-VL-Embedding-8B
page scores (``similarity_matrix_vision.npz``), so we can read retrieval quality with
no GPU. It feeds the identical ``bench.eval.metrics.evaluate_all`` path the harness
uses, keyed by the prepared dataset's query_uid / doc_id scheme, so the numbers are
directly comparable to a fresh ``bench run --arm image`` on the rendered pages.

Usage (on kajman, repo root):
    .venv/bin/python scripts/sujb_matrix_metrics.py
"""

import json

import numpy as np
import pandas as pd

from bench.eval.metrics import evaluate_all
from bench.paths import dataset_dir
from bench.schema import load_qrels, load_queries, qrels_to_ranx_dict

DATASET = "sujb"
RELEASE = dataset_dir(DATASET) / "_release"


def matrix_run_dict(npz_name: str, queries: pd.DataFrame) -> dict[str, dict[str, float]]:
    z = np.load(RELEASE / npz_name, allow_pickle=True)
    sim = z["similarity"]
    row_of = {str(q): i for i, q in enumerate(z["query_ids"].tolist())}
    page_ids = [f"{DATASET}/{p}" for p in z["page_ids"].tolist()]
    run: dict[str, dict[str, float]] = {}
    for r in queries.itertuples(index=False):
        orig = r.query_id.split("/")[-1]  # "sujb/std_0016" -> "std_0016"
        i = row_of[orig]
        run[r.query_uid] = {pid: float(s) for pid, s in zip(page_ids, sim[i])}
    return run


def _fmt(label: str, m: dict) -> None:
    o = m["overall"]
    print(f"\n## {label}")
    print(f"  overall (n={o['n_queries']}): "
          f"nDCG@10={o['ndcg@10']}  recall@10(Hit@10)={o['recall@10']}  "
          f"recall@5(Hit@5)={o['recall@5']}  MRR@10={o['mrr@10']}  recall@1={o['recall@1']}")
    for lang, v in m["per_language"].items():
        if v:
            print(f"  {lang:18s} (n={v['n_queries']}): nDCG@10={v['ndcg@10']}  "
                  f"recall@10={v['recall@10']}  MRR@10={v['mrr@10']}")


def main() -> None:
    queries = load_queries(DATASET)
    qrels = qrels_to_ranx_dict(load_qrels(DATASET))
    out = {}
    for label, npz in [("vision (Qwen3-VL image, both sides — PRODUCTION)", "similarity_matrix_vision.npz"),
                       ("text (Qwen3-Embedding-8B query x Qwen3-VL page)", "similarity_matrix_text.npz")]:
        m = evaluate_all(queries, qrels, matrix_run_dict(npz, queries))
        _fmt(label, m)
        out[npz] = m
    (dataset_dir(DATASET) / "_release" / "matrix_metrics.json").write_text(json.dumps(out, indent=2))
    print("\nsaved -> data/datasets/sujb/_release/matrix_metrics.json")


if __name__ == "__main__":
    main()
