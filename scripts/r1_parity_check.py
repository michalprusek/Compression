"""Parity gate: the offline rescoring engine must reproduce the published SÚJB numbers
(full 0.849, PCA-256->PQ-64 0.840 nDCG@10) from cached embeddings before any R1 grid run.

Consumes the SÚJB full-precision multi-vector cache, the Task-7 query dump
(scripts/r1_dump_queries.py), and the PCA/PQ fits already staged on kajman
(data/index/vidore_v3/_pca/pca_nocenter.npz, pqpca256_m64.npz). If `full` mismatches, retry
with --no-pad-floor; if `pcapq256m64` mismatches, check pipeline order (PCA must run
before PQ) and that the PQ codebook is the PQ-on-PCA one, not the raw-space one.

    PYTHONPATH=src:scripts .venv/bin/python scripts/r1_parity_check.py
"""

import argparse
from pathlib import Path

from bench import paths
from bench.config import load_model_config
from bench.eval.metrics import evaluate_all
from bench.mvcomp.cache_index import CorpusCache
from bench.mvcomp.offline import MethodSpec, offline_search
from bench.schema import load_corpus, load_qrels, load_queries, qrels_to_ranx_dict

from r1_dump_queries import load_query_npz

SPECS = [
    MethodSpec(name="full"),
    MethodSpec(
        name="pcapq256m64",
        pca_path="data/index/vidore_v3/_pca/pca_nocenter.npz",
        pca_dim=256,
        pq_path="data/index/vidore_v3/_pca/pqpca256_m64.npz",
    ),
]
EXPECTED = {"full": (0.849, 0.002), "pcapq256m64": (0.840, 0.003)}


def parity(
    spec: MethodSpec,
    expected: float,
    tol: float,
    *,
    cache: CorpusCache,
    doc_ids: list[str],
    queries,
    qrels_dict: dict,
    uids: list[str],
    q_embs: list,
    top_k: int = 100,
    pad_floor: bool = True,
    device: str = "cpu",
) -> tuple[float, bool]:
    """Score one MethodSpec through the offline engine, evaluate nDCG@10 the same way
    ``bench run`` does (bench.eval.metrics.evaluate_all), and compare to the published
    number. Returns (got, ok)."""
    scores, idx = offline_search(
        cache, list(range(len(doc_ids))), q_embs, spec,
        top_k=top_k, pad_floor=pad_floor, device=device,
    )
    run = {
        u: {doc_ids[int(idx[qi, r])]: float(scores[qi, r]) for r in range(idx.shape[1])}
        for qi, u in enumerate(uids)
    }
    metrics = evaluate_all(queries, qrels_dict, run)
    got = metrics["overall"]["ndcg@10"]
    return got, abs(got - expected) <= tol


def _resolve_queries_npz(explicit: str | None, dataset: str, model_name: str) -> Path:
    """Explicit path if given, else the sole ``_queries_*.npz`` under the model's index
    dir. Globbing (rather than reconstructing the language-joined filename) avoids
    drift if the dataset's language list ever changes -- same pattern as r1_grid's
    ``_resolve_queries_npz``."""
    if explicit:
        return Path(explicit)
    d = paths.INDEX_DIR / dataset / model_name
    hits = sorted(d.glob("_queries_*.npz"))
    if len(hits) != 1:
        raise SystemExit(
            f"expected exactly one _queries_*.npz under {d}, found {len(hits)}: "
            f"{[p.name for p in hits]} -- run scripts/r1_dump_queries.py first"
        )
    return hits[0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="vidore_v3")
    ap.add_argument("--model", default="nemotron-colembed-v2-8b")
    ap.add_argument("--top-k", type=int, default=100)
    ap.add_argument("--device", default="cpu")
    ap.add_argument(
        "--pad-floor", action=argparse.BooleanOptionalAction, default=True,
        help="clamp per-token max-sim at 0 before summing over query tokens (documented "
             "remedy for a 'full' parity miss: rerun with --no-pad-floor)",
    )
    ap.add_argument(
        "--tolerance", type=float, default=None,
        help="override both specs' tolerance (default: 0.002 for full, 0.003 for pcapq256m64)",
    )
    ap.add_argument("--queries-npz", default=None, help="explicit query dump; else auto-derived via glob")
    ap.add_argument(
        "--cache-dir", action="append", default=None,
        help="mv cache dir (repeatable); default <index>/<dataset>/<model>/image/mv_pooled_all",
    )
    a = ap.parse_args()

    model_name = load_model_config(a.model).name

    corpus = load_corpus(a.dataset)
    doc_ids = corpus["doc_id"].astype(str).tolist()
    queries = load_queries(a.dataset, None)
    qrels_dict = qrels_to_ranx_dict(load_qrels(a.dataset))

    qpath = _resolve_queries_npz(a.queries_npz, a.dataset, model_name)
    uids, q_embs = load_query_npz(qpath)
    uids = [str(u) for u in uids]

    sources = (
        [Path(c) for c in a.cache_dir] if a.cache_dir
        else [paths.INDEX_DIR / a.dataset / model_name / "image" / "mv_pooled_all"]
    )
    cache = CorpusCache(sources)
    assert cache.n_pages == len(doc_ids), (
        f"cache has {cache.n_pages} pages but corpus {a.dataset} has {len(doc_ids)} docs"
    )

    print(
        f"dataset={a.dataset} model={model_name} queries={qpath.name} pad_floor={a.pad_floor} "
        f"n_pages={cache.n_pages} n_queries={len(uids)}"
    )

    all_ok = True
    for spec in SPECS:
        exp, default_tol = EXPECTED[spec.name]
        tol = a.tolerance if a.tolerance is not None else default_tol
        got, ok = parity(
            spec, exp, tol,
            cache=cache, doc_ids=doc_ids, queries=queries, qrels_dict=qrels_dict,
            uids=uids, q_embs=q_embs, top_k=a.top_k, pad_floor=a.pad_floor, device=a.device,
        )
        diff = abs(got - exp)
        status = "OK" if ok else "FAIL"
        print(f"{spec.name}: nDCG@10={got:.4f} expected={exp}±{tol} diff={diff:.4f} -> {status}")
        all_ok = all_ok and ok

    if not all_ok:
        raise SystemExit(
            "parity gate FAILED -- fix pad_floor/pipeline order before any R1 grid run "
            "(see FAIL line(s) above)"
        )
    print("parity gate: OK")


if __name__ == "__main__":
    main()
