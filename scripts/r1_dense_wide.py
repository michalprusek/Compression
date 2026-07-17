"""R1 dense single-vector baseline on the WIDE tier (RQ5 at 2,419-query power).

Same mechanics as scripts/r1_dense_ladder.py, but over the FULL vidore_v3 corpus
(19,252 pages -- the page set of the wide19k late-interaction runs) and the FULL
query pool (every query with >=1 gold in the corpus; 2,419), not the 92-query
ladder manifest. Writes a run dir tagged ``r1_wide19k_s0_dense`` so
scripts/r1_rerank_ladder.py --points wide19k picks it up as its dense input and
scripts/r1_frontier.py collects both as baseline reference lines.

    # once, on kajman (GPU): embed ALL queries -> single-vector npz
    PYTHONPATH=src:scripts .venv/bin/python scripts/r1_dense_wide.py --dump-queries
    # then (CPU is fine): score the full corpus -> runs/*_r1_wide19k_s0_dense
    PYTHONPATH=src:scripts .venv/bin/python scripts/r1_dense_wide.py
"""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def dump_queries_all(model: str, dataset: str, languages: str, out_path: Path) -> None:
    """Embed the dataset's wide-tier query pool (explicit language list, e.g.
    ``english`` -> the 2,419 English ViDoRe queries, matching the LI wide runs;
    no ladder-manifest filter) and save a {uids, mat[nq, D]} npz. GPU step."""
    from bench.adapters import build_adapter
    from bench.config import load_dataset_config, load_model_config
    from bench.schema import load_queries

    cfg = load_model_config(model)
    langs = languages.split(",") if languages else load_dataset_config(dataset).languages
    queries = load_queries(dataset, langs).reset_index(drop=True)
    if queries.empty:
        raise SystemExit(f"no queries in {dataset} queries.parquet for languages {langs}")

    adapter = build_adapter(cfg)
    mat = np.asarray(adapter.embed_texts(queries["text"].tolist(), is_query=True), dtype=np.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        uids=np.array(queries["query_uid"].astype(str).tolist()),
        mat=mat.astype(np.float16),
    )
    print(f"wrote {out_path} ({len(queries)} queries, dim {mat.shape[1]})")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", default="qwen3-vl-embedding-8b")
    ap.add_argument("--dataset", default="vidore_v3")
    ap.add_argument("--arm", default="image", help="index arm subdir (matches the grid run-dir arm)")
    ap.add_argument("--point-label", default="wide19k",
                    help="run-dir point label (the wide-tier facet the run lands in)")
    ap.add_argument("--seed", default="s0")
    ap.add_argument("--dump-queries", action="store_true",
                    help="embed the wide query pool -> single-vector npz (GPU), then exit")
    ap.add_argument("--languages", default="english",
                    help="comma-separated language filter for the query pool (matches the "
                         "LI wide runs' _queries_english.npz); empty = dataset-config languages")
    ap.add_argument("--queries-npz", default=None,
                    help="single-vector query dump; default <index>/<dataset>/<model>/_dense_queries_wide.npz")
    ap.add_argument("--index-path", default=None,
                    help="dense corpus index dir; default <index>/<dataset>/<model>/<arm>")
    ap.add_argument("--top-k", type=int, default=100)
    a = ap.parse_args()

    from bench import paths
    from bench.config import load_model_config
    from bench.mvcomp.offline import write_run
    from bench.schema import load_qrels, qrels_to_ranx_dict
    from r1_dense_ladder import dense_point_run, load_dense_index, load_query_npz_single
    from r1_grid import _ndcg10

    model_name = load_model_config(a.model).name
    qpath = Path(a.queries_npz) if a.queries_npz else (
        paths.INDEX_DIR / a.dataset / model_name / "_dense_queries_wide.npz"
    )
    if a.dump_queries:
        dump_queries_all(a.model, a.dataset, a.languages, qpath)
        return

    index_path = Path(a.index_path) if a.index_path else paths.INDEX_DIR / a.dataset / model_name / a.arm
    ids, dmat = load_dense_index(index_path)
    q_uids, qmat = load_query_npz_single(qpath)
    qrels_dict = {
        str(k): {str(d): int(r) for d, r in v.items()}
        for k, v in qrels_to_ranx_dict(load_qrels(a.dataset)).items()
    }

    tag = f"r1_{a.point_label}_{a.seed}_dense"
    existing = [d for d in paths.RUNS_DIR.glob(f"*_{model_name}_{a.dataset}_{a.arm}_{tag}")
                if (d / "meta.json").exists()]
    if existing:
        print(f"[skip] run dir exists ({existing[0].name})")
        return

    # the "point" is the whole corpus: every cached page participates
    uids, sub_ids, scores, idx = dense_point_run(
        qmat, q_uids, ids, dmat, ids, qrels_dict, top_k=a.top_k
    )
    if not uids:
        raise SystemExit("no evaluable queries (no golds inside the corpus?)")

    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_name = f"{ts}_{model_name}_{a.dataset}_{a.arm}_{tag}"
    qrels_out = {u: qrels_dict[u] for u in uids if u in qrels_dict}
    d_dim = int(dmat.shape[1])
    meta = {
        "method": "dense", "point": a.point_label, "seed": a.seed,
        "model": model_name, "dataset": a.dataset, "arm": a.arm,
        "dense_model": model_name,
        "bytes_per_page": d_dim * 2,  # deployable fp16 single vector
        "d_native": d_dim, "n_pages": len(sub_ids), "n_queries": len(uids),
        "top_k": a.top_k, "timestamp": ts,
    }
    write_run(paths.RUNS_DIR, run_name, uids, sub_ids, scores, idx, qrels_out, meta)
    ndcg = _ndcg10(uids, sub_ids, scores, idx, qrels_out)
    print(f"[ok] dense point={a.point_label} seed={a.seed} ndcg@10={ndcg:.4f} "
          f"n_pages={len(sub_ids)} n_q={len(uids)} -> {run_name}")


if __name__ == "__main__":
    main()
