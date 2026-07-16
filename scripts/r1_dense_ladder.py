"""R1 dense single-vector baseline (RQ4 reference lines) on the scale ladder.

Qwen3-VL-Embedding-8B dense cosine retrieval, restricted to each ladder point's page
subset and scored on the same fixed ladder query set, written as run dirs named exactly
like the r1_grid ones but with method ``dense`` -- one of scripts/r1_frontier.py's
``BASELINE_METHODS`` -- so the frontier collector picks each one up as a baseline
reference line rather than a compression-frontier scatter point.

The dense corpus index already exists on kajman at
``data/index/vidore_v3/qwen3-vl-embedding-8b/image`` (shard_*.npz of ids + fp16 emb,
built by bench.retrieval.dense.build_or_load_index). Dense QUERY vectors are NOT cached
by that pipeline, so this script has a one-off ``--dump-queries`` mode that loads the
qwen3-vl adapter (GPU), embeds just the ladder queries, and saves a single-vector npz
``{uids, mat[nq, D]}``; the scoring mode then needs no GPU.

    # once, on kajman (GPU): embed the ladder queries -> single-vector npz
    PYTHONPATH=src:scripts .venv/bin/python scripts/r1_dense_ladder.py --dump-queries
    # then (CPU is fine): score every ladder point/seed -> runs/*_r1_<point>_<seed>_dense
    PYTHONPATH=src:scripts .venv/bin/python scripts/r1_dense_ladder.py
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def load_dense_index(index_path) -> tuple[list[str], np.ndarray]:
    """Load a dense single-vector index (shard_*.npz written by
    bench.retrieval.dense.build_or_load_index) as (ids, matrix[N, D] float32), shards
    concatenated in filename order (which is corpus order)."""
    index_path = Path(index_path)
    shards = sorted(index_path.glob("shard_*.npz"))
    if not shards:
        raise FileNotFoundError(f"no shard_*.npz in {index_path}")
    ids: list[str] = []
    mats: list[np.ndarray] = []
    for s in shards:
        with np.load(s, allow_pickle=False) as z:
            ids.extend(str(i) for i in z["ids"])
            mats.append(z["emb"].astype(np.float32))
    return ids, np.concatenate(mats, axis=0)


def load_query_npz_single(path) -> tuple[list[str], np.ndarray]:
    """Load the single-vector query dump {uids, mat[nq, D]} written by --dump-queries."""
    z = np.load(path, allow_pickle=True)
    return [str(u) for u in z["uids"]], z["mat"].astype(np.float32)


def _l2norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return x / n


def dense_point_run(qmat, q_uids, ids, dmat, point_docids, qrels_dict, top_k: int = 100):
    """Cosine top-k of a dense single-vector index restricted to one ladder point's pages.

    Restricts the corpus matrix to the rows whose doc_id is in ``point_docids`` (kept in
    ``ids`` order, i.e. point_docids ∩ ids), keeps only the queries in ``q_uids`` that
    still have at least one gold inside that restricted subset (the ladder guarantees this
    for every point; a query whose golds all fell outside would otherwise contribute a
    meaningless empty result), and returns each kept query's cosine top-k.

    Returns (uids, sub_ids, scores[nq, k], idx[nq, k]) -- the position-aligned inputs
    bench.mvcomp.offline.write_run expects: ``idx`` are column positions into ``sub_ids``,
    each row sorted descending by score. Cosine is computed on L2-normalized vectors, so
    the result is invariant to any residual scaling in the cached embeddings."""
    point_set = {str(d) for d in point_docids}
    rows = [i for i, d in enumerate(ids) if str(d) in point_set]
    sub_ids = [str(ids[i]) for i in rows]
    sub_set = set(sub_ids)

    uids = [u for u in q_uids if set(qrels_dict.get(u, {})) & sub_set]
    if not uids or not sub_ids:
        return uids, sub_ids, np.zeros((len(uids), 0)), np.zeros((len(uids), 0), dtype=np.int64)

    uid_row = {u: i for i, u in enumerate(q_uids)}
    qsub = _l2norm(qmat[[uid_row[u] for u in uids]])
    dsub = _l2norm(dmat[rows])
    scores_full = qsub @ dsub.T  # [nq, n_sub] cosine
    k = min(top_k, len(sub_ids))
    idx = np.argsort(-scores_full, axis=1, kind="stable")[:, :k]  # stable -> deterministic ties
    scores = np.take_along_axis(scores_full, idx, axis=1)
    return uids, sub_ids, scores, idx


def dump_queries(model: str, dataset: str, out_path: Path) -> None:
    """Embed just the ladder query set with the (single-vector) model adapter and save
    a {uids, mat[nq, D]} npz. GPU step; run once on kajman."""
    from bench.adapters import build_adapter
    from bench.config import load_model_config
    from bench.schema import load_queries

    from bench import paths

    cfg = load_model_config(model)
    manifest = json.loads((paths.INDEX_DIR / dataset / "_r1_ladder.json").read_text())
    want = {str(u) for u in manifest["queries"]}
    queries = load_queries(dataset)
    queries = queries[queries["query_uid"].astype(str).isin(want)].reset_index(drop=True)
    if queries.empty:
        raise SystemExit(f"no ladder queries found in {dataset} queries.parquet (manifest has {len(want)})")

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
    ap.add_argument("--frontier-model", default=None,
                    help="model name recorded in the run dir + meta (drives the r1_frontier facet). "
                         "Default = --model. r1_frontier draws baselines per (model, dataset, point) "
                         "facet, so set this to a compression model's name to overlay this dense "
                         "reference line on THAT model's frontier plot.")
    ap.add_argument("--point", default=None, help="restrict to one ladder point; default = every point")
    ap.add_argument("--seed", default=None, help="restrict to one seed; default = every seed of each point")
    ap.add_argument("--dump-queries", action="store_true",
                    help="embed the ladder queries -> single-vector npz (GPU), then exit")
    ap.add_argument("--queries-npz", default=None,
                    help="single-vector query dump; default <index>/<dataset>/<model>/_dense_queries.npz")
    ap.add_argument("--index-path", default=None,
                    help="dense corpus index dir; default <index>/<dataset>/<model>/<arm>")
    ap.add_argument("--top-k", type=int, default=100)
    a = ap.parse_args()

    from bench import paths
    from bench.config import load_model_config
    from bench.mvcomp.offline import write_run
    from bench.schema import load_qrels, qrels_to_ranx_dict
    from r1_grid import _ndcg10

    model_name = load_model_config(a.model).name
    # the true dense model addresses its index/query caches; frontier_model only labels the
    # run dir + meta (the facet the RQ4 reference line lands in) -- default keeps it honest.
    frontier_model = a.frontier_model or model_name
    qpath = Path(a.queries_npz) if a.queries_npz else (
        paths.INDEX_DIR / a.dataset / model_name / "_dense_queries.npz"
    )

    if a.dump_queries:
        dump_queries(a.model, a.dataset, qpath)
        return

    index_path = Path(a.index_path) if a.index_path else paths.INDEX_DIR / a.dataset / model_name / a.arm
    ids, dmat = load_dense_index(index_path)
    q_uids, qmat = load_query_npz_single(qpath)

    manifest = json.loads((paths.INDEX_DIR / a.dataset / "_r1_ladder.json").read_text())
    # normalize qrels keys/doc_ids to str so they line up with q_uids (str) and ids (str)
    qrels_dict = {
        str(k): {str(d): int(r) for d, r in v.items()}
        for k, v in qrels_to_ranx_dict(load_qrels(a.dataset)).items()
    }

    runs_dir = paths.RUNS_DIR
    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    d_dim = int(dmat.shape[1])
    print(
        f"dense baseline: model={model_name} dataset={a.dataset} index n={len(ids)} dim={d_dim} "
        f"queries={qpath.name} ({len(q_uids)})"
    )

    points = [a.point] if a.point else list(manifest["points"])
    n_new = n_skip = 0
    for point in points:
        if point not in manifest["points"]:
            raise SystemExit(f"point {point} not in ladder manifest; have {sorted(manifest['points'])}")
        seeds = [a.seed] if a.seed else list(manifest["points"][point])
        for seed in seeds:
            if seed not in manifest["points"][point]:
                raise SystemExit(f"seed {seed} not in point {point}; have {sorted(manifest['points'][point])}")
            point_docids = [str(d) for d in manifest["points"][point][seed]]
            uids, sub_ids, scores, idx = dense_point_run(
                qmat, q_uids, ids, dmat, point_docids, qrels_dict, top_k=a.top_k
            )
            if not uids:
                print(f"[skip] point={point} seed={seed}: no evaluable queries")
                continue

            # resumable: only a COMPLETED run (meta.json written last) blocks a rerun
            tag = f"r1_{point}_{seed}_dense"
            existing = [d for d in runs_dir.glob(f"*_{frontier_model}_{a.dataset}_{a.arm}_{tag}")
                        if (d / "meta.json").exists()]
            if existing:
                print(f"[skip] point={point} seed={seed}: run dir exists ({existing[0].name})")
                n_skip += 1
                continue

            run_name = f"{ts}_{frontier_model}_{a.dataset}_{a.arm}_{tag}"
            qrels_out = {u: qrels_dict[u] for u in uids if u in qrels_dict}
            meta = {
                "method": "dense", "point": point, "seed": seed,
                "model": frontier_model, "dataset": a.dataset, "arm": a.arm,
                "dense_model": model_name,  # true embedding model (frontier_model may relabel for overlay)
                "bytes_per_page": d_dim * 2,  # deployable fp16 single vector
                "d_native": d_dim, "n_pages": len(sub_ids), "n_queries": len(uids),
                "top_k": a.top_k, "timestamp": ts,
            }
            write_run(runs_dir, run_name, uids, sub_ids, scores, idx, qrels_out, meta)
            ndcg = _ndcg10(uids, sub_ids, scores, idx, qrels_out)
            print(f"[ok] dense point={point:>6s} seed={seed} ndcg@10={ndcg:.4f} "
                  f"n_pages={len(sub_ids)} n_q={len(uids)} -> {run_name}")
            n_new += 1

    print(f"done: {n_new} new dense run(s), {n_skip} skipped")


if __name__ == "__main__":
    main()
