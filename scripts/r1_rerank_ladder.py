"""R1 reranker baseline on the scale ladder (RQ4 reference line).

For each ladder point, take the DENSE baseline run's top-``depth`` (default 20) per query,
rerank those pages with Qwen3-VL-Reranker-8B reading page IMAGES (vidore corpus image
paths), and write a run dir named exactly like the r1_grid ones but with method
``dense_rerank`` -- one of scripts/r1_frontier.py's ``BASELINE_METHODS`` -- so the frontier
collector picks it up as a horizontal RQ4 reference line rather than a compression-frontier
scatter point.

The dense top-``depth`` ranking is IDENTICAL across the frontier-model overlays that share a
point/seed (same underlying dense embedding model / page subset / query set -- verified 92/92
identical at points 500 and 19000). The reranker is therefore run ONCE per (point, seed) and
the resulting reranked ordering is written as a ``dense_rerank`` run dir for every overlay
found: each dir's ``meta.model`` is that overlay's frontier model, which is what drives the
r1_frontier facet the reference line lands in. Pass ``--frontier-model`` to restrict to one.

Ranks below ``depth`` keep their original dense order, scored below the reranked block (same
convention as bench.rerank.rerank_run). Output run.parquet carries all of the dense run's
top-k pages so nDCG@10 / recall@10 are computed over the same candidate set as the dense line.

    # on kajman (GPU 1): rerank both ladder points, all overlays, seed s0
    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src:scripts .venv/bin/python \
        scripts/r1_rerank_ladder.py --points 500,19000 --seed s0

    # local smoke of the run-dir assembly only (synthetic scores, no GPU/vLLM):
    PYTHONPATH=src:scripts .venv/bin/python scripts/r1_rerank_ladder.py \
        --dry-run --runs-dir /tmp/fake_runs --points 500 --seed s0
"""

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def find_dense_runs(runs_dir: Path, dataset: str, arm: str, point: str, seed: str):
    """Completed dense run dirs (meta.json present) for one ladder point/seed, one per
    frontier-model overlay. Returns [(dir, meta), ...] sorted by dir name."""
    out = []
    for d in sorted(runs_dir.glob(f"*_{dataset}_{arm}_r1_{point}_{seed}_dense")):
        mj = d / "meta.json"
        if d.is_dir() and mj.exists() and (d / "run.parquet").exists():
            meta = json.loads(mj.read_text())
            if meta.get("method") == "dense":
                out.append((d, meta))
    return out


def dense_blocks(run_parquet: Path, depth: int):
    """{query_uid: (head_docs[<=depth], tail_docs[rest])} in dense-rank order."""
    df = pd.read_parquet(run_parquet)
    blocks = {}
    for q, g in df.groupby("query_uid", sort=False):
        docs = g.sort_values("rank")["doc_id"].tolist()
        blocks[q] = (docs[:depth], docs[depth:])
    return blocks


def _synthetic_score(quid: str, doc: str) -> float:
    """Deterministic pseudo-reranker score in [0, 1) for --dry-run: reorders the block so
    the assembly (sort + floor-fill) is exercised, without a GPU or vLLM."""
    h = hashlib.sha1(f"{quid}|{doc}".encode()).digest()
    return int.from_bytes(h[:4], "big") / 2**32


def rerank_point(blocks, qtext, score_head, depth: int):
    """blocks: {quid: (head, tail)}. score_head(quid, head_docs) -> {doc: score}.
    Returns {quid: {doc: final_score}} with the reranked head on top and the untouched
    tail floored below it (floor - j*1e-3), matching bench.rerank.rerank_run."""
    run_dict = {}
    for quid, (head, tail) in blocks.items():
        new_scores = dict(score_head(quid, head))
        floor = min(new_scores.values()) if new_scores else 0.0
        for j, doc in enumerate(tail, start=1):
            new_scores[doc] = floor - j * 1e-3
        run_dict[quid] = new_scores
    return run_dict


def write_rerank_run(runs_dir: Path, run_name: str, run_dict, qrels_dict, meta) -> Path:
    """run.parquet (query_uid, doc_id, rank, score; ranked by descending score) + qrels.json
    + meta.json -- exactly the layout scripts/r1_frontier.collect_runs consumes."""
    out = runs_dir / run_name
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for quid, scores in run_dict.items():
        for rank, (doc, sc) in enumerate(sorted(scores.items(), key=lambda kv: -kv[1]), start=1):
            rows.append((quid, doc, rank, float(sc)))
    pd.DataFrame(rows, columns=["query_uid", "doc_id", "rank", "score"]).to_parquet(
        out / "run.parquet", index=False
    )
    (out / "qrels.json").write_text(json.dumps(qrels_dict))
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--dataset", default="vidore_v3")
    ap.add_argument("--arm", default="image", help="dense run-dir arm (also what the reranker SEES)")
    ap.add_argument("--points", default="500,19000", help="comma-separated ladder points")
    ap.add_argument("--seed", default="s0")
    ap.add_argument("--depth", type=int, default=20, help="rerank the dense top-N (EXTENSIONS.md §3: 20)")
    ap.add_argument("--frontier-model", default=None,
                    help="restrict output to this overlay; default = every overlay found at the point")
    ap.add_argument("--reranker-hf", default="Qwen/Qwen3-VL-Reranker-8B")
    ap.add_argument("--reranker-name", default="qwen3-vl-reranker-8b")
    ap.add_argument("--gpu-util", type=float, default=0.85)
    ap.add_argument("--limit", type=int, default=0, help="cap queries per point (debug)")
    ap.add_argument("--runs-dir", default=None, help="default: bench.paths.RUNS_DIR")
    ap.add_argument("--dry-run", action="store_true",
                    help="assemble run dirs from SYNTHETIC scores (no GPU/vLLM) -- local test")
    a = ap.parse_args()

    from bench import paths

    runs_dir = Path(a.runs_dir) if a.runs_dir else paths.RUNS_DIR
    points = [p.strip() for p in a.points.split(",") if p.strip()]
    ds_dir = paths.dataset_dir(a.dataset)

    # Corpus (image paths) + query text are only needed by the REAL reranker path; skip
    # them under --dry-run so the run-dir assembly can be exercised without the dataset.
    llm = template = corpus = qtext = image_payload = None
    if not a.dry_run:
        from bench.rerank import image_payload, load_reranker
        from bench.schema import load_corpus, load_queries

        corpus = load_corpus(a.dataset).set_index("doc_id")
        q = load_queries(a.dataset)
        qtext = dict(zip(q["query_uid"], q["text"]))
        _t0 = time.time()
        llm, template = load_reranker(a.reranker_hf, a.gpu_util)
        print(f"[load] reranker up in {time.time() - _t0:.1f}s")

    def make_score_head(timing: dict):
        if a.dry_run:
            def score_head(quid, head):
                return {d: _synthetic_score(quid, d) for d in head}
            return score_head

        def score_head(quid, head):
            payloads = [
                image_payload((ds_dir / corpus.loc[d, "image_path"]).resolve()) for d in head
            ]
            t0 = time.time()
            outputs = llm.score(qtext[quid], payloads, chat_template=template, use_tqdm=False)
            timing["s"] += time.time() - t0
            timing["pairs"] += len(head)
            return {d: float(o.outputs.score) for d, o in zip(head, outputs)}
        return score_head

    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    n_written = 0
    for point in points:
        dense_runs = find_dense_runs(runs_dir, a.dataset, a.arm, point, a.seed)
        if a.frontier_model:
            dense_runs = [(d, m) for d, m in dense_runs if m.get("model") == a.frontier_model]
        if not dense_runs:
            print(f"[skip] point={point} seed={a.seed}: no dense run dir found")
            continue

        # The overlays share an identical dense ordering (verified); rerank the first once.
        canon_dir, canon_meta = dense_runs[0]
        blocks = dense_blocks(canon_dir / "run.parquet", a.depth)
        if a.limit:
            blocks = dict(list(blocks.items())[: a.limit])

        timing = {"s": 0.0, "pairs": 0}
        run_dict = rerank_point(blocks, qtext, make_score_head(timing), a.depth)
        if timing["pairs"]:
            print(f"[rerank] point={point}: {timing['pairs']} pairs in {timing['s']:.1f}s "
                  f"({1000 * timing['s'] / max(timing['pairs'], 1):.1f} ms/pair)")

        for dense_dir, dense_meta in dense_runs:
            frontier_model = dense_meta["model"]
            qrels_dict = json.loads((dense_dir / "qrels.json").read_text())
            qrels_out = {u: qrels_dict[u] for u in run_dict if u in qrels_dict}
            run_name = (
                f"{ts}_{frontier_model}_{a.dataset}_{a.arm}_r1_{point}_{a.seed}_dense_rerank" + (f"_d{a.depth}" if a.depth != 20 else "")
            )
            existing = [d for d in runs_dir.glob(f"*_{run_name.split('_', 1)[1]}")
                        if (d / "meta.json").exists()]
            if existing:
                print(f"[skip] {run_name}: already exists ({existing[0].name})")
                continue
            meta = {
                "method": "dense_rerank" + (f"_d{a.depth}" if a.depth != 20 else ""), "point": point, "seed": a.seed,
                "model": frontier_model, "dataset": a.dataset, "arm": a.arm,
                "dense_model": dense_meta.get("dense_model"),
                "reranker": a.reranker_name, "reranker_hf": a.reranker_hf,
                "rerank_arm": "image", "rerank_depth": a.depth,
                "base_dense_run": dense_dir.name,
                "bytes_per_page": dense_meta.get("bytes_per_page"),
                "d_native": dense_meta.get("d_native"),
                "n_pages": dense_meta.get("n_pages"), "n_queries": len(run_dict),
                "top_k": dense_meta.get("top_k"), "timestamp": ts,
                "synthetic": bool(a.dry_run),
            }
            out = write_rerank_run(runs_dir, run_name, run_dict, qrels_out, meta)
            print(f"[ok] point={point:>6s} model={frontier_model} n_q={len(run_dict)} -> {out.name}")
            n_written += 1

    print(f"done: {n_written} dense_rerank run dir(s) written")


if __name__ == "__main__":
    main()
