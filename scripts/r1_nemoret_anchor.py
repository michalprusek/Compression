"""Reproduce llama-nemoretriever-colembed-3b-v1's own published ViDoRe v1 numbers.

A baseline you have not reproduced is a baseline you cannot interpret: without an anchor,
"this checkpoint scores low on our corpora" and "we loaded this checkpoint wrong" are the
same observation. That risk is unusually concrete here, because the checkpoint's custom
modeling code targets transformers 4.49 and obtains bidirectional attention by overriding a
private hook that transformers 4.53 removed -- a failure that raises nothing and merely
degrades the vectors.

So: run OUR adapter, OUR MaxSim, OUR nDCG on two small ViDoRe v1 sets whose scores NVIDIA
publishes, and require a match. This validates the whole path that will produce our paper
numbers, not merely that the weights load.

    PYTHONPATH=src:scripts CUDA_VISIBLE_DEVICES=0 \
        /data/prusek/venvs/nemoret/bin/python scripts/r1_nemoret_anchor.py

Published values are nDCG@5 from the model repository's own results.json at revision
75f7e7311c7a5965c535587fd5e563c5e4a3c583
(https://huggingface.co/nvidia/llama-nemoretriever-colembed-3b-v1/blob/main/results.json),
produced with vidore_benchmark 5.0.1.dev12 and reported in arXiv:2507.05513.
"""

import argparse
import json
from pathlib import Path

import numpy as np

PUBLISHED_NDCG5 = {
    "vidore/arxivqa_test_subsampled": 0.88351,
    "vidore/tabfquad_test_subsampled": 0.95935,
}

# Our nDCG comes from ranx over an exhaustive exact scan; theirs from vidore_benchmark's own
# harness. The two agree on the metric but not necessarily on every tie-break or on image
# decoding, and the encoder itself is bf16-nondeterministic. Two nDCG points is loose enough
# that neither of those trips it, and far tighter than any version-breakage would survive:
# a causally-run encoder loses a large fraction of its quality, not a fraction of a point.
TOLERANCE = 0.02


def ndcg_at_k(uids, doc_ids, scores, idx, qrels_dict, k: int = 5) -> float:
    from ranx import Qrels, Run, evaluate

    run = {
        str(uid): {doc_ids[int(idx[qi, r])]: float(scores[qi, r]) for r in range(idx.shape[1])}
        for qi, uid in enumerate(uids)
    }
    return float(evaluate(Qrels(qrels_dict), Run(run), f"ndcg@{k}", make_comparable=True))


def run_one(adapter, hf_id: str, cache_root: Path, batch_pages: int, device: str) -> dict:
    """Embed one ViDoRe v1 set and score it exhaustively. Returns the measured nDCG@5.

    ViDoRe v1 sets are one row per (query, page): the corpus is the DEDUPLICATED set of
    pages keyed by image_filename, and a query's single relevant page is the one on its own
    row. Rows may carry an empty query -- those pages join the corpus as distractors and
    contribute no query, which is what the published harness does too.
    """
    import torch
    from datasets import load_dataset
    from PIL import Image

    from bench.mvcomp.cache_index import CorpusCache
    from bench.mvcomp.offline import MethodSpec, offline_search
    from bench.retrieval.late_interaction import _save_chunk

    ds = load_dataset(hf_id, split="test")

    # deduplicate pages by filename, keeping first appearance as the corpus order
    doc_ids: list[str] = []
    seen: dict[str, int] = {}
    qrels: dict[str, dict[str, int]] = {}
    queries: list[tuple[str, str]] = []
    for i, row in enumerate(ds):
        fn = row["image_filename"] or f"_row{i}"
        if fn not in seen:
            seen[fn] = len(doc_ids)
            doc_ids.append(fn)
        q = (row["query"] or "").strip()
        if q:
            uid = f"q{i}"
            queries.append((uid, q))
            qrels[uid] = {fn: 1}
    print(f"  {hf_id}: {len(doc_ids)} pages, {len(queries)} queries")

    # embed pages into a throwaway cache, in corpus order
    cache_dir = cache_root / hf_id.replace("/", "__") / "mv_pooled_all"
    cache_dir.mkdir(parents=True, exist_ok=True)
    chunk = int(adapter.cfg.extra.get("chunk_size", 64))
    order: dict[str, int] = {}
    imgs: list[Image.Image] = []
    for i, row in enumerate(ds):
        fn = row["image_filename"] or f"_row{i}"
        if fn in order:
            continue
        order[fn] = len(imgs)
        imgs.append(row["image"].convert("RGB"))
    assert [k for k, _ in sorted(order.items(), key=lambda kv: kv[1])] == doc_ids

    for ci, lo in enumerate(range(0, len(imgs), chunk)):
        hi = min(lo + chunk, len(imgs))
        out = cache_dir / f"mv_{ci:05d}_{lo}_{hi}.npz"
        if out.exists():
            continue
        embs = adapter.model.forward_images(imgs[lo:hi], batch_size=adapter.cfg.batch_size_image)
        _save_chunk(out, embs)
        print(f"    embedded pages {lo}-{hi}", flush=True)

    cache = CorpusCache([cache_dir])
    assert cache.n_pages == len(doc_ids), f"{cache.n_pages} != {len(doc_ids)}"

    uids = [u for u, _ in queries]
    q_emb = adapter.embed_texts([t for _, t in queries], is_query=True)
    q_emb = [t[t.norm(dim=-1) > 1e-6].float().cpu()
             for t in (list(q_emb) if not isinstance(q_emb, list) else q_emb)]

    scores, idx = offline_search(
        cache, list(range(len(doc_ids))), q_emb, MethodSpec(name="full"),
        top_k=min(100, len(doc_ids)), batch_pages=batch_pages, device=device,
    )
    got = ndcg_at_k(uids, doc_ids, scores, idx, qrels, k=5)
    avg_tokens = float(np.mean([p.shape[0] for _, p in cache.iter_pages(range(min(64, len(doc_ids))))]))
    del imgs
    torch.cuda.empty_cache()
    return {"ndcg@5": got, "n_pages": len(doc_ids), "n_queries": len(uids), "avg_tokens": avg_tokens}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="nemoret-colembed-3b-v1")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-pages", type=int, default=64)
    ap.add_argument("--out", default=None, help="where to write the JSON verdict")
    a = ap.parse_args()

    from bench import paths
    from bench.adapters import build_adapter
    from bench.config import load_model_config

    adapter = build_adapter(load_model_config(a.model))
    cache_root = Path(paths.INDEX_DIR) / "_anchor" / a.model

    results, failures = {}, []
    for hf_id, published in PUBLISHED_NDCG5.items():
        r = run_one(adapter, hf_id, cache_root, a.batch_pages, a.device)
        delta = r["ndcg@5"] - published
        ok = abs(delta) <= TOLERANCE
        r |= {"published_ndcg@5": published, "delta": delta, "reproduced": ok}
        results[hf_id] = r
        print(f"[{'PASS' if ok else 'FAIL'}] {hf_id}: ours {r['ndcg@5']:.5f} vs published "
              f"{published:.5f} (delta {delta:+.5f}, tolerance {TOLERANCE})")
        if not ok:
            failures.append(hf_id)

    out = Path(a.out) if a.out else paths.RUNS_DIR / "r1_cert" / f"anchor_{a.model}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"model": a.model, "tolerance": TOLERANCE, "datasets": results,
         "all_reproduced": not failures}, indent=2))
    print(f"\nwrote {out}")

    if failures:
        print(f"ANCHOR FAILED on {failures}. Do NOT embed a corpus with this configuration: a "
              "checkpoint that does not reproduce its own published numbers cannot be "
              "reported as that checkpoint.")
        return 1
    print("ANCHOR OK — this configuration reproduces the checkpoint's published quality.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
