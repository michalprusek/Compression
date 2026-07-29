"""Text late-interaction scale ladder (A3): does the compression claim hold outside the
visual setting?

Every certificate in the study so far comes from a ColPali-family encoder over page images.
If compression tolerance really tracks the encoder rather than the corpus, a *text* late
interaction model should behave the same way under the same test: quality falls as the
corpus grows, the compressed-vs-full gap does not. If it does not hold, we have found the
boundary of the claim, which is equally worth reporting.

Design mirrors the visual wide tier rather than the deep ladder: all BEIR test queries are
kept (so power is high), gold documents are always in the pool, and distractors from the
same corpus grow the pool through nested points. Using distractors from the *same* corpus
avoids the domain shift the visual ladder inherits from govdocs1.

The document order is [all gold docs] ++ [non-gold distractors, shuffled once], so ladder
point N is exactly the first N documents and every point nests inside the next.

    PYTHONPATH=src:scripts /data/prusek/pylate_env/bin/python scripts/r1_text_ladder.py \
        --beir nq --points 19000,40000,75000,150000
"""

import argparse
import json
from pathlib import Path

import numpy as np


def load_beir(name: str):
    from datasets import load_dataset

    corpus = load_dataset(f"BeIR/{name}", "corpus", split="corpus")
    queries = load_dataset(f"BeIR/{name}", "queries", split="queries")
    qrels = load_dataset(f"BeIR/{name}-qrels", split="test")
    rels: dict[str, dict[str, int]] = {}
    for r in qrels:
        rels.setdefault(str(r["query-id"]), {})[str(r["corpus-id"])] = int(r["score"])
    qs = {str(r["_id"]): r["text"] for r in queries if str(r["_id"]) in rels}
    return corpus, qs, rels


def build_order(corpus, rels, max_docs: int, seed: int):
    """[gold ...] ++ [distractors ...] so every ladder point is a prefix."""
    gold = {d for v in rels.values() for d in v}
    gold_texts, other_ids, other_texts = {}, [], []
    for r in corpus:
        did = str(r["_id"])
        text = ((r.get("title") or "") + " " + (r.get("text") or "")).strip()
        if did in gold:
            gold_texts[did] = text
        elif len(other_ids) < max_docs:
            other_ids.append(did)
            other_texts.append(text)
    missing = sorted(gold - set(gold_texts))
    assert not missing, f"{len(missing)} gold docs absent from corpus, e.g. {missing[:3]}"

    gold_ids = sorted(gold_texts)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(other_ids))
    doc_ids = gold_ids + [other_ids[i] for i in perm]
    texts = [gold_texts[d] for d in gold_ids] + [other_texts[i] for i in perm]
    return doc_ids[:max_docs], texts[:max_docs], len(gold_ids)


def encode(model, texts, is_query, bs):
    import torch

    embs = model.encode(texts, is_query=is_query, batch_size=bs,
                        show_progress_bar=True, convert_to_numpy=False)
    out = []
    for e in embs:
        t = e if isinstance(e, torch.Tensor) else torch.tensor(np.asarray(e))
        t = t.detach().float().cpu()
        out.append(t[t.norm(dim=-1) > 1e-6])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--beir", default="nq")
    ap.add_argument("--model", default="lightonai/colbertv2.0")
    ap.add_argument("--model-name", default="colbertv2", help="cache/run label")
    ap.add_argument("--points", default="19000,40000,75000,150000")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=2048, help="documents per cache file")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fit-pages", type=int, default=200)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--embed-only", action="store_true")
    a = ap.parse_args()

    from bench import paths
    from bench.mvcomp.cache_index import CorpusCache
    from bench.mvcomp.offline import MethodSpec
    from bench.retrieval.late_interaction import _save_chunk
    from r1_grid import measure_avg_tokens, run_grid
    from r1_spectral import fit_spectral_basis

    points = sorted(int(p) for p in a.points.split(",") if p.strip())
    dataset = f"beir_{a.beir}"
    cache_dir = paths.INDEX_DIR / dataset / a.model_name / "text" / "mv_pooled_all"
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir.parent / "_ladder.json"

    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        doc_ids, n_gold = meta["doc_ids"], meta["n_gold"]
        qs = meta["queries"]
        rels = meta["qrels"]
        print(f"[resume] {len(doc_ids)} docs, {len(qs)} queries from {meta_path}")
        texts = None
    else:
        corpus, qs, rels = load_beir(a.beir)
        doc_ids, texts, n_gold = build_order(corpus, rels, max(points), a.seed)
        meta_path.write_text(json.dumps(
            {"doc_ids": doc_ids, "n_gold": n_gold, "queries": qs, "qrels": rels}))
        print(f"[build] {len(doc_ids)} docs ({n_gold} gold), {len(qs)} queries -> {meta_path}")

    from pylate import models

    need = [(ci, lo, min(lo + a.chunk, len(doc_ids)))
            for ci, lo in enumerate(range(0, len(doc_ids), a.chunk))]
    todo = [c for c in need if not (cache_dir / f"mv_{c[0]:05d}_{c[1]}_{c[2]}.npz").exists()]
    model = None
    if todo:
        assert texts is not None, (
            f"{len(todo)} cache chunks missing but {meta_path} exists; delete it to re-embed")
        model = models.ColBERT(model_name_or_path=a.model, device=a.device)
        print(f"[embed] {len(todo)}/{len(need)} chunks")
        for ci, lo, hi in todo:
            _save_chunk(cache_dir / f"mv_{ci:05d}_{lo}_{hi}.npz",
                        encode(model, texts[lo:hi], False, a.batch_size))

    qpath = cache_dir.parent / "_queries.npz"
    if not qpath.exists():
        model = model or models.ColBERT(model_name_or_path=a.model, device=a.device)
        uids = sorted(qs)
        qe = encode(model, [qs[u] for u in uids], True, a.batch_size)
        import torch
        np.savez(qpath, uids=np.array(uids),
                 lens=np.array([len(t) for t in qe], dtype=np.int32),
                 flat=torch.cat(qe).numpy().astype(np.float16))
        print(f"[embed] {len(uids)} queries -> {qpath}")
    if a.embed_only:
        return

    from r1_dump_queries import load_query_npz

    uids, q_embs = load_query_npz(qpath)
    uids = [str(u) for u in uids]
    emb_of = dict(zip(uids, q_embs))
    cache = CorpusCache([cache_dir])
    _, first = next(cache.iter_pages([0], device="cpu"))
    d = int(first.shape[-1])

    fits = paths.INDEX_DIR / dataset / a.model_name / "_r1_fits"
    ss_path = fits / "ss_basis.npz"
    if not ss_path.exists():
        fit_spectral_basis(cache, list(range(min(points))), d, ss_path,
                           sample_pages=a.fit_pages)

    for point in points:
        page_indices = list(range(point))
        doc_sub = doc_ids[:point]
        in_pool = set(doc_sub)
        keep = [u for u in uids if set(rels.get(u, {})) & in_pool]
        q_sub = [emb_of[u] for u in keep]
        qrels_dict = {u: {k: int(v) for k, v in rels[u].items() if k in in_pool} for u in keep}
        specs = [MethodSpec(name="full"),
                 MethodSpec(name="bin", binary=True),
                 MethodSpec(name="pool50", pool_ratios=(0.5,))]
        specs += [MethodSpec(name=f"eq{b}", ss_path=str(ss_path), eq_bits=b) for b in (1, 2, 3)]
        avg_tokens = measure_avg_tokens(cache, page_indices, device=a.device)
        print(f"\n=== {dataset} @{point} docs, {len(keep)} queries, d={d}, "
              f"{avg_tokens:.0f} tokens/doc")
        for r in run_grid(cache=cache, page_indices=page_indices, doc_ids=doc_sub,
                          uids=keep, q_embs=q_sub, specs=specs, qrels_dict=qrels_dict,
                          runs_dir=paths.RUNS_DIR, model=a.model_name, dataset=dataset,
                          point=str(point), seed="s0", fit_tag=f"{dataset}-text",
                          d_native=d, avg_tokens=avg_tokens, top_k=100, device=a.device,
                          transform_workers=0, tag_suffix=""):
            print(json.dumps(r))


if __name__ == "__main__":
    main()
