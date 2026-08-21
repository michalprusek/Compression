"""Pre-flight smoke test for the llama-nemoretriever-colembed adapter.

Ten minutes against a multi-hour embed. Runs the REAL call path end to end on a handful of
real ViDoRe pages -- adapter -> _save_chunk -> CorpusCache -> offline_search -- because the
per-unit properties this checks (token width, padding, byte accounting) have all been wrong
before in ways that scored as a plausible number rather than raising.

    PYTHONPATH=src:scripts CUDA_VISIBLE_DEVICES=0 \
        /data/prusek/venvs/nemoret/bin/python scripts/_nemoret_smoke.py

Checks, in order (each prints PASS/FAIL and the script exits non-zero on any FAIL):
  1. the load-time bidirectionality guard passes on the real checkpoint;
  2. MUTATION: forcing the attention causal makes that same guard FAIL -- a guard whose test
     passes when the property is broken guards nothing;
  3. native token dim is 3,072;
  4. real (padding-stripped) tokens per page, and how much they vary with aspect ratio;
  5. the cache round-trips: token counts and values survive _save_chunk -> CorpusCache;
  6. end to end, a query whose gold page is in the sample retrieves that page first.
"""

import sys
from pathlib import Path

import numpy as np

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{(' — ' + detail) if detail else ''}", flush=True)
    if not ok:
        FAILURES.append(name)


def main() -> int:
    import torch

    from bench import paths
    from bench.adapters import build_adapter
    from bench.config import load_model_config
    from bench.mvcomp.cache_index import CorpusCache
    from bench.mvcomp.offline import MethodSpec, bytes_per_page, offline_search
    from bench.retrieval.late_interaction import _save_chunk
    from bench.schema import load_corpus, load_qrels, load_queries

    import transformers

    print(f"transformers {transformers.__version__}, torch {torch.__version__}")

    cfg = load_model_config("nemoret-colembed-3b-v1")
    adapter = build_adapter(cfg)

    # --- 1. the guard, on the real checkpoint -------------------------------------------
    from bench.adapters.nemoretriever_colembed import _assert_bidirectional

    model = adapter.model  # loading runs the guard; an exception here IS the failure
    cos = _assert_bidirectional(model)
    check("bidirectionality guard passes", cos <= 0.999, f"position-0 cos={cos:.6f}")

    # --- 2. MUTATION: break the property, the guard must notice --------------------------
    layers = model.language_model.model.layers if hasattr(model.language_model, "model") \
        else model.language_model.layers
    saved = [layer.self_attn.is_causal for layer in layers]
    try:
        for layer in layers:
            layer.self_attn.is_causal = True
        try:
            bad_cos = _assert_bidirectional(model)
            check("MUTATION: causal attention is rejected", False,
                  f"guard accepted a causal model (cos={bad_cos:.6f})")
        except RuntimeError as e:
            check("MUTATION: causal attention is rejected", True, str(e).splitlines()[0][:90])
    finally:
        for layer, was in zip(layers, saved):
            layer.self_attn.is_causal = was
    check("mutation reverted", _assert_bidirectional(model) <= 0.999)

    # --- 3/4. width and real token counts on real pages -----------------------------------
    corpus = load_corpus("vidore_v3")
    root = paths.dataset_dir("vidore_v3")
    # Tile count is chosen from the aspect ratio, so sample across the corpus rather than one
    # block: pages from different subsets have different page geometry.
    sample = corpus.iloc[[0, 1, 2, 3, len(corpus) // 2, len(corpus) // 2 + 1, -2, -1]]
    paths_list = [str(root / p) for p in sample["image_path"]]
    from PIL import Image
    ratios = []
    for p in paths_list:
        with Image.open(p) as im:
            ratios.append(im.width / im.height)

    embs = adapter.embed_images(paths_list)
    tens = list(embs) if not isinstance(embs, list) else embs
    real = [int((t.norm(dim=-1) > 1e-6).sum()) for t in tens]
    d_native = int(tens[0].shape[-1])
    check("native token dim is 3072", d_native == 3072, f"got {d_native}")
    print(f"      aspect ratios : {['%.2f' % r for r in ratios]}")
    print(f"      real tokens   : {real}")
    print(f"      padded tokens : {[int(t.shape[0]) for t in tens]}")
    # A page is 256 tokens per 512x512 tile plus a fixed prompt. dynamic_preprocess caps the
    # tiling at 6 tiles and adds a thumbnail whenever more than one is used, so a document
    # page saturates at 7 tiles and only a near-square page can come in lower. Assert the
    # architectural invariant -- tokens - prompt is a whole number of tiles, at most 7 -- and
    # print the distribution, rather than assuming either constancy or variation.
    prompt = min(real) % 256 if min(real) % 256 else 0
    tiles = [(r - prompt) / 256 for r in real]
    check("token counts decompose into whole 512x512 tiles (<= 7)",
          all(float(t).is_integer() and 1 <= t <= 7 for t in tiles),
          f"prompt={prompt} tok, tiles={sorted(set(tiles))}, counts={sorted(set(real))}")

    # --- 5. cache round-trip --------------------------------------------------------------
    tmp = Path(paths.DATA_ROOT) / "index" / "_smoke_nemoret" / "mv_pooled_all"
    tmp.mkdir(parents=True, exist_ok=True)
    for f in tmp.glob("mv_*.npz"):
        f.unlink()
    _save_chunk(tmp / f"mv_00000_0_{len(paths_list)}.npz", embs)
    cache = CorpusCache([tmp])
    check("cache spans the sample", cache.n_pages == len(paths_list), f"{cache.n_pages}")
    back = {gi: p for gi, p in cache.iter_pages(range(len(paths_list)), device="cpu")}
    got = [int(back[i].shape[0]) for i in range(len(paths_list))]
    check("stripped token counts survive the cache", got == real, f"{got} vs {real}")
    err = max(
        float((back[i].float() - tens[i][: real[i]].float().cpu()).abs().max())
        for i in range(len(paths_list))
    )
    # int8 is per-token absmax over an L2-normalized token, so its worst error is ~1/254 of
    # that token's largest coordinate; fp16 is three orders tighter. Read the substrate off
    # the file rather than the environment, so the bar cannot be relaxed by a stale export.
    codes_dtype = np.load(next(tmp.glob("mv_*.npz")))["q"].dtype
    substrate = "fp16" if codes_dtype == np.float16 else "int8"
    bar = 5e-3 if substrate == "fp16" else 5e-2
    check("values round-trip within the substrate's quantization error", err < bar,
          f"max abs err {err:.2e} < {bar} ({substrate} cache, codes {codes_dtype})")

    avg_tokens = sum(real) / len(real)
    bpp = bytes_per_page(MethodSpec(name="full"), avg_tokens, d_native)
    check("bytes/page is derived from REAL tokens, not padded ones",
          abs(bpp - avg_tokens * d_native) < avg_tokens * d_native * 0.01,
          f"{bpp/1e6:.2f} MB/page at {avg_tokens:.1f} tokens x {d_native}")

    # --- 6. end to end: does it actually retrieve? ----------------------------------------
    qrels = load_qrels("vidore_v3")
    docs = set(sample["doc_id"].astype(str))
    hit = qrels[qrels["doc_id"].astype(str).isin(docs)]
    if hit.empty:
        check("a query with gold in the sample exists", False, "no qrel covers the sampled pages")
    else:
        uid = str(hit.iloc[0]["query_uid"])
        gold = str(hit.iloc[0]["doc_id"])
        qtext = load_queries("vidore_v3")
        qtext = qtext[qtext["query_uid"].astype(str) == uid]["text"].iloc[0]
        q = adapter.embed_texts([qtext], is_query=True)
        q = [t[t.norm(dim=-1) > 1e-6].float().cpu() for t in (list(q) if not isinstance(q, list) else q)]
        doc_ids = sample["doc_id"].astype(str).tolist()
        scores, idx = offline_search(
            cache, list(range(len(paths_list))), q, MethodSpec(name="full"),
            top_k=len(paths_list), device="cpu",
        )
        ranked = [doc_ids[int(i)] for i in idx[0]]
        check("gold page ranks first among the sample", ranked[0] == gold,
              f"query {uid!r}: gold {gold}, got {ranked[0]} (scores {scores[0][:3].round(2).tolist()})")

    print()
    if FAILURES:
        print(f"SMOKE FAILED: {len(FAILURES)} check(s): {FAILURES}")
        return 1
    print("SMOKE OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
