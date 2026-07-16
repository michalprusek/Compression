"""Embed-only corpus cache builder: populate the multi-vector int8 cache that
`late_interaction.stream_search` reads, without scoring a single query.

Motivation: `bench run` disables the multi-vector cache in smoke mode (so smoke runs stay
fast), and a full `bench run` re-embeds the corpus AND scores every query while it's at it —
wasteful when the only goal right now is populating the cache once for later reuse. Phase 2
needs ColNomic/ColQwen ViDoRe caches (~19k pages) built ahead of time, cache-only, and later
an external distractor pool on top of it.

    PYTHONPATH=src:scripts .venv/bin/python scripts/r1_embed_corpus.py \
        --model colnomic-multimodal-7b --dataset vidore_v3 --shard 0 --n-shards 4

Cache layout (must match what `late_interaction._save_chunk`/`CorpusCache` expect):
    <INDEX_DIR>/<dataset>/<model.name>/<arm>/mv_pooled_all/mv_<ci:05d>_<lo>_<hi>.npz

Sharding is over CHUNK RANGES, not pages. Chunk boundaries (ci, lo, hi) are computed over
the FULL corpus payload list -- exactly as `stream_search` would number them -- so the cache
filename for a given chunk is identical no matter how many shards are running. Shard i then
processes only the chunks where `ci % n_shards == shard`. Slicing the payload list BEFORE
chunking (so each shard sees its own small payload list) would look simpler, but
`stream_search`/this loop would then renumber chunks starting from 0 within that slice,
producing filenames that collide across shards and don't correspond to the full-corpus
chunk they actually hold -- silently corrupting the cache. Hence the loop below always
iterates the full-corpus chunk boundaries and only skips (not renumbers) unowned chunks.

Resumable by construction: a chunk whose cache file already exists is skipped, whether that
file was written by an earlier run of this same shard or (for --n-shards 1) by a prior
`bench run`.
"""

import argparse
from pathlib import Path

from bench.adapters.base import EmbeddingAdapter
from bench.retrieval.late_interaction import _save_chunk


def embed_corpus(
    adapter: EmbeddingAdapter,
    payloads: list[str],
    cache_dir: Path,
    chunk_size: int,
    shard: int = 0,
    n_shards: int = 1,
) -> tuple[int, int]:
    """Embed and cache every chunk owned by this shard. Chunk boundaries (ci, lo, hi) are
    computed over the FULL `payloads` list so `ci` -- and therefore the cache filename --
    matches what a non-sharded `stream_search` call would produce; only chunks with
    `ci % n_shards == shard` are embedded by this call. A chunk whose cache file already
    exists is skipped (resumable). Returns (n_embedded, n_skipped_existing)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    n_chunks = (len(payloads) + chunk_size - 1) // max(chunk_size, 1)
    n_embedded = n_skipped = 0
    for ci, lo in enumerate(range(0, len(payloads), chunk_size)):
        hi = min(lo + chunk_size, len(payloads))
        if ci % n_shards != shard:
            continue
        cache_file = cache_dir / f"mv_{ci:05d}_{lo}_{hi}.npz"
        if cache_file.exists():
            n_skipped += 1
            print(f"[skip] chunk {ci}/{n_chunks} ({lo}-{hi}): already cached")
            continue
        print(f"[embed] chunk {ci}/{n_chunks} ({lo}-{hi} of {len(payloads)} pages)")
        d_emb = adapter.embed_images(payloads[lo:hi])
        _save_chunk(cache_file, d_emb)
        n_embedded += 1
    print(f"shard {shard}/{n_shards}: embedded {n_embedded} chunk(s), skipped {n_skipped} "
          f"already-cached ({n_chunks} chunk(s) total, {len(payloads)} pages) -> {cache_dir}")
    return n_embedded, n_skipped


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="model config name, e.g. colnomic-multimodal-7b")
    ap.add_argument("--dataset", required=True, help="dataset name, e.g. vidore_v3")
    ap.add_argument("--arm", default="image", help="image (default) | render-<source>; image-payload arms only")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--chunk-size", type=int, default=0,
                     help="default: model cfg extra chunk_size_image (falls back to extra.chunk_size, then 128)")
    a = ap.parse_args()
    if not (0 <= a.shard < a.n_shards):
        raise SystemExit(f"--shard must be in [0, --n-shards={a.n_shards})")

    from bench import paths
    from bench.adapters import build_adapter
    from bench.config import load_model_config
    from bench.schema import load_corpus

    model_cfg = load_model_config(a.model)
    corpus = load_corpus(a.dataset)
    ds_dir = paths.dataset_dir(a.dataset)

    # --- payloads for the chosen arm: mirrors bench.cli.run's image-payload resolution
    if a.arm == "image":
        payloads = [str(ds_dir / p) for p in corpus["image_path"]]
    elif a.arm.startswith("render-"):
        from bench.render.text_to_image import render_paths

        payloads = render_paths(a.dataset, a.arm.removeprefix("render-"), corpus["doc_id"].tolist())
    else:
        raise SystemExit(
            f"--arm {a.arm!r} not supported: this builder only fills image multi-vector caches "
            "(image | render-<source>); use `bench run` for text arms"
        )

    adapter = build_adapter(model_cfg)
    chunk_size = a.chunk_size or model_cfg.extra.get("chunk_size_image", model_cfg.extra.get("chunk_size", 128))
    cache_dir = paths.INDEX_DIR / a.dataset / model_cfg.name / a.arm / "mv_pooled_all"

    print(f"model={model_cfg.name} dataset={a.dataset} arm={a.arm} n_pages={len(payloads)} "
          f"chunk_size={chunk_size} shard={a.shard}/{a.n_shards} -> {cache_dir}")
    embed_corpus(adapter, payloads, cache_dir, chunk_size, shard=a.shard, n_shards=a.n_shards)


if __name__ == "__main__":
    main()
