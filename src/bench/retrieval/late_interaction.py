"""Streaming late-interaction (MaxSim) retrieval with optional int8 embedding cache.

Multi-vector page embeddings are huge (~19 MB/page bf16 for nemotron-colembed-8b), so:
- without cache: documents are embedded chunk by chunk and scored immediately (nothing kept)
- with cache_dir: each chunk's embeddings are persisted as per-token-vector symmetric int8
  (~2x smaller than bf16, MaxSim quality loss is negligible) and reused on the next run —
  re-benchmarking with cached embeddings needs no GPU forward passes over documents.

Cache layout: <cache_dir>/mv_<chunk>_<lo>_<hi>.npz  {kind, q(int8), scale(f16), lens?, doc_lo, doc_hi}
The cache key is the corpus order, so cache_dir must encode dataset/model/arm/scope.
"""

import logging
import os
from pathlib import Path

import numpy as np

from bench.adapters.base import EmbeddingAdapter

log = logging.getLogger(__name__)


def _quantize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Encode a token block for the on-disk cache as (codes, per-token scale).

    Default is per-token absmax int8, which is what every cache built before 2026-07-26
    contains. Setting ``BENCH_STORE_FP16=1`` stores float16 values with a unit scale instead,
    so the cache holds the encoder's own output and any quantizer can be applied to it later
    rather than being baked in at embedding time.

    The fp16 path is deliberately expressed in the SAME (codes, scale) shape rather than a new
    format, because every reader multiplies them back together --
    ``z["q"].astype(np.float32) * z["scale"].astype(np.float32)`` in
    ``bench.mvcomp.cache_index`` -- so a unit scale makes full-precision caches load through
    the existing path with no reader change anywhere. Mixed int8 and fp16 caches can therefore
    coexist and even be passed to one CorpusCache together.

    Cost: fp16 is 2*d bytes per token against int8's d + 2, i.e. very close to 2x on disk.
    """
    if os.environ.get("BENCH_STORE_FP16") == "1":
        return x.astype(np.float16), np.ones((*x.shape[:-1], 1), dtype=np.float16)
    scale = np.abs(x).max(axis=-1, keepdims=True).astype(np.float32) / 127.0
    scale[scale == 0] = 1.0
    return np.round(x / scale).astype(np.int8), scale.astype(np.float16)


def _save_chunk(path: Path, embs) -> None:
    import torch

    tmp = path.with_suffix(".tmp.npz")
    if isinstance(embs, torch.Tensor):
        x = embs.detach().to(torch.float32).cpu().numpy()
        q, scale = _quantize(x)
        np.savez(tmp, kind="padded", q=q, scale=scale)
    else:  # list of [tokens_i, dim] tensors
        lens = np.array([e.shape[0] for e in embs], dtype=np.int32)
        x = torch.cat([e.detach().to(torch.float32).cpu() for e in embs]).numpy()
        q, scale = _quantize(x)
        np.savez(tmp, kind="list", q=q, scale=scale, lens=lens)
    tmp.rename(path)


def _load_chunk(path: Path):
    import torch

    z = np.load(path, allow_pickle=False)
    x = z["q"].astype(np.float32) * z["scale"].astype(np.float32)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # float32 to match what the models' forward_* methods return (mixed dtypes break einsum)
    t = torch.from_numpy(x).to(device=device, dtype=torch.float32)
    if str(z["kind"]) == "list":
        return list(torch.split(t, z["lens"].tolist()))
    return t


def stream_search(
    adapter: EmbeddingAdapter,
    query_embeddings,
    payloads: list[str],
    kind: str,  # "image" | "text"
    top_k: int = 100,
    chunk_size: int = 128,
    cache_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (scores [nq, k], global doc indices [nq, k])."""
    import torch

    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)

    n_q = len(query_embeddings)
    k = min(top_k, len(payloads))
    run_scores = torch.full((n_q, 0), float("-inf"))
    run_idx = torch.zeros((n_q, 0), dtype=torch.int64)

    for ci, lo in enumerate(range(0, len(payloads), chunk_size)):
        hi = min(lo + chunk_size, len(payloads))
        cache_file = cache_dir / f"mv_{ci:05d}_{lo}_{hi}.npz" if cache_dir else None
        if cache_file is not None and cache_file.exists():
            d_emb = _load_chunk(cache_file)
        else:
            log.info("late-interaction embed chunk %d-%d / %d", lo, hi, len(payloads))
            if kind == "image":
                d_emb = adapter.embed_images(payloads[lo:hi])
            else:
                d_emb = adapter.embed_texts(payloads[lo:hi], is_query=False)
            if cache_file is not None:
                _save_chunk(cache_file, d_emb)
        scores = adapter.score(query_embeddings, d_emb)
        scores = torch.as_tensor(
            np.asarray(scores.cpu() if hasattr(scores, "cpu") else scores), dtype=torch.float32
        )
        idx = torch.arange(lo, hi, dtype=torch.int64).expand(n_q, -1)
        run_scores = torch.cat([run_scores, scores], dim=1)
        run_idx = torch.cat([run_idx, idx], dim=1)
        if run_scores.shape[1] > k:
            run_scores, keep = torch.topk(run_scores, k=k, dim=1)
            run_idx = torch.gather(run_idx, 1, keep)

    if run_scores.shape[1] > k:
        run_scores, keep = torch.topk(run_scores, k=k, dim=1)
        run_idx = torch.gather(run_idx, 1, keep)
    return run_scores.numpy(), run_idx.numpy()
