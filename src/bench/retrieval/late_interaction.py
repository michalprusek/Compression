"""Streaming late-interaction (MaxSim) retrieval.

Multi-vector page embeddings are far too large to persist (~19 MB/page for
nemotron-colembed-v2-8b), so documents are embedded chunk by chunk and scored
immediately against all query embeddings, keeping only a running top-k.
"""

import logging

import numpy as np

from bench.adapters.base import EmbeddingAdapter

log = logging.getLogger(__name__)


def stream_search(
    adapter: EmbeddingAdapter,
    query_embeddings,
    payloads: list[str],
    kind: str,  # "image" | "text"
    top_k: int = 100,
    chunk_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (scores [nq, k], global doc indices [nq, k])."""
    import torch

    n_q = len(query_embeddings)
    k = min(top_k, len(payloads))
    run_scores = torch.full((n_q, 0), float("-inf"))
    run_idx = torch.zeros((n_q, 0), dtype=torch.int64)

    for lo in range(0, len(payloads), chunk_size):
        hi = min(lo + chunk_size, len(payloads))
        log.info("late-interaction chunk %d-%d / %d", lo, hi, len(payloads))
        if kind == "image":
            d_emb = adapter.embed_images(payloads[lo:hi])
        else:
            d_emb = adapter.embed_texts(payloads[lo:hi], is_query=False)
        scores = adapter.score(query_embeddings, d_emb)
        scores = torch.as_tensor(np.asarray(scores.cpu() if hasattr(scores, "cpu") else scores), dtype=torch.float32)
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
