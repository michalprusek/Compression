"""Dense (single-vector) retrieval: shard-checkpointed corpus embedding + exact cosine top-k.

Index layout: data/index/<dataset>/<model>/<arm>/shard_<i>.npz  (ids: list[str], emb: float16)
Shards make multi-hour embedding runs resumable after a crash.
"""

import json
import logging
from pathlib import Path

import numpy as np

from bench.adapters.base import EmbeddingAdapter

log = logging.getLogger(__name__)

SHARD_SIZE = 1024


def build_or_load_index(
    adapter: EmbeddingAdapter,
    doc_ids: list[str],
    payloads: list[str],
    kind: str,  # "image" -> payloads are image paths, "text" -> payloads are document texts
    index_path: Path,
) -> tuple[list[str], np.ndarray]:
    index_path.mkdir(parents=True, exist_ok=True)
    manifest = index_path / "manifest.json"
    expected = {"n_docs": len(doc_ids), "kind": kind, "model": adapter.cfg.name}
    if manifest.exists() and json.loads(manifest.read_text()) != expected:
        raise RuntimeError(f"index at {index_path} was built with different settings; delete it first")
    manifest.write_text(json.dumps(expected))

    n_shards = (len(doc_ids) + SHARD_SIZE - 1) // SHARD_SIZE
    for s in range(n_shards):
        shard_file = index_path / f"shard_{s:05d}.npz"
        if shard_file.exists():
            continue
        lo, hi = s * SHARD_SIZE, min((s + 1) * SHARD_SIZE, len(doc_ids))
        log.info("embedding shard %d/%d (%d docs)", s + 1, n_shards, hi - lo)
        if kind == "image":
            emb = adapter.embed_images(payloads[lo:hi])
        else:
            emb = adapter.embed_texts(payloads[lo:hi], is_query=False)
        tmp = shard_file.with_suffix(".tmp.npz")
        np.savez(tmp, ids=np.array(doc_ids[lo:hi]), emb=np.asarray(emb, dtype=np.float16))
        tmp.rename(shard_file)

    ids: list[str] = []
    mats: list[np.ndarray] = []
    for s in range(n_shards):
        with np.load(index_path / f"shard_{s:05d}.npz", allow_pickle=False) as z:
            ids.extend(z["ids"].tolist())
            mats.append(z["emb"])
    matrix = np.concatenate(mats, axis=0) if mats else np.zeros((0, 0), dtype=np.float16)
    if ids != doc_ids:
        raise RuntimeError(f"index at {index_path} is stale (doc order mismatch); delete it and rerun")
    return ids, matrix


def search(
    query_embeddings: np.ndarray,
    doc_ids: list[str],
    doc_matrix: np.ndarray,
    top_k: int = 100,
    query_chunk: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact cosine top-k on GPU if available. Returns (scores [nq,k], indices [nq,k])."""
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    docs = torch.from_numpy(doc_matrix).to(device=device, dtype=torch.float32)
    k = min(top_k, docs.shape[0])
    all_scores, all_idx = [], []
    for i in range(0, query_embeddings.shape[0], query_chunk):
        q = torch.from_numpy(query_embeddings[i : i + query_chunk]).to(device=device, dtype=torch.float32)
        scores = q @ docs.T
        s, idx = torch.topk(scores, k=k, dim=1)
        all_scores.append(s.cpu().numpy())
        all_idx.append(idx.cpu().numpy())
    return np.concatenate(all_scores), np.concatenate(all_idx)
