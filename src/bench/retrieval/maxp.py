"""Chunk+MaxP ablation: long pages are split into paragraph-aligned chunks and a page
is scored by the max over its chunks (MaxP). Short pages stay as a single chunk, so the
ablation only changes the representation of the long-page tail.

Char budgets approximate tokens at ~4 chars/token: threshold 4096 chars ~ 1024 tokens,
chunk size 2048 chars ~ 512 tokens (zero overlap, per research recommendation).
"""

import re

THRESHOLD_CHARS = 4096
CHUNK_CHARS = 2048


def split_page(text: str, chunk_chars: int = CHUNK_CHARS, threshold_chars: int = THRESHOLD_CHARS) -> list[str]:
    text = text or ""
    if len(text) <= threshold_chars:
        return [text if text.strip() else " "]
    paragraphs = re.split(r"\n{2,}", text)
    chunks: list[str] = []
    cur = ""
    for p in paragraphs:
        if len(p) > chunk_chars:  # giant blob (e.g. one huge table) -> hard wrap
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.extend(p[i : i + chunk_chars] for i in range(0, len(p), chunk_chars))
        elif len(cur) + len(p) + 2 <= chunk_chars:
            cur = f"{cur}\n\n{p}" if cur else p
        else:
            chunks.append(cur)
            cur = p
    if cur:
        chunks.append(cur)
    chunks = [c for c in chunks if c.strip()]
    return chunks or [" "]


def build_chunks(payloads: list[str]) -> tuple[list[str], list[int]]:
    """Returns (chunk_texts, chunk_page_index) — page i may own several consecutive chunks."""
    chunk_texts: list[str] = []
    chunk_page: list[int] = []
    for i, text in enumerate(payloads):
        for c in split_page(text):
            chunk_texts.append(c)
            chunk_page.append(i)
    return chunk_texts, chunk_page


def maxp_search(
    query_embeddings,
    chunk_matrix,
    chunk_page: list[int],
    n_pages: int,
    top_k: int = 100,
    query_batch: int = 512,
):
    """Exact MaxP: cosine over all chunks, scatter-amax to pages, top-k pages.

    Returns (scores [nq, k], page indices [nq, k]).
    """
    import numpy as np
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    docs = torch.from_numpy(np.asarray(chunk_matrix)).to(device=device, dtype=torch.float32)
    page_map = torch.as_tensor(chunk_page, dtype=torch.int64, device=device)
    k = min(top_k, n_pages)
    out_scores, out_idx = [], []
    q = np.asarray(query_embeddings)
    for i in range(0, q.shape[0], query_batch):
        qb = torch.from_numpy(q[i : i + query_batch]).to(device=device, dtype=torch.float32)
        chunk_scores = qb @ docs.T  # [b, n_chunks]
        page_scores = torch.full((qb.shape[0], n_pages), float("-inf"), device=device)
        page_scores.scatter_reduce_(1, page_map.expand(qb.shape[0], -1), chunk_scores, reduce="amax")
        s, idx = torch.topk(page_scores, k=k, dim=1)
        out_scores.append(s.cpu().numpy())
        out_idx.append(idx.cpu().numpy())
    return np.concatenate(out_scores), np.concatenate(out_idx)
