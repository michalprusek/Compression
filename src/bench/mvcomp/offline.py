"""Offline rescoring engine: evaluate any compression MethodSpec from cached
full-precision multi-vector embeddings — no GPU forward passes per config.

Doc pipeline order matches the online adapters (PCA -> pool -> PQ|binary); queries
stay full precision except PCA projection (same basis) and the explicitly symmetric
binary_query variant. FDE specs score by a single dot product per page, optionally
followed by exact-MaxSim rescoring of the FDE top-k (fde_rescore)."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bench.mvcomp.fde import FDEConfig, fde_doc, fde_query
from bench.mvcomp.transforms import (
    binarize_multivectors,
    pool_tokens_hierarchical,
    pq_reconstruct,
    project_multivectors,
)
from bench.paths import REPO_ROOT


@dataclass(frozen=True)
class MethodSpec:
    name: str
    pca_path: str | None = None
    pca_dim: int = 0
    pool_ratios: tuple[float, ...] = ()
    pq_path: str | None = None
    binary: bool = False
    binary_query: bool = False
    fde: FDEConfig | None = None
    fde_rescore: int = 0


def _load_npz(path: str):
    p = Path(path)
    return np.load(p if p.is_absolute() else REPO_ROOT / p)


def load_artifacts(spec: MethodSpec) -> dict:
    import torch

    art = {}
    if spec.pca_path:
        z = _load_npz(spec.pca_path)
        art["pca_mean"] = torch.from_numpy(z["mean"]).float()
        art["pca_comp"] = torch.from_numpy(z["components"][:, : spec.pca_dim]).float()
    if spec.pq_path:
        art["pq_centroids"] = torch.from_numpy(_load_npz(spec.pq_path)["centroids"]).float()
    return art


def apply_doc_pipeline(page, spec: MethodSpec, art: dict):
    if spec.pca_path:
        page = project_multivectors(page, art["pca_mean"], art["pca_comp"])
    if spec.pool_ratios:
        page = pool_tokens_hierarchical(page.unsqueeze(0), spec.pool_ratios)[0]
        page = page[page.norm(dim=-1) > 1e-6]
    if spec.pq_path:
        page = pq_reconstruct(page, art["pq_centroids"])
    elif spec.binary:
        page = binarize_multivectors(page)
    return page


def apply_query_pipeline(q, spec: MethodSpec, art: dict):
    if spec.pca_path:
        q = project_multivectors(q, art["pca_mean"], art["pca_comp"])
    if spec.binary_query:
        q = binarize_multivectors(q)
    return q


def _maxsim(queries: list, doc_batch: list, pad_floor: bool):
    """queries: list of [Tq, D]; doc_batch: list of [Td, D] -> [nq, nd] float32."""
    import torch

    nd = len(doc_batch)
    tmax = max(d.shape[0] for d in doc_batch)
    dpad = torch.zeros(nd, tmax, doc_batch[0].shape[-1])
    mask = torch.zeros(nd, tmax, dtype=torch.bool)
    for i, d in enumerate(doc_batch):
        dpad[i, : d.shape[0]] = d
        mask[i, : d.shape[0]] = True
    out = torch.empty(len(queries), nd)
    neg = torch.finfo(torch.float32).min
    for qi, q in enumerate(queries):
        sims = torch.einsum("td,npd->ntp", q.float(), dpad)  # [nd, Tq, Tp]
        sims = sims.masked_fill(~mask.unsqueeze(1), neg)
        m = sims.max(dim=-1).values  # [nd, Tq]
        if pad_floor:
            m = m.clamp_min(0)
        out[qi] = m.sum(dim=-1)
    return out


def offline_search(
    cache, page_indices, query_embs, spec: MethodSpec,
    top_k: int = 100, batch_pages: int = 256, pad_floor: bool = True, device: str = "cpu",
):
    """Returns (scores [nq, k], idx [nq, k]); idx are positions into page_indices."""
    import torch

    art = load_artifacts(spec)
    qs = [apply_query_pipeline(q.float().cpu(), spec, art) for q in query_embs]
    pos_of = {int(g): i for i, g in enumerate(page_indices)}
    k = min(top_k, len(page_indices))

    if spec.fde is not None:
        qf = torch.stack([fde_query(q, spec.fde) for q in qs])  # [nq, dim]
        docs_f, order = [], []
        kept_pages = {} if spec.fde_rescore else None
        for gi, page in cache.iter_pages(page_indices, device=device):
            page = apply_doc_pipeline(page, spec, art) if (spec.pca_path or spec.pool_ratios) else page
            docs_f.append(fde_doc(page, spec.fde))
            order.append(pos_of[gi])
            if kept_pages is not None:
                kept_pages[pos_of[gi]] = page
        dmat = torch.stack(docs_f)  # [np, dim]
        scores = qf @ dmat.T  # [nq, np]
        full = torch.full((len(qs), len(page_indices)), torch.finfo(torch.float32).min)
        full[:, torch.as_tensor(order)] = scores
        if spec.fde_rescore:
            r = min(spec.fde_rescore, full.shape[1])
            cand = full.topk(r, dim=1).indices  # [nq, r]
            out_s = torch.empty(len(qs), min(k, r))
            out_i = torch.empty(len(qs), min(k, r), dtype=torch.int64)
            for qi, q in enumerate(qs):
                pages = [kept_pages[int(c)] for c in cand[qi]]
                ms = _maxsim([q], pages, pad_floor)[0]
                s, o = ms.topk(min(k, r))
                out_s[qi], out_i[qi] = s, cand[qi][o]
            return out_s.numpy(), out_i.numpy()
        s, i = full.topk(k, dim=1)
        return s.numpy(), i.numpy()

    run_s = torch.full((len(qs), 0), torch.finfo(torch.float32).min)
    run_i = torch.zeros((len(qs), 0), dtype=torch.int64)
    batch, batch_pos = [], []

    def flush():
        nonlocal run_s, run_i, batch, batch_pos
        if not batch:
            return
        s = _maxsim(qs, batch, pad_floor)
        run_s = torch.cat([run_s, s], dim=1)
        run_i = torch.cat([run_i, torch.as_tensor(batch_pos).expand(len(qs), -1)], dim=1)
        if run_s.shape[1] > k:
            run_s, keep = torch.topk(run_s, k=k, dim=1)
            run_i = torch.gather(run_i, 1, keep)
        batch, batch_pos = [], []

    for gi, page in cache.iter_pages(page_indices, device=device):
        batch.append(apply_doc_pipeline(page, spec, art))
        batch_pos.append(pos_of[gi])
        if len(batch) >= batch_pages:
            flush()
    flush()
    run_s, keep = torch.topk(run_s, k=run_s.shape[1], dim=1)  # final descending sort
    run_i = torch.gather(run_i, 1, keep)
    return run_s.numpy(), run_i.numpy()


def bytes_per_page(spec: MethodSpec, avg_tokens: float, d_native: int) -> float:
    """Deployable index bytes per page (doc side)."""
    if spec.fde is not None:
        return spec.fde.dim(spec.pca_dim or d_native) * 2  # fp16 single vector
    toks = avg_tokens
    for r in spec.pool_ratios:
        toks *= r
    d = spec.pca_dim or d_native
    if spec.pq_path:  # centroids [M, C, dsub]
        m = _load_npz(spec.pq_path)["centroids"].shape[0]
        # M code bytes + fp16 renorm scale per token (deployable ADC needs it — see latency.py)
        return toks * (m + 2)
    if spec.binary:
        return toks * d / 8
    return toks * d  # int8


def write_run(runs_dir, run_name, query_uids, doc_ids, scores, idx, qrels_dict, meta):
    import pandas as pd

    out = Path(runs_dir) / run_name
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for qi, quid in enumerate(query_uids):
        for rank in range(idx.shape[1]):
            rows.append((quid, doc_ids[int(idx[qi, rank])], rank + 1, float(scores[qi, rank])))
    pd.DataFrame(rows, columns=["query_uid", "doc_id", "rank", "score"]).to_parquet(
        out / "run.parquet", index=False
    )
    (out / "qrels.json").write_text(json.dumps(qrels_dict))
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return out
