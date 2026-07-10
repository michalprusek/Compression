"""Latency harness: method-native index materialization + per-query scoring timers.

Measures the SCORING path only (query encoding by the embedding model is identical
across doc-side methods and excluded; method-specific query prep — PCA projection,
binarization, PQ LUT construction, FDE encoding — IS included). batch=1, warmup +
median/p95, torch everywhere; CPU runs pin torch.set_num_threads(8).

Each MethodSpec kind gets its own "native" on-disk/in-memory representation instead
of dense fp32 MaxSim, mirroring what a real deployment would store:
  - plain (no pq/binary/fde): padded fp16 [N, Tmax, D] + bool mask -> fp16 MaxSim.
  - binary: packed uint8 [sum_T, D/8] bit-sign codes -> asymmetric fp query x
    unpacked ±1/sqrt(D) doc matmul, then segment MaxSim.
  - pq: uint8 codes [sum_T, M] (one centroid index per subspace) + fp16 per-token
    renorm scale [sum_T] -> real ADC: a per-query-token [M, C] LUT is built once,
    then scored by gathering lut[token, subspace, code], summing over subspaces
    (no reconstruction) and multiplying by the token's scale. The scale carries
    pq_reconstruct's per-token L2-renormalization — which the quality path scores
    against (it removes PQ norm bias) — into ADC exactly:
    s_t * sum_m lut[t, m, code] == <q_t, renorm(rec_t)>. Deployable cost is
    M code bytes + 2 scale bytes per token (bytes_per_page accounts M + 2).
  - fde: single fp16 vector per page -> one matvec, no MaxSim needed.
"""

import time
from dataclasses import replace

import numpy as np
import torch

from bench.mvcomp.fde import fde_doc, fde_query
from bench.mvcomp.offline import apply_doc_pipeline, apply_query_pipeline, load_artifacts


def _ordered_pages(cache, page_indices, spec, art):
    """apply_doc_pipeline'd pages, reordered to match page_indices — cache.iter_pages
    yields in sorted-global-index order, not necessarily the caller's order (same
    pos_of trick offline_search uses so index position i always corresponds to
    page_indices[i])."""
    pos_of = {int(g): i for i, g in enumerate(page_indices)}
    pages = [None] * len(page_indices)
    for gi, page in cache.iter_pages(page_indices):
        pages[pos_of[gi]] = apply_doc_pipeline(page, spec, art)
    return pages


def materialize_index(cache, page_indices, spec, art) -> dict:
    if spec.fde is not None:
        pages = _ordered_pages(cache, page_indices, spec, art)
        mat = torch.stack([fde_doc(p, spec.fde) for p in pages]).half()
        return {"kind": "fde", "mat": mat}

    if spec.pq_path:
        cents = art["pq_centroids"]  # [M, C, dsub]
        M, C, dsub = cents.shape
        # Derive codes from the PRE-quantization page (PCA/pool applied, PQ reconstruction
        # NOT yet applied) rather than from apply_doc_pipeline's output, which for a pq
        # spec is already pq_reconstruct'd AND per-token renormalized. Re-quantizing that
        # renormalized reconstruction is not idempotent in general (the renorm scalar
        # differs per token and can flip the nearest-centroid argmin in a subspace), so it
        # can silently diverge from the codes pq_reconstruct itself used. Computing codes
        # straight from the pre-renorm vector keeps them identical by construction.
        pre_spec = replace(spec, pq_path=None, binary=False)
        pages = _ordered_pages(cache, page_indices, pre_spec, art)
        codes, scales = [], []
        for p in pages:
            x = p.reshape(len(p), M, dsub)
            d2 = (cents**2).sum(-1) - 2 * torch.einsum("nmd,mcd->nmc", x, cents)
            code = d2.argmin(-1)  # [N, M]
            codes.append(code.to(torch.uint8))
            # Per-token renorm scale s_t = 1/||rec_t||: the quality path scores against
            # pq_reconstruct's L2-renormalized reconstruction, and s_t * sum_m lut equals
            # <q_t, renorm(rec_t)> exactly — without it the ADC ranks a different (worse)
            # function than the one whose quality was measured.
            m_idx = torch.arange(M).unsqueeze(0).expand(len(p), M)
            rec = cents[m_idx, code].reshape(len(p), -1)
            rn = rec.norm(dim=-1)
            scales.append(torch.where(rn > 0, 1.0 / rn, torch.zeros_like(rn)).half())
        return {"kind": "pq", "codes": torch.cat(codes), "scales": torch.cat(scales),
                "lens": torch.tensor([len(p) for p in pages]), "cents": cents}

    if spec.binary:
        pages = _ordered_pages(cache, page_indices, spec, art)  # already binarize_multivectors'd
        # binarize_multivectors maps tt >= 0 -> +1 (see transforms.py); pack with the same
        # >= 0 threshold so packed bits agree exactly with the doc-side quantization at a
        # component of exactly 0.0 (harmless here since the input is already ±1/sqrt(D)
        # and never exactly 0, but kept consistent on principle).
        packed = [np.packbits((p.numpy() >= 0).astype(np.uint8), axis=1) for p in pages]
        lens = torch.tensor([len(p) for p in pages])
        return {"kind": "binary", "codes": torch.from_numpy(np.concatenate(packed)),
                "lens": lens, "d": pages[0].shape[-1]}

    pages = _ordered_pages(cache, page_indices, spec, art)
    tmax = max(len(p) for p in pages)
    mat = torch.zeros(len(pages), tmax, pages[0].shape[-1], dtype=torch.float16)
    mask = torch.zeros(len(pages), tmax, dtype=torch.bool)
    for i, p in enumerate(pages):
        mat[i, : len(p)] = p.half()
        mask[i, : len(p)] = True
    return {"kind": "maxsim", "mat": mat, "mask": mask}


def _segment_maxsim(sims, lens):
    """sims [Tq, sum_T] with page segments of given lens -> [n_pages] MaxSim totals."""
    out = torch.empty(len(lens), device=sims.device)
    off = 0
    for i, n in enumerate(lens.tolist()):
        out[i] = sims[:, off : off + n].max(dim=1).values.clamp_min(0).sum()
        off += n
    return out


def _score(index, q, spec, art, device):
    q = apply_query_pipeline(q.float(), spec, art)
    if index["kind"] == "fde":
        qf = fde_query(q, spec.fde).half().to(device)
        return (index["mat"].to(device) @ qf).float()
    if index["kind"] == "maxsim":
        mat, mask = index["mat"].to(device), index["mask"].to(device)
        sims = torch.einsum("td,npd->ntp", q.half().to(device), mat)  # [n_pages, Tq, Tmax]
        m = sims.masked_fill(~mask.unsqueeze(1), torch.finfo(torch.float16).min).max(-1).values
        return m.clamp_min(0).sum(-1).float()
    if index["kind"] == "binary":
        bits = index["codes"].to(device)
        unpacked = torch.from_numpy(
            np.unpackbits(bits.cpu().numpy(), axis=1, count=index["d"]).astype(np.float32) * 2 - 1
        ).to(device) / index["d"] ** 0.5
        sims = q.to(device) @ unpacked.T  # [Tq, sum_T]
        return _segment_maxsim(sims, index["lens"].to(device))
    if index["kind"] == "pq":
        cents = index["cents"].to(device)  # [M, C, dsub]
        M, C, dsub = cents.shape
        lut = torch.einsum("tmd,mcd->tmc", q.reshape(-1, M, dsub).to(device), cents)  # [Tq, M, C]
        codes = index["codes"].long().to(device)  # [sum_T, M]
        sims = lut.permute(1, 0, 2).gather(  # per sub-space gather, summed over M -> ADC
            2, codes.T.unsqueeze(1).expand(M, lut.shape[0], -1)
        ).sum(0)  # [Tq, sum_T]
        sims = sims * index["scales"].to(device).float().unsqueeze(0)  # renorm: match quality path
        return _segment_maxsim(sims, index["lens"].to(device))
    raise ValueError(index["kind"])


def time_query(index, q, spec, art, device, return_top=False):
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    scores = _score(index, q, spec, art, device)
    top = scores.topk(min(10, len(scores))).indices
    if device == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1e3
    return (ms, top.cpu()) if return_top else ms


def run_latency(cache, page_indices, queries, spec, device, n_warmup=20, n_measure=200):
    if device == "cpu":
        torch.set_num_threads(8)
    art = load_artifacts(spec)
    index = materialize_index(cache, page_indices, spec, art)
    qs = (queries * ((n_warmup + n_measure) // len(queries) + 1))[: n_warmup + n_measure]
    times = [time_query(index, q, spec, art, device) for q in qs]
    m = np.array(times[n_warmup:])
    return {"median_ms": float(np.median(m)), "p95_ms": float(np.percentile(m, 95)),
            "device": device, "n_pages": len(page_indices)}
