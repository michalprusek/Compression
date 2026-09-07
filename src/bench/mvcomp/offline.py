"""Offline rescoring engine: evaluate any compression MethodSpec from cached
full-precision multi-vector embeddings — no GPU forward passes per config.

Doc pipeline order matches the online adapters (PCA -> pool -> PQ|binary); queries
stay full precision except PCA projection (same basis) and the explicitly symmetric
binary_query variant. FDE specs score by a single dot product per page, optionally
followed by exact-MaxSim rescoring of the FDE top-k (fde_rescore)."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bench.mvcomp.fde import FDEConfig, fde_doc, fde_query
from bench.mvcomp.transforms import (
    binarize_multivectors,
    eigen_quantize_multivectors,
    expand_binarize_multivectors,
    residual_quantize_multivectors,
    pool_tokens_hierarchical,
    pq_reconstruct,
    project_multivectors,
    spectral_split_multivectors,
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
    ss_path: str | None = None  # spectral head--tail basis npz {components [D, D]}
    ss_head: int = 0            # int8 head dims; tail = sign bits
    xb_path: str | None = None  # expanded-binarization npz {expansion [D, m]}
    eq_bits: int = 0            # eigen-scaled Lloyd--Max scalar quantization (needs ss_path)
    resq_path: str | None = None  # residual codec npz {centroids [K, D], cutoffs, weights}
    resq_bits: int = 0            # bits per residual dimension (needs resq_path)

    def __post_init__(self):
        # A path without its parameter, or a parameter without its path, is not a configuration
        # error that shows up as a crash: apply_doc_pipeline skips the operator and
        # bytes_per_page falls through to the int8 branch, so the row lands at FULL-PRECISION
        # quality and COMPRESSED-looking bytes under a compressed name. Refuse the pairing here,
        # where every script that builds a spec passes.
        for path, param, pname in ((self.resq_path, self.resq_bits, "resq_bits"),
                                   (self.ss_path, self.eq_bits, "eq_bits")):
            if param and not path:
                raise ValueError(f"{self.name}: {pname}={param} without its codec/basis path")
        if self.binary_query and not self.binary:
            raise ValueError(f"{self.name}: binary_query without binary")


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
    if spec.resq_path:
        z = _load_npz(spec.resq_path)
        # Provenance embedded by scripts/r1_fit_resq.py. A codec written before that existed has
        # none, and is refused rather than trusted: it cannot be told apart from one fitted for
        # another checkpoint of the same width, which loads as a clean matmul and scores.
        if "meta" not in z.files:
            raise ValueError(
                f"{spec.resq_path} carries no provenance; refit it with scripts/r1_fit_resq.py")
        art["resq_meta"] = json.loads(str(z["meta"]))
        art["resq_c"] = torch.from_numpy(z["centroids"]).float()
        art["resq_cut"] = torch.from_numpy(z["cutoffs"]).float()
        art["resq_w"] = torch.from_numpy(z["weights"]).float()
        # The codec's bit width is a property of the fitted file, not of the caller: a spec
        # asking for 2 bits against a 1-bit codebook would decode every residual to the wrong
        # bucket and still produce a plausible score. Refuse instead.
        assert len(art["resq_w"]) == 2 ** spec.resq_bits, (
            f"{spec.name}: codec has {len(art['resq_w'])} buckets, spec asks for "
            f"{2 ** spec.resq_bits} ({spec.resq_bits} bits)")
        # torch.bucketize's contract: boundaries must be strictly increasing, and there must be
        # one fewer of them than there are levels. A short or non-monotone cutoff array returns
        # undefined indices, or indexes fewer levels than the bytes paid for -- both silently.
        # This is the one choke point every scoring run passes, so it is checked here rather
        # than only in the fitter, and it also catches a hand-edited or foreign codec.
        assert len(art["resq_cut"]) == len(art["resq_w"]) - 1, (
            f"{spec.name}: {len(art['resq_cut'])} cutoffs for {len(art['resq_w'])} levels")
        assert bool((art["resq_cut"][1:] > art["resq_cut"][:-1]).all()), (
            f"{spec.name}: codec cutoffs are not strictly increasing; buckets collapse")
    if spec.ss_path:
        z = _load_npz(spec.ss_path)
        art["ss_comp"] = torch.from_numpy(z["components"]).float()
        if "eigenvalues" in z.files:
            art["ss_eig"] = torch.from_numpy(z["eigenvalues"]).float()
    if spec.xb_path:
        z = _load_npz(spec.xb_path)
        art["xb_exp"] = torch.from_numpy(z["expansion"]).float()
        art["xb_dec"] = torch.from_numpy(z["decode"]).float() if "decode" in z.files else None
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
    elif spec.resq_path:
        page = residual_quantize_multivectors(page, art["resq_c"], art["resq_cut"], art["resq_w"])
    elif spec.ss_path and spec.eq_bits:
        page = eigen_quantize_multivectors(page, art["ss_comp"], art["ss_eig"], spec.eq_bits)
    elif spec.ss_path:
        page = spectral_split_multivectors(page, art["ss_comp"], spec.ss_head)
    elif spec.xb_path:
        page = expand_binarize_multivectors(page, art["xb_exp"], decode=art.get("xb_dec"))
    return page


def apply_query_pipeline(q, spec: MethodSpec, art: dict):
    if spec.pca_path:
        q = project_multivectors(q, art["pca_mean"], art["pca_comp"])
    if spec.binary_query:
        q = binarize_multivectors(q)
    return q


# --- process-parallel doc-side transforms -----------------------------------
# Pooling (pool_tokens -> scipy `linkage`) is the only CPU-bound, single-threaded
# doc transform, and it dominates indexing on large corpora (19k pages x
# 773-2291 tokens, O(T^2)+ per page) while the GPU sits idle. offline_search(
# ..., transform_workers>0) fans apply_doc_pipeline out across a spawn ProcessPool
# for pool specs. Each worker is initialized ONCE with (spec, art) so those aren't
# re-pickled per page, and pins torch to a single thread (scipy/numpy already
# release the GIL — extra threads only oversubscribe). Results are numerically
# identical to the serial path: same apply_doc_pipeline on the same CPU inputs, and
# scipy's linkage is deterministic.
_WORKER_STATE: dict = {}


def _transform_worker_init(spec: MethodSpec, art: dict) -> None:
    import torch

    torch.set_num_threads(1)
    _WORKER_STATE["spec"] = spec
    _WORKER_STATE["art"] = art


def _transform_worker(page):
    return apply_doc_pipeline(page, _WORKER_STATE["spec"], _WORKER_STATE["art"])


def _iter_doc_pipeline(cache, page_indices, pos_of, spec: MethodSpec, art, device, transform_workers):
    """Yield (position, apply_doc_pipeline(page) on `device`) in cache.iter_pages order.

    Serial by default — identical to the old inline loop. With ``transform_workers > 0``
    AND a pool spec (the only expensive transform), the per-page pipeline is fanned out
    across a spawn ``ProcessPoolExecutor``: pages are loaded and submitted on CPU,
    transformed in workers, and each result is moved back to ``device`` for scoring —
    the same CPU -> transform -> device flow the serial path takes, so scores match
    bit-for-bit. Stream order is preserved (futures drained oldest-first), so the
    downstream top-k merge and tie-breaking are byte-for-byte unchanged."""
    import torch

    if not (transform_workers and transform_workers > 0 and spec.pool_ratios):
        for gi, page in cache.iter_pages(page_indices, device=device):
            yield pos_of[gi], apply_doc_pipeline(page, spec, art)
        return

    import multiprocessing as mp
    from collections import deque
    from concurrent.futures import ProcessPoolExecutor

    dev = torch.device(device)
    ctx = mp.get_context("spawn")  # fork + torch is unsafe
    max_inflight = 2 * transform_workers  # bound memory; don't buffer the whole corpus
    with ProcessPoolExecutor(
        max_workers=transform_workers, mp_context=ctx,
        initializer=_transform_worker_init, initargs=(spec, art),
    ) as ex:
        pending: deque = deque()  # (position, future); submission order == stream order
        # Load/submit on CPU (device="cpu"): workers are separate CPU processes and the
        # expensive pool step is CPU/numpy anyway; results are moved to `device` on drain.
        for gi, page in cache.iter_pages(page_indices, device="cpu"):
            pending.append((pos_of[gi], ex.submit(_transform_worker, page)))
            if len(pending) >= max_inflight:
                pos, fut = pending.popleft()
                yield pos, fut.result().to(dev)
        while pending:
            pos, fut = pending.popleft()
            yield pos, fut.result().to(dev)


def _maxsim(queries: list, doc_batch: list, pad_floor: bool):
    """queries: list of [Tq, D]; doc_batch: list of [Td, D] -> [nq, nd] float32 (CPU).

    doc_batch may be on any device (e.g. cuda pages straight from cache.iter_pages);
    queries are produced CPU-side by offline_search. Computation happens explicitly
    on doc_batch's device (queries are moved there) rather than relying on implicit
    cross-device copies, so mixed cpu-query x cuda-doc inputs can't crash; the result
    is always moved back to CPU so callers (which build CPU accumulators) don't have
    to know which device scoring ran on."""
    import torch

    dev = doc_batch[0].device
    nd = len(doc_batch)
    tmax = max(d.shape[0] for d in doc_batch)
    dpad = torch.zeros(nd, tmax, doc_batch[0].shape[-1], device=dev)
    mask = torch.zeros(nd, tmax, dtype=torch.bool, device=dev)
    for i, d in enumerate(doc_batch):
        d = d.to(dev)
        dpad[i, : d.shape[0]] = d
        mask[i, : d.shape[0]] = True
    out = torch.empty(len(queries), nd, device=dev)
    neg = torch.finfo(torch.float32).min
    for qi, q in enumerate(queries):
        sims = torch.einsum("td,npd->ntp", q.float().to(dev), dpad)  # [nd, Tq, Tp]
        sims = sims.masked_fill(~mask.unsqueeze(1), neg)
        m = sims.max(dim=-1).values  # [nd, Tq]
        if pad_floor:
            m = m.clamp_min(0)
        out[qi] = m.sum(dim=-1)
    return out.cpu()


def offline_search(
    cache, page_indices, query_embs, spec: MethodSpec,
    top_k: int = 100, batch_pages: int = 256, pad_floor: bool = True, device: str = "cpu",
    transform_workers: int = 0,
):
    """Returns (scores [nq, k], idx [nq, k]); idx are positions into page_indices.

    ``transform_workers > 0`` fans the CPU-bound doc-side transform (only pooling is
    expensive) across a spawn ProcessPool via ``_iter_doc_pipeline`` — see its docstring;
    results are numerically identical to the serial (``transform_workers=0``) path."""
    import torch

    art = load_artifacts(spec)
    qs = [apply_query_pipeline(q.float().cpu(), spec, art) for q in query_embs]
    pos_of = {int(g): i for i, g in enumerate(page_indices)}
    k = min(top_k, len(page_indices))

    if spec.fde is not None:
        # cache.iter_pages(..., device=device) puts doc pages (and everything
        # derived from them by apply_doc_pipeline/fde_doc) on `device`, while `qs`
        # are always CPU (see apply_query_pipeline above) -> without an explicit
        # common device, `qf @ dmat.T` crashes as soon as device="cuda". Pin every
        # FDE-branch tensor to `target_device` instead of trusting per-transform
        # device preservation.
        target_device = torch.device(device)
        qf = torch.stack([fde_query(q, spec.fde) for q in qs]).to(target_device)  # [nq, dim]
        docs_f, order = [], []
        kept_pages = {} if spec.fde_rescore else None
        # Route the pipeline through the shared helper so the FDE branch also gets
        # process-parallelism when pool_ratios is set (apply_doc_pipeline is a no-op for
        # an untransformed FDE spec, so this matches the old `... else page` guard).
        for pos_of_gi, page in _iter_doc_pipeline(
            cache, page_indices, pos_of, spec, art, device, transform_workers
        ):
            docs_f.append(fde_doc(page, spec.fde).to(target_device))
            order.append(pos_of_gi)
            if kept_pages is not None:
                # Keep the full-precision page on CPU, not `target_device`. This dict
                # accumulates ALL pages in the corpus (needed later to rescore whichever
                # ones land in the FDE top-k per query), so on cuda with a large corpus
                # (e.g. 8000 pages of [773, 4096] fp32) it would retain ~100GB of VRAM
                # and OOM (see cache_index.py's `torch.from_numpy(x).to(device)`, which
                # fails once the device fills up). Only ~fde_rescore pages per query are
                # ever needed on-device at once, so we move them back just-in-time below.
                kept_pages[pos_of_gi] = page.cpu()
        dmat = torch.stack(docs_f)  # [np, dim], target_device
        scores = qf @ dmat.T  # [nq, np]
        full = torch.full(
            (len(qs), len(page_indices)), torch.finfo(torch.float32).min, device=target_device,
        )
        full[:, torch.as_tensor(order, device=target_device)] = scores
        if spec.fde_rescore:
            r = min(spec.fde_rescore, full.shape[1])
            # page positions only (small [nq, r]) -> settle on CPU so the rescore
            # loop below never has to reason about target_device again.
            cand = full.topk(r, dim=1).indices.cpu()  # [nq, r]
            out_s = torch.empty(len(qs), min(k, r))
            out_i = torch.empty(len(qs), min(k, r), dtype=torch.int64)
            for qi, q in enumerate(qs):
                # kept_pages holds CPU tensors (see accumulation loop above); move only
                # this query's ~fde_rescore candidates to target_device so cuda runs
                # still rescore on-device instead of falling back to CPU maxsim.
                pages = [kept_pages[int(c)].to(target_device) for c in cand[qi]]
                ms = _maxsim([q], pages, pad_floor)[0]  # CPU
                s, o = ms.topk(min(k, r))
                out_s[qi], out_i[qi] = s, cand[qi][o]
            return out_s.numpy(), out_i.numpy()
        s, i = full.topk(k, dim=1)
        return s.cpu().numpy(), i.cpu().numpy()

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

    for pos, page in _iter_doc_pipeline(
        cache, page_indices, pos_of, spec, art, device, transform_workers
    ):
        batch.append(page)
        batch_pos.append(pos)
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
    if spec.resq_path:  # ceil(log2 K) bits of centroid id + resq_bits per residual dimension
        k = _load_npz(spec.resq_path)["centroids"].shape[0]
        return toks * (math.ceil(math.log2(k)) / 8 + spec.resq_bits * d / 8)
    if spec.ss_path and spec.eq_bits:  # per-dim Lloyd--Max codes; scales are per-checkpoint
        return toks * spec.eq_bits * d / 8
    if spec.ss_path:  # int8 head + sign-bit tail + two fp16 per-token scales
        return toks * (spec.ss_head + (d - spec.ss_head) / 8 + 4)
    if spec.xb_path:  # m sign bits; decode renormalizes, no per-token scale stored
        m = _load_npz(spec.xb_path)["expansion"].shape[1]
        return toks * m / 8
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
