#!/usr/bin/env python3
"""Fit the residual codec: k-means centroids plus a shared scalar quantizer for the residual.

This is ColBERTv2's / PLAID's compression scheme, lifted out of the inverted-list machinery it
usually ships inside. The paper previously excluded residual quantization on the grounds that it
is "entangled with inverted-list machinery an exhaustive scan lacks". That reason is wrong: the
centroid assignment is a CODE, not a candidate generator, and an exhaustive scan simply decodes
every page. The excuse is retracted in Section 3 and this script is what replaces it.

The codec, following ColBERTv2 exactly:

  * ``centroids`` [K, D] -- MiniBatchKMeans over sampled token vectors. Each stored token keeps
    only the id of its nearest centroid.
  * ``cutoffs`` [2**b - 1] -- quantiles of the residual distribution at i / 2**b, i = 1..2**b-1,
    pooled over ALL coordinates (ColBERTv2 uses one shared grid, not a per-dimension one).
  * ``weights`` [2**b] -- quantiles at (i + 0.5) / 2**b, the value each bucket decodes to.

Stored size per token is ceil(log2 K)/8 bytes for the centroid id plus b*D/8 for the residual,
which ``bytes_per_page`` computes; at K = 1024 and D = 128 that is 3.85x for b = 2 and 7.42x for
b = 1, so the codec lands between EigQ-2 and binarization on the byte axis and is a direct
competitor to both.

K is a pre-registered choice (``PREREGISTRATION_resq.md``). PLAID scales K with corpus size
because it uses centroids to PRUNE; an exhaustive scan does not, so K here buys reconstruction
quality only, and 1024 keeps the id under 1.25 bytes. The fit sample is the same 200 pages and
seed the spectral basis uses, so "the fit is checkpoint-intrinsic" is tested on the same footing.

    python scripts/r1_fit_resq.py --model colnomic-multimodal-7b --dataset vidore_v3 --bits 2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def sample_tokens(cache, page_indices, sample_pages: int, seed: int) -> np.ndarray:
    """Non-zero token vectors from a deterministic page sample, as float32 [N, D]."""
    import torch

    rng = np.random.default_rng(seed)
    take = list(rng.choice(page_indices, size=min(sample_pages, len(page_indices)), replace=False))
    chunks = []
    for _gi, page in cache.iter_pages(take, device="cpu"):
        p = page.to(torch.float32)
        chunks.append(p[p.norm(dim=-1) > 1e-6])
    x = torch.cat(chunks).numpy()
    return x


# A codec fitted on too few tokens memorizes its sample: the centroids sit on the training
# points and the residual grid is fitted far too narrow, so at scoring time every coordinate
# saturates in an outer bucket and the codec degenerates to plain vector quantization -- while
# bytes_per_page still charges for every bit. Measured on synthetic data at K = 1024: 1,100
# tokens gives an in-sample |r| of 0.022 against a held-out 0.071 (3.2x), 100% of coordinates in
# an outer bucket, and only 7 of 1,024 centroids ever nearest to a held-out token. The old floor
# (len(x) > k) admitted exactly that, reported "dead levels 0", and exited 0.
MIN_TOKENS_PER_CENTROID = 100
HELDOUT_FRAC = 0.1
MAX_HELDOUT_RATIO = 1.5   # held-out |residual| / in-sample |residual|
MIN_CENTROID_COVERAGE = 0.5


def _assign(x, c):
    """Nearest centroid by squared distance -- the identical rule the transform applies."""
    import torch
    return (x @ c.T - 0.5 * (c * c).sum(dim=-1)).argmax(dim=-1)


def fit_resq(x: np.ndarray, k: int, bits: int, seed: int = 0) -> dict:
    """Centroids + shared residual grid. Returns the arrays that go into the npz."""
    import torch
    from sklearn.cluster import MiniBatchKMeans

    if len(x) < MIN_TOKENS_PER_CENTROID * k:
        raise ValueError(
            f"{len(x)} tokens for K={k}: under {MIN_TOKENS_PER_CENTROID * k} the centroids "
            f"memorize the sample and the residual grid is fitted too narrow to use")
    # Hold out a slice BEFORE fitting, so the generalization check below is honest.
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(x))
    n_hold = int(len(x) * HELDOUT_FRAC)
    hold, train = x[perm[:n_hold]], x[perm[n_hold:]]
    km = MiniBatchKMeans(n_clusters=k, n_init=3, batch_size=10000, max_iter=100, random_state=seed)
    km.fit(train)
    centroids = km.cluster_centers_.astype(np.float32)

    # Residuals against the assignment the decoder will make. Recomputed here rather than taken
    # from km.labels_ so the grid is fitted against the SAME nearest-centroid rule the transform
    # applies at scoring time; a mismatch there would be invisible and would bias every bucket.
    xt = torch.from_numpy(train)
    ct = torch.from_numpy(centroids)
    resid = (xt - ct[_assign(xt, ct)]).reshape(-1)

    # Does the fit generalize? Two statistics, both cheap, both of which fire on the failure
    # above: the held-out residual must not be much larger than the in-sample one, and the
    # held-out tokens must actually spread over the centroids they are paying 10 bits to index.
    ht = torch.from_numpy(hold)
    h_assign = _assign(ht, ct)
    h_resid_abs = float((ht - ct[h_assign]).abs().mean())
    coverage = len(torch.unique(h_assign)) / float(k)

    n_buckets = 2 ** bits
    q_cut = torch.arange(1, n_buckets, dtype=torch.float32) / n_buckets
    q_w = (torch.arange(n_buckets, dtype=torch.float32) + 0.5) / n_buckets
    # torch.quantile caps its input size; the residual pool is far larger, so sub-sample it
    # deterministically rather than let the call fail on a big checkpoint.
    pool = resid
    if len(pool) > 10_000_000:
        # A strided take, not randperm: the residual pool is ~1.9e9 elements on a 4,096-d
        # checkpoint and permuting it would allocate 15 GB of int64 indices to sample 1e7.
        # The stride is deterministic and, because the pool is a flattened [token, dim] matrix
        # whose row order is already a random page sample, it is not aligned with any dimension.
        pool = pool[:: max(1, len(pool) // 10_000_000)][:10_000_000]
    cutoffs = torch.quantile(pool, q_cut).numpy().astype(np.float32)
    weights = torch.quantile(pool, q_w).numpy().astype(np.float32)

    # A strictly increasing grid is what bucketize assumes, and distinct WEIGHTS are what make a
    # bucket worth its bits. A degenerate residual distribution (a checkpoint whose tokens sit
    # almost on their centroids, say) collapses either. Both are checked, and both at every bit
    # width: an earlier version tested `len(cutoffs) > 1`, which can never fire at b = 1 -- the
    # one bit width where the real degeneracy is weights[0] == weights[1] and there is exactly
    # one cutoff to look at.
    dead = int((np.diff(cutoffs) <= 0).sum()) + int((np.diff(weights) <= 0).sum())
    resid_abs = float(resid.abs().mean())
    ratio = h_resid_abs / max(resid_abs, 1e-12)
    if ratio > MAX_HELDOUT_RATIO:
        raise ValueError(
            f"held-out residual is {ratio:.2f}x the in-sample one (limit {MAX_HELDOUT_RATIO}): "
            f"the codec memorized its fit sample and its grid is too narrow to use")
    if coverage < MIN_CENTROID_COVERAGE:
        raise ValueError(
            f"only {coverage:.1%} of {k} centroids are nearest to any held-out token (limit "
            f"{MIN_CENTROID_COVERAGE:.0%}): the id spends more bits than it carries")
    return {"centroids": centroids, "cutoffs": cutoffs, "weights": weights,
            "_meta": {"k": k, "bits": bits, "n_tokens": int(len(x)), "d": int(x.shape[1]),
                      "dead_levels": dead, "resid_std": float(resid.std()),
                      "resid_abs_mean": resid_abs, "heldout_abs_mean": h_resid_abs,
                      "heldout_ratio": ratio, "centroid_coverage": coverage}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--point", default="all")
    ap.add_argument("--seed", default="s0")
    ap.add_argument("--bits", default="2,1", help="comma-separated residual bit widths")
    ap.add_argument("--k", type=int, default=1024, help="number of centroids (pre-registered)")
    ap.add_argument("--fit-pages", type=int, default=200)
    ap.add_argument("--fit-seed", type=int, default=0)
    ap.add_argument("--cache-dir", action="append",
                    help="explicit cache source(s), in corpus block order; omit to let "
                         "resolve_cache_sources pick pooled-or-subset dirs correctly")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()

    from bench import paths  # noqa: F401  (kept: the out-dir default reads INDEX_DIR)
    from bench.config import load_model_config
    from bench.mvcomp.cache_index import CorpusCache
    from bench.schema import load_corpus
    from r1_grid import _resolve_subset, resolve_cache_sources

    model_name = load_model_config(a.model).name
    corpus = load_corpus(a.dataset)
    # Never assemble the cache list here. ColEmbed on ViDoRe has no mv_pooled_all -- its cache is
    # split into per-subset dirs that CorpusCache concatenates BY POSITION, so any order but the
    # corpus's own block order silently retrieves the wrong document for every page whose block
    # moved. Hard-coding mv_pooled_all made this script skip ColEmbed with a FileNotFoundError,
    # which was at least loud; globbing the subsets instead would have been the silent version.
    cache = CorpusCache(resolve_cache_sources(a.cache_dir, a.dataset, model_name, corpus))
    page_indices, _doc_ids, _q = _resolve_subset(a.point, a.seed, a.dataset, corpus)
    out_dir = Path(a.out_dir) if a.out_dir else paths.INDEX_DIR / a.dataset / model_name / "_r1_fits"
    out_dir.mkdir(parents=True, exist_ok=True)

    x = sample_tokens(cache, page_indices, a.fit_pages, a.fit_seed)
    print(f"[fit] {model_name}/{a.dataset}: {len(x)} tokens x {x.shape[1]} dims "
          f"from {min(a.fit_pages, len(page_indices))} pages")

    for bits in (int(b) for b in a.bits.split(",") if b.strip()):
        z = fit_resq(x, a.k, bits, seed=a.fit_seed)
        meta = z.pop("_meta")
        # Provenance goes INSIDE the npz, not only into the sidecar json, because nothing
        # downstream reads a sidecar. Without it a codec fitted for another checkpoint of the
        # same width, or on another dataset, or on a ladder subset, loads and scores in silence:
        # measured on two synthetic 128-d checkpoints, a foreign codec drops held-out
        # reconstruction cosine from 0.925 to 0.426 and still writes a row at exactly the
        # pre-registered 3.85x. The filename cannot carry this: it holds k and bits only.
        meta.update({"model": model_name, "dataset": a.dataset, "point": a.point,
                     "fit_pages": a.fit_pages, "fit_seed": a.fit_seed})
        path = out_dir / f"resq_k{a.k}_b{bits}.npz"
        np.savez(path, meta=np.array(json.dumps(meta)), **z)
        (out_dir / f"resq_k{a.k}_b{bits}.json").write_text(json.dumps(meta, indent=1))
        print(f"[fit] b={bits}: centroids {z['centroids'].shape}, {2 ** bits} buckets, "
              f"dead levels {meta['dead_levels']}, residual |mean| {meta['resid_abs_mean']:.4f} "
              f"-> {path}")
        # Refuse rather than warn: a codec with a collapsed level pays for bits it cannot spend,
        # and every ratio computed from it would be right about the bytes and wrong about what
        # they buy. Nothing downstream re-checks a codec that was written.
        assert meta["dead_levels"] == 0, (
            f"{path}: {meta['dead_levels']} collapsed grid level(s) -- the residual distribution "
            f"is degenerate at {bits} bit(s) and the codec would pay for levels it cannot use")


if __name__ == "__main__":
    main()
