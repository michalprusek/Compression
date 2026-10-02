"""Unified PCA/PQ fit script for R1 compression artifacts.

Fits an uncentered PCA basis and, optionally, MiniBatchKMeans PQ codebooks on cached
patch vectors read from one or more mv_*.npz chunk caches (via
bench.mvcomp.cache_index.CorpusCache), optionally restricted to one scale-ladder
point's pages (r1_build_ladder.py manifest). Generalizes the fit logic of
colembed_pca_fit.py (--no-center) and colembed_pq_fit.py (--pca-path) into a single
CLI keyed by an operator-chosen "fit_tag", so any (corpus-point, model) combination
gets its own artifact directory that scripts/r1_grid.py's `expand_grid` resolves by
--fit-tag at eval time.

Artifact layout — MUST match r1_grid.py's `_fit()` path convention exactly:

    <paths.INDEX_DIR>/_r1_fits/<fit_tag>/pca.npz
        mean       [D]         zeros (uncentered PCA -> offline.load_artifacts never
                                mean-subtracts anything the fit didn't already bake in)
        components [D, max_k]  right-singular vectors, max_k = max(--pca-dims);
                                offline.load_artifacts slices components[:, :pca_dim]

    <paths.INDEX_DIR>/_r1_fits/<fit_tag>/pqpca<K>_m<M>.npz
        centroids  [M, ncentroids, D/M]  fp32, fit in the PCA(K)-reduced + L2-renormed
                                         space (bench.mvcomp.transforms.pq_reconstruct
                                         consumer expects exactly this space)

Fit-tag naming discipline: one fit_tag per (corpus-point, model) pair, e.g.
"vidore19000s0-colembed" (the 19k ViDoRe corpus, ColEmbed's 4096-d patches) or
"vidore2000s0-colnomic" (the 2000-page/seed-s0 ViDoRe ladder point, ColNomic's 128-d
patches). The tag is an arbitrary string but MUST encode the model family: a PCA basis
fit on 4096-d patches applied to a 128-d model (or vice versa) will fail with a shape
error at best, or silently slice/broadcast into garbage at worst — offline.load_artifacts
performs no dimension cross-check against the cache it is later applied to. Reusing a
tag across model families corrupts every downstream run that references it.

    PYTHONPATH=src:scripts .venv/bin/python scripts/r1_fit.py \\
        --cache-dir data/index/vidore_v3/nemotron-colembed-v2-8b/image/mv_pooled_all \\
        --fit-tag vidore19000s0-colembed --pca-dims 512 256 128 \\
        --pq "256:128,64" "128:32"

    # restricted to one ladder point (fit-transfer ablation control):
    PYTHONPATH=src:scripts .venv/bin/python scripts/r1_fit.py \\
        --cache-dir data/index/vidore_v3/colnomic-multimodal-7b/image/mv_pooled_all \\
        --dataset vidore_v3 --pages-json data/index/vidore_v3/_r1_ladder.json \\
        --point 2000 --seed s0 --fit-tag vidore2000s0-colnomic --pca-dims 64 32 16
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans

from bench import paths


def sample_patches_from_pages(cache, page_indices, sample: int, rng: np.random.Generator) -> np.ndarray:
    """Sample real (non-padding — CorpusCache.iter_pages already strips it) patch
    vectors from `cache` restricted to `page_indices`, capped to a total budget of
    `sample` vectors. Each page is first capped to a generous multiple of its fair
    share of the budget so peak memory stays bounded when page_indices spans a large
    corpus; the pooled result is then subsampled down to exactly `sample`."""
    n_pages = max(len(page_indices), 1)
    per_page_cap = max(64, int(np.ceil(sample / n_pages * 4))) if sample else None
    rows = []
    for _, page in cache.iter_pages(page_indices, device="cpu"):
        x = page.numpy()
        if per_page_cap and len(x) > per_page_cap:
            x = x[rng.choice(len(x), per_page_cap, replace=False)]
        rows.append(x)
    X = np.concatenate(rows, 0) if rows else np.zeros((0, 0), dtype=np.float32)
    if sample and len(X) > sample:
        X = X[rng.choice(len(X), sample, replace=False)]
    return X


def fit_pca(X: np.ndarray, max_dim: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Uncentered PCA: SVD of the raw (un-mean-subtracted) patches — mean is zeros,
    matching colembed_pca_fit.py --no-center. Returns (mean[D], components[D, max_dim]).

    torch.svd_lowrank is a *randomized* approximate SVD (draws a random projection
    test matrix from the global torch RNG) — required for scalability at production
    sample sizes (up to ~150k x 4096), but that also makes it non-reproducible run to
    run unless the global RNG is pinned immediately beforehand, hence the explicit
    manual_seed here rather than relying on caller-side seeding."""
    Xt = torch.from_numpy(X)
    mean = torch.zeros(Xt.shape[1])
    torch.manual_seed(seed)
    _, _, V = torch.svd_lowrank(Xt, q=max_dim, niter=6)
    return mean.numpy(), V[:, :max_dim].contiguous().numpy()


def reduce_like_adapter(X: np.ndarray, mean: np.ndarray, components: np.ndarray, k: int) -> np.ndarray:
    """Replicate the online adapter's project_multivectors: center, project to k dims,
    L2-renorm. PQ codebooks must be fit in the SAME space the adapter feeds to
    pq_reconstruct — verbatim logic from colembed_pq_fit.py's _reduce_like_adapter,
    taking already-loaded (mean, components) arrays instead of re-reading a pca.npz."""
    Xr = (X - mean) @ components[:, :k]
    return Xr / np.clip(np.linalg.norm(Xr, axis=1, keepdims=True), 1e-12, None)


def fit_pq(X: np.ndarray, M: int, ncentroids: int, seed: int = 0) -> np.ndarray:
    """MiniBatchKMeans PQ codebook: split D into M sub-vectors, k-means-quantize each
    independently to `ncentroids` centroids. Returns centroids [M, ncentroids, D/M]."""
    D = X.shape[1]
    assert D % M == 0, f"D={D} not divisible by M={M}"
    dsub = D // M
    centroids = np.zeros((M, ncentroids, dsub), dtype=np.float32)
    for m in range(M):
        sub = X[:, m * dsub : (m + 1) * dsub]
        km = MiniBatchKMeans(n_clusters=ncentroids, n_init=3, batch_size=10000, max_iter=100, random_state=seed)
        centroids[m] = km.fit(sub).cluster_centers_
    return centroids


def resolve_ladder_pages(manifest: dict, point: str, seed: str, corpus) -> list[int]:
    """Map a ladder point's doc_ids to row positions in `corpus` (a bench.schema.load_corpus
    DataFrame) — the same position CorpusCache uses as its global page index, since
    caches are built in corpus row order (see cache_index.py's module docstring)."""
    if point not in manifest["points"] or seed not in manifest["points"][point]:
        avail = {p: sorted(s) for p, s in manifest["points"].items()}
        raise SystemExit(f"point/seed {point}/{seed} not in ladder manifest; available: {avail}")
    corpus_doc_ids = corpus["doc_id"].astype(str).tolist()
    pos_of_doc = {d: i for i, d in enumerate(corpus_doc_ids)}
    point_docs = [str(d) for d in manifest["points"][point][seed]]
    return [pos_of_doc[d] for d in point_docs]


def parse_pq_arg(spec: str) -> tuple[int, list[int]]:
    """'K:M1,M2' -> (K, [M1, M2])."""
    k_str, m_str = spec.split(":")
    return int(k_str), [int(m) for m in m_str.split(",")]


def fit_all(
    *, cache, page_indices: list[int], out_dir: Path,
    pca_dims: list[int], pq_specs: list[tuple[int, list[int]]],
    sample: int = 150_000, ncentroids: int = 256, seed: int = 0,
) -> dict:
    """Core fit routine, argparse-free and GPU-free: sample patches from `cache`
    restricted to `page_indices`, fit uncentered PCA up to max(pca_dims), then fit one
    PQ codebook per (K, M) pair in pq_specs (K must be <= max(pca_dims)). Saves
    pca.npz and pqpca<K>_m<M>.npz under out_dir per the fit-tag convention documented
    in the module docstring. Returns {"pca": path, "pq": [paths]}."""
    rng = np.random.default_rng(seed)
    X = sample_patches_from_pages(cache, page_indices, sample, rng)
    if len(X) == 0:
        raise ValueError("no real patches sampled from the given cache/page subset")

    max_dim = max(pca_dims)
    print(f"fitting uncentered PCA on {X.shape} patch vectors (max_dim={max_dim})")
    mean, components = fit_pca(X, max_dim, seed=seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    pca_path = out_dir / "pca.npz"
    np.savez(pca_path, mean=mean, components=components)
    print(f"saved {pca_path}: mean{mean.shape} components{components.shape}")

    pq_paths = []
    for K, Ms in pq_specs:
        if K > max_dim:
            raise ValueError(f"PQ K={K} exceeds max fitted PCA dim {max_dim} (--pca-dims {pca_dims})")
        Xr = reduce_like_adapter(X, mean, components, K)
        for M in Ms:
            centroids = fit_pq(Xr, M, ncentroids, seed=seed)
            pq_path = out_dir / f"pqpca{K}_m{M}.npz"
            np.savez(pq_path, centroids=centroids)
            print(f"saved {pq_path}: centroids {centroids.shape}  ({M} bytes/patch)")
            pq_paths.append(str(pq_path))

    return {"pca": str(pca_path), "pq": pq_paths}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", action="append", required=True,
                    help="mv_*.npz cache dir (repeatable; concatenated like CorpusCache)")
    ap.add_argument("--fit-tag", required=True,
                    help="artifact dir name under <INDEX_DIR>/_r1_fits/ -- must encode the model "
                         "family, e.g. vidore19000s0-colembed, vidore2000s0-colnomic")
    ap.add_argument("--pca-dims", type=int, nargs="+", default=[512, 256, 128])
    ap.add_argument("--pq", nargs="+", action="extend", default=[],
                    help='"K:M1,M2" groups, e.g. --pq "256:128,64" "128:32"; the flag itself is '
                         "also repeatable (each occurrence extends the list)")
    ap.add_argument("--dataset", default=None, help="required with --pages-json to map doc_ids -> row positions")
    ap.add_argument("--pages-json", default=None,
                    help="ladder manifest (r1_build_ladder.py output); restricts the fit to one point's pages")
    ap.add_argument("--point", default=None, help="ladder size, e.g. '2000' (required with --pages-json)")
    ap.add_argument("--seed", default="s0")
    ap.add_argument("--sample", type=int, default=150_000, help="total real patch vectors sampled for the fit")
    ap.add_argument("--ncentroids", type=int, default=256,
                    help="PQ codebook size per sub-vector (256 in production; lower only for fast tests -- "
                         "MiniBatchKMeans needs more samples than clusters)")
    return ap


def main() -> None:
    a = build_parser().parse_args()

    if a.pages_json and not (a.dataset and a.point):
        raise SystemExit("--pages-json requires --dataset and --point")
    if (a.dataset or a.point) and not a.pages_json:
        raise SystemExit("--dataset/--point require --pages-json")

    from bench.mvcomp.cache_index import CorpusCache

    cache = CorpusCache([Path(c) for c in a.cache_dir])
    if a.pages_json:
        from bench.schema import load_corpus

        manifest = json.loads(Path(a.pages_json).read_text())
        corpus = load_corpus(a.dataset)
        page_indices = resolve_ladder_pages(manifest, a.point, a.seed, corpus)
    else:
        page_indices = list(range(cache.n_pages))
    print(f"cache n_pages={cache.n_pages}; fitting on {len(page_indices)} page(s) -> fit_tag={a.fit_tag}")

    pq_specs = [parse_pq_arg(s) for s in a.pq]
    out_dir = paths.INDEX_DIR / "_r1_fits" / a.fit_tag
    fit_all(
        cache=cache, page_indices=page_indices, out_dir=out_dir,
        pca_dims=a.pca_dims, pq_specs=pq_specs, sample=a.sample, ncentroids=a.ncentroids,
    )


if __name__ == "__main__":
    main()
