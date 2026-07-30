"""Fit Product-Quantization codebooks on ColEmbed v2 doc patch vectors (sklearn k-means).

Splits the 4096-d patch into M sub-vectors and k-means-quantizes each to 256 centroids
(8 bits) -> M bytes/patch. Saves one codebook npz per M (key 'centroids' [M,256,dsub]),
consumed by bench.adapters.nemotron_colembed.pq_reconstruct. CPU.

    .venv/bin/python scripts/colembed_pq_fit.py \
        --cache-dir data/index/vidore_v3/nemotron-colembed-v2-8b/image/mv_pooled_all \
        --out-prefix data/index/vidore_v3/_pca/pq --M 64 128 256
"""

import argparse
import glob

import numpy as np
from sklearn.cluster import MiniBatchKMeans


def load_real_patches(cache_dir: str, per_chunk_sample: int, rng) -> np.ndarray:
    rows = []
    for f in sorted(glob.glob(f"{cache_dir}/mv_*.npz")):
        z = np.load(f)
        x = (z["q"].astype(np.float32) * z["scale"].astype(np.float32)).reshape(-1, z["q"].shape[-1])
        x = x[np.linalg.norm(x, axis=1) > 1e-6]
        if per_chunk_sample and len(x) > per_chunk_sample:
            x = x[rng.choice(len(x), per_chunk_sample, replace=False)]
        rows.append(x)
    return np.concatenate(rows, 0)


def _reduce_like_adapter(X: np.ndarray, pca_path: str, k: int) -> np.ndarray:
    """Replicate adapter project_multivectors: center, project to k dims, L2-renorm.
    PQ codebooks must be fit in the SAME space the adapter feeds to pq_reconstruct."""
    z = np.load(pca_path)
    Xr = (X - z["mean"]) @ z["components"][:, :k]
    return Xr / np.clip(np.linalg.norm(Xr, axis=1, keepdims=True), 1e-12, None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--M", type=int, nargs="+", default=[64, 128, 256])
    ap.add_argument("--ncentroids", type=int, default=256)
    ap.add_argument("--sample", type=int, default=24000, help="real patches kept per chunk (~120k total)")
    ap.add_argument("--pca-path", default=None, help="reduce patches with this PCA basis before PQ (PQ-on-PCA)")
    ap.add_argument("--pca-dim", type=int, default=0, help="target dim K for --pca-path")
    a = ap.parse_args()

    X = load_real_patches(a.cache_dir, a.sample, np.random.default_rng(0))
    if a.pca_path:
        X = _reduce_like_adapter(X, a.pca_path, a.pca_dim)
        print(f"reduced to {X.shape[1]}-d via {a.pca_path}")
    D = X.shape[1]
    print(f"PQ fit on {X.shape}")
    for M in a.M:
        assert D % M == 0, f"D={D} not divisible by M={M}"
        dsub = D // M
        centroids = np.zeros((M, a.ncentroids, dsub), dtype=np.float32)
        for m in range(M):
            sub = X[:, m * dsub : (m + 1) * dsub]
            km = MiniBatchKMeans(n_clusters=a.ncentroids, n_init=3, batch_size=10000, max_iter=100, random_state=0)
            centroids[m] = km.fit(sub).cluster_centers_
        out = f"{a.out_prefix}_m{M}.npz"
        np.savez(out, centroids=centroids)
        print(f"saved {out}: centroids {centroids.shape}  ({M} bytes/patch)")


if __name__ == "__main__":
    main()
