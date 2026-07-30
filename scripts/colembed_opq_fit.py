"""Fit OPQ (Optimized Product Quantization) on ColEmbed v2 doc patch vectors via faiss.

OPQ learns an orthogonal rotation A: R^D -> R^{d2} that balances/decorrelates the PQ
subspaces, minimizing quantization distortion, then PQ-quantizes the rotated vectors.
We export it to the adapter's existing path: the rotation is a symmetric projection
(applied to query AND doc via project_multivectors with components = A^T, mean = 0),
and the codebooks drive pq_reconstruct on the doc side. Because the adapter L2-renorms
after projection, the PQ codebooks are (re)fit on the *renormalized* rotated vectors.

    .venv/bin/python scripts/colembed_opq_fit.py \
        --cache-dir data/index/vidore_v3/nemotron-colembed-v2-8b/image/mv_pooled_all \
        --d2 256 --M 64 --out-prefix data/index/vidore_v3/_pca/opq
"""

import argparse

import faiss
import numpy as np

from colembed_pq_fit import load_real_patches


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--d2", type=int, required=True, help="OPQ output dim (rotated/reduced)")
    ap.add_argument("--M", type=int, required=True, help="PQ subquantizers -> M bytes/patch")
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--sample", type=int, default=24000)
    a = ap.parse_args()

    X = np.ascontiguousarray(load_real_patches(a.cache_dir, a.sample, np.random.default_rng(0)), dtype=np.float32)
    D = X.shape[1]
    print(f"OPQ fit on {X.shape}: D={D} -> d2={a.d2}, M={a.M} ({a.M} bytes/patch)")

    opq = faiss.OPQMatrix(D, a.M, a.d2)
    opq.niter = 15  # bound the rotation iterations (each does a D x D eigen-solve)
    opq.verbose = True
    opq.train(X)
    Xr = opq.apply(X)  # [N, d2] rotated + reduced
    Xr /= np.clip(np.linalg.norm(Xr, axis=1, keepdims=True), 1e-12, None)  # match adapter renorm

    pq = faiss.ProductQuantizer(a.d2, a.M, 8)
    pq.train(np.ascontiguousarray(Xr))
    dsub = a.d2 // a.M
    centroids = faiss.vector_to_array(pq.centroids).reshape(a.M, 256, dsub)
    A = faiss.vector_to_array(opq.A).reshape(a.d2, D)  # y = A x

    from pathlib import Path

    Path(a.out_prefix).parent.mkdir(parents=True, exist_ok=True)
    np.savez(f"{a.out_prefix}_rot.npz", mean=np.zeros(D, dtype=np.float32), components=A.T.astype(np.float32))
    np.savez(f"{a.out_prefix}_cb.npz", centroids=centroids.astype(np.float32))
    print(f"saved {a.out_prefix}_rot.npz (A^T {A.T.shape}) + {a.out_prefix}_cb.npz (centroids {centroids.shape})")


if __name__ == "__main__":
    main()
