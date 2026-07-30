"""Fit an unsupervised PCA projection on ColEmbed v2's cached 4096-d patch vectors.

ColEmbed v2 is NOT Matryoshka-trained (paper: dim reduction is a *learned* linear
projection, not in the public weights), so prefix-truncation degrades. PCA fits the
top-variance axes on the corpus's own patch vectors (no labels) — the best
unsupervised reducer. We fit once up to --max-dim and slice to 128/256/512 at apply
time (bench.adapters.nemotron_colembed.project_multivectors).

Source = the 4096-d int8 doc cache from the full ColEmbed run. Runs on CPU.

    .venv/bin/python scripts/colembed_pca_fit.py \
        --cache-dir data/index/vidore_v3/nemotron-colembed-v2-8b/image/mv_pooled_all \
        --out data/index/vidore_v3/_pca/pca.npz --max-dim 512
"""

import argparse
import glob

import numpy as np
import torch


def load_real_patches(cache_dir: str, per_chunk_sample: int, rng) -> np.ndarray:
    """Dequantize every cached chunk and keep only real (non-padding) patch vectors."""
    rows = []
    files = sorted(glob.glob(f"{cache_dir}/mv_*.npz"))
    if not files:
        raise FileNotFoundError(f"no mv_*.npz under {cache_dir}")
    for f in files:
        z = np.load(f)
        x = (z["q"].astype(np.float32) * z["scale"].astype(np.float32)).reshape(-1, z["q"].shape[-1])
        x = x[np.linalg.norm(x, axis=1) > 1e-6]  # drop zero/padding rows
        if per_chunk_sample and len(x) > per_chunk_sample:
            x = x[rng.choice(len(x), per_chunk_sample, replace=False)]
        rows.append(x)
    return np.concatenate(rows, 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-dim", type=int, default=512)
    ap.add_argument("--sample", type=int, default=60000, help="real patch vectors kept per chunk")
    ap.add_argument("--extra-npz", default=None, help="npz with a 'patches' [N,D] array to add (e.g. query patches -> union fit)")
    ap.add_argument("--no-center", action="store_true", help="uncentered PCA: SVD of raw vectors, no mean subtraction")
    ap.add_argument("--whiten", action="store_true", help="PCA whitening: scale each component by 1/singular_value")
    a = ap.parse_args()

    rng = np.random.default_rng(0)
    X = load_real_patches(a.cache_dir, a.sample, rng)
    if a.extra_npz:
        e = np.load(a.extra_npz)["patches"].astype(np.float32)
        e = e[np.linalg.norm(e, axis=1) > 1e-6]
        X = np.concatenate([X, e], 0)
        print(f"added {e.shape} extra patches (union fit)")
    X = torch.from_numpy(X)
    print(f"fitting {'uncentered ' if a.no_center else ''}PCA on {tuple(X.shape)} patch vectors")
    if a.no_center:
        mean = torch.zeros(X.shape[1])
        _, S, V = torch.svd_lowrank(X, q=a.max_dim, niter=6)
        denom = float((X**2).sum())
    else:
        mean = X.mean(0)
        Xc = X - mean
        _, S, V = torch.svd_lowrank(Xc, q=a.max_dim, niter=6)  # V: [D, max_dim]
        denom = float((Xc**2).sum())
    evr = torch.cumsum(S**2, 0) / denom
    for k in (128, 256, 512):
        if k <= a.max_dim:
            print(f"  cumulative explained variance @ {k}d: {float(evr[k - 1]):.3f}")

    comps = V[:, : a.max_dim].contiguous()
    if a.whiten:
        comps = comps / S[: a.max_dim].clamp_min(1e-6)  # [D,K] / [K]: divide each column by its singular value
        print("  whitened: components scaled by 1/singular_value")

    out = a.out
    from pathlib import Path

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, mean=mean.numpy(), components=comps.numpy())
    print(f"saved {out}: mean{tuple(mean.shape)} components{tuple(comps.shape)}")


if __name__ == "__main__":
    main()
