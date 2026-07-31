"""Measure an encoder's USABLE WIDTH from a cached index, and record it as an artifact.

Usable width is the paper's checkpoint-intrinsic descriptor: the fraction of nominal token
dimensions an encoder actually spends. Eigendecompose the UNCENTERED token second moment, drop
the top eigendirection, and report k90/(d-1), where k90 is how many of the remaining directions
carry 90% of the remaining energy.

Two choices are load-bearing and neither is cosmetic. **Uncentered**, because the tokens are
L2-normalised and therefore share a common direction that carries scoring signal -- centring
discards it and costs up to ten nDCG points. **Top direction dropped**, because that shared mean
dominates lambda_1 and would otherwise swamp any comparison between encoders of different width;
excluding it makes 128-d and 4096-d encoders comparable to each other, though not to zero.

This existed as an ad-hoc script during development and was called by _c13/_c17 without being
committed, which left the "Usable width" column of the dose-response table with no reproducible
provenance in the repository. Hence a real script, with an artifact.

    PYTHONPATH=src:scripts python scripts/r1_usable_width.py \
        --cache-dir data/index/vidore_v3/<model>/image/mv_subset_finance_fr \
        --cache-dir data/index/vidore_v3/<model>/image/mv_subset_finance_en ... \
        --label <model> --out runs/r1_cert/usable_width.json

Pass EVERY subset dir of a per-subset cache: sampling one subset gives a different answer
(measured: 77.2% from finance_fr alone against 78.7% across all eight at width 128).
"""
import argparse
import json
from pathlib import Path

import numpy as np


def usable_width(X: np.ndarray) -> dict:
    """Spectral descriptors of one token matrix [n_tokens, d]."""
    d = X.shape[1]
    M = (X.T @ X) / X.shape[0]
    ev = np.clip(np.linalg.eigvalsh(M)[::-1], 0.0, None)

    def k_at(vals, frac):
        return int(np.searchsorted(np.cumsum(vals) / vals.sum(), frac) + 1)

    no_top1 = ev[1:]
    k90 = k_at(no_top1, 0.90)
    return {
        "d_nominal": d,
        "n_tokens": int(X.shape[0]),
        "k90_all_directions": k_at(ev, 0.90),
        "k90_no_top1": k90,
        "usable_width_pct": round(100.0 * k90 / (d - 1), 1),
        "lambda_top1_share": float(ev[0] / ev.sum()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", action="append", required=True,
                    help="repeatable; pass every subset dir of a per-subset cache")
    ap.add_argument("--label", required=True, help="key under which to record the result")
    ap.add_argument("--n-pages", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/r1_cert/usable_width.json")
    # Measuring a PCA-reduced representation needs the transform applied first, because usable
    # width is a property of the vectors a recipe actually stores. Doing it analytically from the
    # eigenvalue spectrum is close but wrong: PCA-k re-normalises AFTER projecting, which changes
    # the second moment (192 dimensions: 72.8% analytic against the measured value).
    ap.add_argument("--pca-path", default=None,
                    help="npz with 'mean' and 'components'; measure the PCA-reduced vectors")
    ap.add_argument("--pca-dims", type=int, default=None, help="keep this many components")
    a = ap.parse_args()

    from bench.mvcomp.cache_index import CorpusCache

    cache = CorpusCache([Path(c) for c in a.cache_dir])
    rng = np.random.default_rng(a.seed)
    n = min(a.n_pages, cache.n_pages)
    idx = sorted(rng.choice(cache.n_pages, size=n, replace=False).tolist())
    X = np.concatenate(
        [np.asarray(p, dtype=np.float32).reshape(-1, np.asarray(p).shape[-1])
         for _, p in cache.iter_pages(idx, device="cpu")], axis=0)

    pca_meta = {}
    if a.pca_path:
        if not a.pca_dims:
            raise SystemExit("--pca-path needs --pca-dims")
        z = np.load(a.pca_path)
        mean, comps = z["mean"].astype(np.float32), z["components"].astype(np.float32)
        if comps.shape[0] != X.shape[1]:          # stored [k, D]; we need [D, k]
            comps = comps.T
        comps = comps[:, :a.pca_dims]
        X = (X - mean) @ comps
        X /= np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-9)
        pca_meta = {"pca_path": a.pca_path, "pca_dims": a.pca_dims}

    rec = usable_width(X)
    rec.update({"label": a.label, "n_pages_fit": n, "seed": a.seed,
                "cache_pages": int(cache.n_pages), "sources": list(a.cache_dir), **pca_meta})
    print(f"{a.label}: d={rec['d_nominal']} k90(no top1)={rec['k90_no_top1']} "
          f"usable={rec['usable_width_pct']}%  ({rec['n_tokens']} tokens from {n} pages)")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    all_recs = json.loads(out.read_text()) if out.exists() else {}
    all_recs[a.label] = rec
    out.write_text(json.dumps(all_recs, indent=1, sort_keys=True))
    print(f"-> {out} ({len(all_recs)} label(s))")


if __name__ == "__main__":
    main()
