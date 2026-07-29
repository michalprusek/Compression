"""Public Matryoshka-truncation spectrum ladder for ColEmbed.

Why this exists. `scripts/r1_spectrum.py` measures each checkpoint's uncentered token
eigenspectrum and reports the usable-width fraction (`no_top1.k90 / (d-1)`) that the
compression claim's mechanism rests on. Its prefix-truncation rows -- ColEmbed at d = 100, 128,
200, 256, 512 -- were computed on a proprietary corpus that has since been removed from the
paper and deleted from disk, so the ladder cannot be reproduced or cited any more.

Recomputing it does NOT need those caches, or a GPU, or new embeddings. Prefix truncation is
a slice: ColEmbed-d128 is the first 128 coordinates of the same 4096-d token, L2-renormalised
(see configs/models/nemotron-colembed-v2-8b-d128.yaml, "naive Matryoshka prefix-truncation").
So one pass over the PUBLIC ColEmbed cache yields every rung of the ladder at once, by slicing
in memory. That is what this script does.

The descriptor deliberately excludes the top eigendirection. These are uncentered moments of
L2-normalised tokens, so a shared mean direction dominates lambda_1 and would otherwise swamp
the comparison between widths; excluding it is what makes the fraction comparable across d.

    PYTHONPATH=src:scripts .venv/bin/python scripts/r1_trunc_spectrum.py \
        --model nemotron-colembed-v2-8b --dataset vidore_v3 --fit-pages 200

Writes runs/r1_cert/spectrum_trunc.json: one record per (model, dataset, width) with k90/k95,
the no-top1 variants, the usable fraction, and the effective-rank descriptors.
"""

import argparse
import json

import numpy as np


def descriptors(evals: np.ndarray) -> dict:
    """Effective-rank descriptors of an eigenvalue spectrum, largest first."""
    ev = np.sort(np.asarray(evals, dtype=np.float64))[::-1]
    ev = ev[ev > 0]
    if ev.size == 0:
        return {}
    tot = ev.sum()
    p = ev / tot
    cum = np.cumsum(p)
    return {
        "stable_rank": float(tot / ev[0]),
        "participation_ratio": float(tot**2 / (ev**2).sum()),
        "entropy_rank": float(np.exp(-(p * np.log(p)).sum())),
        "k90": int(np.searchsorted(cum, 0.90) + 1),
        "k95": int(np.searchsorted(cum, 0.95) + 1),
        "lambda_top1_share": float(p[0]),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", default="nemotron-colembed-v2-8b")
    ap.add_argument("--dataset", default="vidore_v3")
    ap.add_argument("--widths", default="100,128,200,256,512,1024,2048,4096")
    ap.add_argument("--fit-pages", type=int, default=200)
    ap.add_argument("--fit-seed", type=int, default=0)
    ap.add_argument("--out", default="runs/r1_cert/spectrum_trunc.json")
    a = ap.parse_args()

    import torch

    from bench import paths
    from bench.config import load_model_config
    from bench.mvcomp.cache_index import CorpusCache

    cfg = load_model_config(a.model)
    base = paths.INDEX_DIR / a.dataset / cfg.name / "image"
    pooled = base / "mv_pooled_all"
    # ColEmbed's ViDoRe cache is per-subset (mv_subset_*) with no mv_pooled_all -- the layout
    # that has broken every previous attempt to use it. CorpusCache takes a list of sources.
    sources = [pooled] if pooled.is_dir() else sorted(p for p in base.glob("mv_subset_*") if p.is_dir())
    if not sources:
        raise SystemExit(f"no cache under {base}")
    cache = CorpusCache(sources)
    print(f"{cfg.name}/{a.dataset}: {len(sources)} cache source(s), {cache.n_pages} pages")

    rng = np.random.default_rng(a.fit_seed)
    idx = sorted(rng.choice(cache.n_pages, size=min(a.fit_pages, cache.n_pages), replace=False).tolist())
    toks = torch.cat([p for _, p in cache.iter_pages(idx, device="cpu")]).float()
    n_tok, d_native = toks.shape
    print(f"fit set: {len(idx)} pages, {n_tok} tokens, native d={d_native}")

    widths = [w for w in (int(x) for x in a.widths.split(",")) if w <= d_native]
    out = {}
    for w in widths:
        # prefix-truncate, then L2-renormalise: exactly what embedding_dim=<w> produces.
        t = toks[:, :w]
        t = t / t.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        m = (t.T @ t).numpy().astype(np.float64) / n_tok
        ev = np.linalg.eigvalsh(m)[::-1]
        full = descriptors(ev)
        no_top1 = descriptors(ev[1:])
        rec = {
            "d_nominal": w, "n_tokens": int(n_tok), "n_pages": len(idx),
            "tokens_per_page": float(n_tok / len(idx)),
            **full,
            "no_top1": no_top1,
            # the predictor the compression mechanism is stated in
            "usable_width_fraction": float(no_top1["k90"] / (w - 1)) if w > 1 else None,
        }
        out[f"{cfg.name}-d{w}/{a.dataset}" if w != d_native else f"{cfg.name}/{a.dataset}"] = rec
        print(f"  d={w:>5}  k90={full['k90']:>5}  no_top1.k90={no_top1['k90']:>5}  "
              f"usable={rec['usable_width_fraction']*100:5.1f}%  stable_rank={full['stable_rank']:.2f}")

    p = paths.REPO_ROOT / a.out
    p.parent.mkdir(parents=True, exist_ok=True)
    prev = json.loads(p.read_text()) if p.exists() else {}
    prev.update(out)
    p.write_text(json.dumps(prev, indent=2))
    print(f"wrote {len(out)} record(s) -> {a.out}")


if __name__ == "__main__":
    main()
