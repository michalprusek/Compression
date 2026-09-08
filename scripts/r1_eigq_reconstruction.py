#!/usr/bin/env python3
"""Why EigQ is not monotone in bits on one checkpoint: measure reconstruction, not retrieval.

4b-v2 is the only encoder of the ten with an EigQ ladder whose deficits RISE with bit depth
(EigQ-3 +0.0287, EigQ-2 +0.0087, EigQ-1 +0.0071), and the only one where plain 8x binarization
beats every EigQ level. Nine others are monotone the ordinary way. A retrieval deficit cannot
say whether that is the operator or the corpus, so this measures the operator alone: the mean
cosine between a token and its own reconstruction, using the SAME
`eigen_quantize_multivectors` the scored cells ran through and the SAME fitted basis on disk.

The hypothesis it tests. EigQ divides each eigencoordinate by its spectral scale sqrt(lambda_i)
and then quantizes with the Lloyd-Max grid for a UNIT GAUSSIAN. That assumption fails for a
coordinate that is nearly constant rather than centred: in an UNCENTERED eigenbasis the top
direction carries the residual stream's mean, so y_1 / sqrt(lambda_1) concentrates near 1.0 --
and 1.0 is exactly where the grids misbehave, because the nearest level is 0.798 at 1 bit,
1.510 at 2 bits and 0.756 at 3 bits. The reconstruction error of the dominant coordinate is
therefore NOT monotone in bit depth, and the more of the variance that one direction carries,
the more it drags the whole reconstruction with it.

So the prediction is a per-checkpoint one, and it is falsifiable: reconstruction cosine should
be non-monotone in bits exactly where the top-eigenvalue share is high, and monotone where it is
low. ColEmbed (share 0.874) has no EigQ cells in the battery but nearly 4b-v2's anisotropy, so
it is the out-of-sample test -- if the mechanism is real it must invert too, and if it does not,
4b-v2 is an n=1 oddity and this explanation is wrong.

Nothing here is scored, no published cell is touched, and no fit is written.

    python scripts/r1_eigq_reconstruction.py --model nemotron-colembed-v2-4b --model ...
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PAIR_N = 3000   # tokens in the Gram subsample; 3000 gives 4.5M pairs, plenty and cheap


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True, help="config name; repeatable")
    ap.add_argument("--dataset", default="vidore_v3")
    ap.add_argument("--point", default="all")
    ap.add_argument("--seed", default="s0")
    ap.add_argument("--pages", type=int, default=200)
    ap.add_argument("--sample-seed", type=int, default=7,
                    help="deliberately NOT the fit seed (0), so the pages are a fresh draw")
    ap.add_argument("--out", default="runs/r1_cert/eigq_reconstruction.json")
    a = ap.parse_args()

    import torch
    from bench import paths  # noqa: F401
    from bench.config import load_model_config
    from bench.mvcomp.cache_index import CorpusCache
    from bench.mvcomp.transforms import eigen_quantize_multivectors
    from bench.schema import load_corpus
    from r1_fit_resq import sample_tokens
    from r1_grid import _resolve_subset, resolve_cache_sources

    corpus = load_corpus(a.dataset)
    rows = []
    for cfg in a.model:
        model_name = load_model_config(cfg).name
        basis = paths.INDEX_DIR / a.dataset / model_name / "_r1_fits" / "ss_basis.npz"
        if not basis.exists():
            print(f"!! {model_name}: no ss_basis.npz, skipped", file=sys.stderr)
            continue
        z = np.load(basis)
        comp = torch.from_numpy(z["components"].astype(np.float32))
        eig = torch.from_numpy(z["eigenvalues"].astype(np.float32))

        cache = CorpusCache(resolve_cache_sources(None, a.dataset, model_name, corpus))
        page_indices, _d, _q = _resolve_subset(a.point, a.seed, a.dataset, corpus)
        x = sample_tokens(cache, page_indices, a.pages, a.sample_seed)
        t = torch.from_numpy(np.asarray(x, dtype=np.float32))
        # The operator's own precondition: it renormalizes on decode, so compare directions.
        t = t / t.norm(dim=-1, keepdim=True).clamp_min(1e-12)

        share = float(eig.max() / eig.sum())
        # The whitened dominant coordinate, which the grids are supposed to fit.
        y1 = ((t @ comp) / eig.clamp_min(1e-12).sqrt())[:, int(eig.argmax())]
        rec = {"model": model_name, "tokens": int(t.shape[0]), "d": int(t.shape[1]),
               "top1_share": share,
               "whitened_top_coord": {"mean": float(y1.mean()), "std": float(y1.std()),
                                      "abs_mean": float(y1.abs().mean())},
               "cosine": {}}
        # Chunked: the transform materializes |y - grid| at [tokens, d, 2**bits], which for
        # 150k tokens at 4096 dims and 8 levels is 20 GB. Chunking changes no arithmetic --
        # every token is quantized independently -- it only bounds that intermediate.
        for bits in (1, 2, 3):
            tot, n = 0.0, 0
            for i in range(0, t.shape[0], 4096):
                blk = t[i:i + 4096]
                q = eigen_quantize_multivectors(blk, comp, eig, bits=bits)
                tot += float((q * blk).sum(-1).sum()); n += blk.shape[0]
            rec["cosine"][bits] = tot / n
        # Self-cosine is not what MaxSim reads. MaxSim ranks pages by dot products BETWEEN
        # different tokens, so what matters is whether the relative geometry survives, not
        # whether each token lands near itself. On a checkpoint where one direction carries
        # most of the variance, every token is nearly parallel to every other, self-cosine is
        # dominated by that shared component, and a reconstruction can preserve it while
        # destroying the small residual that actually discriminates pages. So measure the
        # pairwise structure too, on a fixed subsample so the Gram matrix stays small.
        sub = t[:PAIR_N]
        g0 = sub @ sub.T
        iu = torch.triu_indices(sub.shape[0], sub.shape[0], offset=1)
        v0 = g0[iu[0], iu[1]]
        rec["pairwise_pearson"], rec["pairwise_spearman"] = {}, {}
        for bits in (1, 2, 3):
            qs = eigen_quantize_multivectors(sub, comp, eig, bits=bits)
            v1 = (qs @ qs.T)[iu[0], iu[1]]
            rec["pairwise_pearson"][bits] = float(torch.corrcoef(torch.stack([v0, v1]))[0, 1])
            r0 = v0.argsort().argsort().float(); r1 = v1.argsort().argsort().float()
            rec["pairwise_spearman"][bits] = float(torch.corrcoef(torch.stack([r0, r1]))[0, 1])
        c = rec["cosine"]
        rec["monotone_in_bits"] = c[1] <= c[2] <= c[3]
        pp = rec["pairwise_pearson"]
        rec["pairwise_monotone_in_bits"] = pp[1] <= pp[2] <= pp[3]
        rows.append(rec)
        print(f"{model_name:32s} share={share:.3f}  |y1|={rec['whitened_top_coord']['abs_mean']:.3f}"
              f"  cos: 1b={c[1]:.4f} 2b={c[2]:.4f} 3b={c[3]:.4f}"
              f"  {'mono' if rec['monotone_in_bits'] else 'NON-MONO'}")
        pp = rec["pairwise_pearson"]
        print(f"{'':32s} {'':13s} pairwise r: 1b={pp[1]:.4f} 2b={pp[2]:.4f} 3b={pp[3]:.4f}"
              f"  {'mono' if rec['pairwise_monotone_in_bits'] else 'NON-MONOTONE'}")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(
        {"_meta": {"dataset": a.dataset, "point": a.point, "pages": a.pages,
                   "sample_seed": a.sample_seed,
                   "note": "reconstruction only; no retrieval scored, no fit written"},
         "rows": rows}, indent=1))
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
