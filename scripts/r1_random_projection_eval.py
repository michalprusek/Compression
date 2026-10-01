"""Evaluate the random-projection control exactly as PREREGISTRATION_random_projection.md fixes.

Per width k: binarization-only deficit per query, rp{k}s{s} minus bin-rp{k}s{s}, averaged over
the three seeds per query; compared (paired, per query) with PCA-k's binarization-only deficit
(pcacurve runs; pca320 from this run's `rproj` tag), one-sided sign-flip test of
H0: random deficit - PCA deficit <= 0, p = (hits+1)/(B+1), Bonferroni over k in {128,320,512}.
Also each bin-rp against its own rp at delta = 0.01 (reported, outside the family).

    PYTHONPATH=src:scripts BENCH_CERT_NPERM=100000 .venv/bin/python \
        scripts/r1_random_projection_eval.py   -> runs/r1_cert/random_projection.json
"""
import json
import os
from pathlib import Path

import numpy as np

from r1_cert_tests import noninferiority, per_query, perm_p, signflip_hits

M = "nemotron-colembed-v2-8b"
BASE = f"*_{M}_vidore_v3_image_r1_all_s0_"
KS = (128, 320, 512)
SEEDS = (0, 1, 2)
HEAD_RANGE = (0.011, 0.038)          # shipped 128-d heads, Table 2 ViDoRe
REF = {"prefix128": 0.047, "tomoro4b_320": 0.0069, "tomoro8b_320": 0.0085}
OUT = Path("runs/r1_cert/random_projection.json")


def pq(method, suffix):
    return per_query(f"{BASE}{method}_{suffix}")[1]


def deficit(full, binned):
    cm = sorted(set(full) & set(binned))
    return {u: full[u] - binned[u] for u in cm}


def main():
    B = int(os.environ.get("BENCH_CERT_NPERM", 100_000))
    out = {"_meta": {"prereg": "runs/r1_cert/PREREGISTRATION_random_projection.md",
                     "n_perm": B, "family": "random-vs-PCA, k in {128,320,512}, Bonferroni 0.05/3",
                     "deficit": "binarization-only: rp minus bin-rp, per query, seed mean"},
           "reference": {**REF, "shipped_128d_heads_range": HEAD_RANGE}}
    for k in KS:
        per_seed, seed_defs = {}, []
        for s in SEEDS:
            full, binned = pq(f"rp{k}s{s}", "rproj"), pq(f"bin-rp{k}s{s}", "rproj")
            d = deficit(full, binned)
            seed_defs.append(d)
            ni = noninferiority(full, binned, margin=0.01, n_perm=B)
            per_seed[f"s{s}"] = {"mean_deficit": float(np.mean(list(d.values()))),
                                 "full_ndcg": float(np.mean(list(full.values()))),
                                 "noninferiority": ni}
        common = sorted(set.intersection(*(set(d) for d in seed_defs)))
        rnd = {u: float(np.mean([d[u] for d in seed_defs])) for u in common}
        suffix = "rproj" if k == 320 else "pcacurve"
        pca = deficit(pq(f"pca{k}", suffix), pq(f"bin-pca{k}", suffix))
        cm = sorted(set(rnd) & set(pca))
        diff = np.array([rnd[u] - pca[u] for u in cm])
        # H1: random loses more than PCA. signflip_hits counts sign patterns whose mean is <= the
        # observed mean of the (negated) differences, i.e. P(flipped mean of diff >= observed).
        hits = signflip_hits(-diff, 0.0, B)
        p = perm_p(hits, B)
        m = float(np.mean(list(rnd.values())))
        spread = [v["mean_deficit"] for v in per_seed.values()]
        out[f"k{k}"] = {
            "random_seed_mean_deficit": m, "random_seed_min": min(spread),
            "random_seed_max": max(spread), "per_seed": per_seed,
            "pca_deficit": float(np.mean(list(pca.values()))), "pca_source": suffix,
            "random_minus_pca": float(diff.mean()), "n": len(cm), "hits": hits, "p": p,
            "random_worse_than_pca_corrected": bool(p <= 0.05 / len(KS)),
            "inside_shipped_head_range": bool(HEAD_RANGE[0] <= m <= HEAD_RANGE[1]),
            "position_vs_head_range": ("below" if m < HEAD_RANGE[0] else
                                       "above" if m > HEAD_RANGE[1] else "inside"),
        }
        print(f"k={k}: random {m:.4f} [{min(spread):.4f},{max(spread):.4f}]  PCA {out[f'k{k}']['pca_deficit']:.4f}"
              f"  diff {diff.mean():+.4f} p={p:.2e}  vs heads: {out[f'k{k}']['position_vs_head_range']}")
    OUT.write_text(json.dumps(out, indent=1))
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
