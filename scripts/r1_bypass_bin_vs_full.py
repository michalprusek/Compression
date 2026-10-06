"""Does a bypassed index score higher binarized than unbinarized? One-sided paired sign-flip
test per bypassed checkpoint on ViDoRe at 19k pages (H0: the binarized index is not better).
Run after the losses were seen, for the three that came out negative and for ColSmol; outside
the test family, uncorrected, no prediction filed. Needs the run directories.

    PYTHONPATH=src:scripts python scripts/r1_bypass_bin_vs_full.py   -> runs/r1_cert/bypass_bin_vs_full.json
"""
import json
import sys

import numpy as np

sys.path[:0] = ["scripts", "src"]
from r1_cert_tests import per_query  # noqa: E402

PRE = [("colmodernvbert-pre", "ColModernVBERT"), ("colsmol-500m-pre", "ColSmol"),
       ("colpali-v1.3-pre", "ColPali"), ("colnomic-multimodal-7b-pre", "ColNomic")]
N = 100_000


def main():
    rng = np.random.default_rng(0)
    out = {}
    for pre, name in PRE:
        b = per_query(f"*_{pre}_vidore_v3_image_r1_all_s0_bin")[1]
        f = per_query(f"*_{pre}_vidore_v3_image_r1_all_s0_full")[1]
        u = sorted(set(b) & set(f))
        d = np.array([b[x] - f[x] for x in u])
        obs = d.mean()
        hits = 0
        for _ in range(10):
            fl = rng.choice([-1.0, 1.0], size=(N // 10, len(d)))
            hits += int(((fl * d).mean(1) >= obs).sum())
        p = (hits + 1) / (N + 1)
        out[name] = {"gain_bin_over_full": float(obs), "p": p, "n": len(u)}
        print(name, "bin-full %+.4f p=%.2e n=%d" % (obs, p, len(u)))
    meta = {"test": "one-sided paired sign-flip, H0: binarized bypassed index is not better than "
                    "the unbinarized one; outside the test family; run 2026-10-06, no prediction filed",
            "n_perm": N}
    json.dump({"_meta": meta, "cells": out}, open("runs/r1_cert/bypass_bin_vs_full.json", "w"), indent=1)


if __name__ == "__main__":
    main()
