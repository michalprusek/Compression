"""Same-backbone pairs on MMDocIR: Tomoro-8B against ColEmbed and Tomoro-4B against ColEmbed-4B,
as P1-P4 of paired_differences.json (mean over shared queries of d_A - d_B, d = full - bin at 8x;
two-sided sign-flip test). Run 2026-10-06, after the Tomoro MMDocIR cells were filled; no
prediction filed. Reads the per-query exports shipped in runs/r1_cert/.

    python scripts/r1_paired_mmdocir.py   -> runs/r1_cert/paired_differences_mmdocir.json
"""
import json

import numpy as np
import pandas as pd

PQ, PF = "runs/r1_cert/per_query/", "runs/r1_cert/per_query_fill/"
PAIRS = [("Tomoro-8B", "ColEmbed", PF + "tomoro-colqwen3-8b-mmdocir__bin.csv.gz", PQ + "ce-mmdocir__bin.csv.gz"),
         ("Tomoro-4B", "ColEmbed-4B", PF + "tomoro-colqwen3-4b-mmdocir__bin.csv.gz", PQ + "c4b-mmdocir__bin.csv.gz")]
N = 100_000


def losses(path):
    d = pd.read_csv(path)
    q = [c for c in d.columns if "uid" in c or "query" in c][0]
    f = [c for c in d.columns if "full" in c][0]
    m = [c for c in d.columns if "comp" in c or "method" in c or "bin" in c][0]
    return dict(zip(d[q], d[f] - d[m]))


def main():
    rng = np.random.default_rng(0)
    out = {}
    for a, b, fa, fb in PAIRS:
        A, B = losses(fa), losses(fb)
        u = sorted(set(A) & set(B))
        d = np.array([A[x] - B[x] for x in u])
        obs = d.mean()
        hits = 0
        for _ in range(10):
            fl = rng.choice([-1.0, 1.0], size=(N // 10, len(d)))
            hits += int((np.abs((fl * d).mean(1)) >= abs(obs)).sum())
        se = d.std(ddof=1) / np.sqrt(len(d))
        out[f"{a} vs {b}"] = {"n": len(u), "mean_diff": float(obs),
                              "ci95": [float(obs - 1.96 * se), float(obs + 1.96 * se)], "hits": hits,
                              "n_perm": N, "p_two_sided": (hits + 1) / (N + 1), "A": a, "B": b, "corpus": "mmdocir"}
        print(a, b, "n", len(u), "diff %.4f p=%.3g" % (obs, (hits + 1) / (N + 1)))
    meta = {"note": "same-backbone pairs on MMDocIR, as P1-P4 of paired_differences.json; run 2026-10-06 "
                    "after the MMDocIR cells of the Tomoro checkpoints were filled, no prediction filed",
            "n_perm": N, "seed": 0}
    json.dump({"_meta": meta, "pairs": out}, open("runs/r1_cert/paired_differences_mmdocir.json", "w"), indent=1)


if __name__ == "__main__":
    main()
