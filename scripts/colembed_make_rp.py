"""Generate a data-independent random-projection basis for ColEmbed patch vectors.

Johnson-Lindenstrauss: a random linear map approximately preserves inner products
(hence MaxSim/cosine after renorm), with NO data and NO fit. Saved as the same
{mean, components} format as the PCA bases so bench.adapters.nemotron_colembed.
project_multivectors applies it unchanged (mean = 0).

    .venv/bin/python scripts/colembed_make_rp.py --method gaussian --dim 4096 --max-dim 512 \
        --out data/index/vidore_v3/_pca/rp.npz
    .venv/bin/python scripts/colembed_make_rp.py --method sparse   --dim 4096 --max-dim 512 \
        --out data/index/vidore_v3/_pca/srp.npz
"""

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["gaussian", "sparse"], required=True)
    ap.add_argument("--dim", type=int, default=4096, help="input per-patch dim D")
    ap.add_argument("--max-dim", type=int, default=512, help="max projected dim K (sliced per config)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    D, K = a.dim, a.max_dim
    if a.method == "gaussian":
        # entries ~ N(0, 1/K): E[<Rx,Ry>] = <x,y> (scale is irrelevant after per-patch renorm)
        R = rng.standard_normal((D, K)).astype(np.float32) / np.sqrt(K)
    else:
        # Achlioptas sparse RP: +/-sqrt(3) w.p. 1/6 each, 0 w.p. 2/3 (1/3 density)
        choice = rng.choice(3, size=(D, K), p=[1 / 6, 2 / 3, 1 / 6])
        R = ((choice == 0).astype(np.float32) - (choice == 2).astype(np.float32)) * np.sqrt(3.0 / K)
        R = R.astype(np.float32)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, mean=np.zeros(D, dtype=np.float32), components=R)
    nnz = float((R != 0).mean())
    print(f"saved {a.out}: {a.method} RP components {R.shape}, density={nnz:.3f}")


if __name__ == "__main__":
    main()
