"""Do the standard spectral measures order the six truncation widths the same as k90?

If they do, the paper should cite them and say so -- "a standard tool works" is a stronger
claim than a bespoke one. If they do not, the paper needs to say why its variant is the right
one. Either way the reviewer's point that k90 is effective rank under another name has to be
met with numbers.
"""
import sys, json, numpy as np
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from pathlib import Path
from bench.mvcomp.cache_index import CorpusCache

C = Path("data/index/vidore_v3/nemotron-colembed-v2-8b/image")
dirs = sorted(C.glob("mv_subset_*"))
cache = CorpusCache(dirs)
rng = np.random.default_rng(0)
idx = sorted(rng.choice(cache.n_pages, size=min(200, cache.n_pages), replace=False).tolist())
X = np.concatenate([np.asarray(p, dtype=np.float32).reshape(-1, np.asarray(p).shape[-1])
                    for _, p in cache.iter_pages(idx, device="cpu")], axis=0)
print(f"tokens {X.shape}\n")

def measures(Y):
    d = Y.shape[1]
    M = (Y.T @ Y) / Y.shape[0]
    ev = np.clip(np.linalg.eigvalsh(M)[::-1], 0.0, None)
    tail = ev[1:]                                  # top direction dropped, as the paper does
    p = tail / tail.sum()
    k90 = int(np.searchsorted(np.cumsum(p), 0.90) + 1)
    H = -(p[p > 0] * np.log(p[p > 0])).sum()
    return dict(
        d=d,
        usable_width=100.0 * k90 / (d - 1),                    # the paper's descriptor
        effective_rank=float(np.exp(H)),                       # Roy & Vetterli
        eff_rank_frac=100.0 * float(np.exp(H)) / (d - 1),
        participation=float(tail.sum() ** 2 / (tail ** 2).sum()),   # participation ratio
        part_frac=100.0 * float(tail.sum() ** 2 / (tail ** 2).sum()) / (d - 1),
        stable_rank=float(tail.sum() / tail.max()),
    )

out = {}
for w in (4096, 2048, 1024, 512, 256, 128):
    Y = X[:, :w]
    Y = Y / np.maximum(np.linalg.norm(Y, axis=-1, keepdims=True), 1e-9)
    out[w] = measures(Y)
    m = out[w]
    print(f"  d={w:5d}  usable {m['usable_width']:5.1f}%   effRank {m['effective_rank']:8.1f} "
          f"({m['eff_rank_frac']:5.1f}%)   partRatio {m['participation']:8.1f} ({m['part_frac']:5.1f}%)"
          f"   stableRank {m['stable_rank']:7.1f}")
Path("/tmp/specmeas.json").write_text(json.dumps(out, indent=1))
