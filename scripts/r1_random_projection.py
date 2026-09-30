"""Random-projection bottleneck control (PREREGISTRATION_random_projection.md).

A Haar-random orthonormal basis Q in R^{D x kmax} per seed is written in the SAME npz format as
a fitted PCA basis ({mean: zeros(D), components: Q}), so rp{k}s{seed} runs through exactly the
PCA-k code path (project_multivectors with zero mean, L2-renormalise, applied to documents AND
queries with the same matrix) and bin-rp{k}s{seed} adds the pipeline's `bin` operator. Nothing is
fitted: the basis depends on the seed and D only.

    PYTHONPATH=src:scripts .venv/bin/python scripts/r1_random_projection.py \
        --model nemotron-colembed-v2-8b --dataset vidore_v3 --device cuda --with-pca320

Run dirs carry tag suffix `rproj`, so no ledger count the paper quotes can move.
"""
import argparse
from pathlib import Path

import numpy as np

from bench import paths
from bench.mvcomp.offline import MethodSpec

SEEDS = (0, 1, 2)
KS = (128, 320, 512)
KMAX = max(KS)
TAG = "rproj"


def haar_basis(d: int, k: int, seed: int) -> np.ndarray:
    """First k columns of a Haar-distributed orthogonal d x d matrix: QR of a standard Gaussian
    d x k matrix with the columns' signs fixed by diag(R) (Mezzadri 2007), so the distribution is
    exactly Haar on the Stiefel manifold, not biased by LAPACK's sign convention."""
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((d, k))
    q, r = np.linalg.qr(g)
    q = q * np.sign(np.diag(r))[None, :]
    return q.astype(np.float32)


def basis_path(seed: int) -> Path:
    return paths.INDEX_DIR / "_r1_fits" / TAG / f"rp_s{seed}.npz"


def write_basis(d: int, seed: int, kmax: int = KMAX, path: Path | None = None) -> Path:
    path = Path(path) if path else basis_path(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    q = haar_basis(d, kmax, seed)
    np.savez(path, mean=np.zeros(d, dtype=np.float32), components=q,
             seed=np.int64(seed), kind=np.array("haar"))
    return path


def random_projection_specs(seeds=SEEDS, ks=KS, path_of=basis_path) -> list[MethodSpec]:
    specs = []
    for s in seeds:
        p = str(path_of(s))
        for k in ks:
            specs.append(MethodSpec(name=f"rp{k}s{s}", pca_path=p, pca_dim=k))
            specs.append(MethodSpec(name=f"bin-rp{k}s{s}", pca_path=p, pca_dim=k, binary=True))
    return specs


def main() -> None:
    import r1_grid as G
    from bench.config import load_model_config
    from bench.mvcomp.cache_index import CorpusCache
    from bench.schema import load_corpus, load_qrels, qrels_to_ranx_dict
    from r1_dump_queries import load_query_npz

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="nemotron-colembed-v2-8b")
    ap.add_argument("--dataset", default="vidore_v3")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--with-pca320", action="store_true",
                    help="also score pca320 / bin-pca320 from the k1641 basis (fit tag below)")
    ap.add_argument("--pca-fit-tag", default="vidore19000s0-colembed")
    ap.add_argument("--only", default=None)
    a = ap.parse_args()

    cfg = load_model_config(a.model)
    corpus = load_corpus(a.dataset)
    cache = CorpusCache(G.resolve_cache_sources(None, a.dataset, cfg.name, corpus))
    assert cache.n_pages == len(corpus), (cache.n_pages, len(corpus))
    _, first = next(cache.iter_pages([0], device="cpu"))
    d_native = int(first.shape[-1])

    for s in SEEDS:
        if not basis_path(s).exists():
            write_basis(d_native, s)
    specs = random_projection_specs()
    if a.with_pca320:
        pca = G._fit(a.pca_fit_tag, "pca", "")
        specs = [MethodSpec(name="pca320", pca_path=pca, pca_dim=320),
                 MethodSpec(name="bin-pca320", pca_path=pca, pca_dim=320, binary=True)] + specs
    if a.only:
        want = set(a.only.split(","))
        specs = [s for s in specs if s.name in want]

    qrels = load_qrels(a.dataset)
    page_indices, doc_ids, _ = G._resolve_subset("all", "s0", a.dataset, corpus)
    subset_docs = set(doc_ids)
    qpath = G._resolve_queries_npz(None, paths.INDEX_DIR, a.dataset, cfg.name)
    du, de = load_query_npz(qpath)
    du = [str(u) for u in du]
    by_q: dict[str, set] = {}
    for row in qrels.itertuples(index=False):
        by_q.setdefault(str(row.query_uid), set()).add(str(row.doc_id))
    uids, q_embs = [], []
    for u, e in zip(du, de):
        if by_q.get(u, set()) & subset_docs:
            uids.append(u)
            q_embs.append(e)
    qrels_dict = qrels_to_ranx_dict(qrels[qrels["query_uid"].astype(str).isin(set(uids))])
    avg_tokens = G.measure_avg_tokens(cache, page_indices, device=a.device)
    print(f"{cfg.name}: d={d_native}, {len(page_indices)} pages, {len(uids)} queries, "
          f"{len(specs)} specs")
    G.run_grid(cache=cache, page_indices=page_indices, doc_ids=doc_ids, uids=uids, q_embs=q_embs,
               specs=specs, qrels_dict=qrels_dict, runs_dir=paths.RUNS_DIR, model=cfg.name,
               dataset=a.dataset, point="all", seed="s0", fit_tag=TAG, d_native=d_native,
               avg_tokens=avg_tokens, device=a.device, tag_suffix=TAG)


if __name__ == "__main__":
    main()
