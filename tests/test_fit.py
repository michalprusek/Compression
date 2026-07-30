from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bench.mvcomp.cache_index import CorpusCache
from bench.mvcomp.offline import MethodSpec, offline_search
from scripts.r1_fit import build_parser, fit_all, parse_pq_arg, resolve_ladder_pages
from tests.conftest import unit_rows
from tests.test_cache_index import _make_cache


def test_fit_all_shapes_orthonormal_pca_and_pq_codebooks(tmp_path):
    # 60 pages of 3-8 real tokens/16-d each (~330 patches) -- comfortably above the
    # ncentroids=8 test codebook size (MiniBatchKMeans needs n_samples > n_clusters,
    # which is why production's --ncentroids 256 needs a much bigger --sample).
    src, _pages = _make_cache(tmp_path, "corp", [60], d=16, seed=3)
    cache = CorpusCache([src])
    out_dir = tmp_path / "fit"

    written = fit_all(
        cache=cache, page_indices=list(range(cache.n_pages)), out_dir=out_dir,
        pca_dims=[8, 4], pq_specs=[(8, [4, 2])], sample=2000, ncentroids=8, seed=0,
    )

    pca = np.load(out_dir / "pca.npz")
    assert pca["mean"].shape == (16,)
    assert np.array_equal(pca["mean"], np.zeros(16, dtype=np.float32))
    assert pca["components"].shape == (16, 8)  # D=16, max(pca_dims)=8
    gram = pca["components"].T @ pca["components"]
    assert np.allclose(gram, np.eye(8), atol=1e-4)  # SVD right-singular vectors are orthonormal

    pq_m4 = np.load(out_dir / "pqpca8_m4.npz")["centroids"]
    assert pq_m4.shape == (4, 8, 2)  # M=4, ncentroids=8, dsub=8/4=2
    pq_m2 = np.load(out_dir / "pqpca8_m2.npz")["centroids"]
    assert pq_m2.shape == (2, 8, 4)  # M=2, dsub=8/2=4

    assert written["pca"] == str(out_dir / "pca.npz")
    assert {Path(p).name for p in written["pq"]} == {"pqpca8_m4.npz", "pqpca8_m2.npz"}


def test_fit_all_is_deterministic(tmp_path):
    src, _pages = _make_cache(tmp_path, "corp", [60], d=16, seed=5)
    cache = CorpusCache([src])
    common = dict(
        cache=cache, page_indices=list(range(cache.n_pages)),
        pca_dims=[8, 4], pq_specs=[(8, [4])], sample=1000, ncentroids=8, seed=0,
    )
    out1, out2 = tmp_path / "fit1", tmp_path / "fit2"
    fit_all(out_dir=out1, **common)
    fit_all(out_dir=out2, **common)

    pca1, pca2 = np.load(out1 / "pca.npz"), np.load(out2 / "pca.npz")
    assert np.array_equal(pca1["mean"], pca2["mean"])
    assert np.array_equal(pca1["components"], pca2["components"])
    pq1 = np.load(out1 / "pqpca8_m4.npz")["centroids"]
    pq2 = np.load(out2 / "pqpca8_m4.npz")["centroids"]
    assert np.array_equal(pq1, pq2)


def test_fit_all_page_subset_restricts_the_fit(tmp_path):
    src, _pages = _make_cache(tmp_path, "corp", [40], d=16, seed=7)
    cache = CorpusCache([src])
    full_indices = list(range(cache.n_pages))
    subset_indices = full_indices[:2]  # a 2-page "ladder point" out of 40
    common = dict(pca_dims=[8], pq_specs=[], sample=1000, ncentroids=8, seed=0)

    out_full, out_sub = tmp_path / "full", tmp_path / "sub"
    fit_all(cache=cache, page_indices=full_indices, out_dir=out_full, **common)
    fit_all(cache=cache, page_indices=subset_indices, out_dir=out_sub, **common)

    comp_full = np.load(out_full / "pca.npz")["components"]
    comp_sub = np.load(out_sub / "pca.npz")["components"]
    assert comp_full.shape == comp_sub.shape
    assert not np.allclose(comp_full, comp_sub, atol=1e-3)  # different pages -> different basis


def test_cli_pq_accepts_multiple_groups_per_flag():
    # The module docstring's usage example must be runnable verbatim: --pq takes
    # several "K:M1,M2" groups after ONE flag (nargs="+"), and the flag is also
    # repeatable (action="extend").
    a = build_parser().parse_args([
        "--cache-dir", "/tmp/cache", "--fit-tag", "corpusA-colembed",
        "--pca-dims", "512", "256", "128",
        "--pq", "256:128,64", "128:32",
    ])
    assert a.pq == ["256:128,64", "128:32"]
    assert [parse_pq_arg(s) for s in a.pq] == [(256, [128, 64]), (128, [32])]

    # repeated-flag form still works and extends
    b = build_parser().parse_args([
        "--cache-dir", "/tmp/cache", "--fit-tag", "t",
        "--pq", "256:128,64", "--pq", "128:32",
    ])
    assert b.pq == ["256:128,64", "128:32"]


def test_resolve_ladder_pages_maps_doc_ids_to_row_positions():
    corpus = pd.DataFrame({"doc_id": ["d0", "d1", "d2", "d3"]})
    manifest = {"points": {"2": {"s0": ["d3", "d1"]}}}
    assert resolve_ladder_pages(manifest, "2", "s0", corpus) == [3, 1]

    with pytest.raises(SystemExit):
        resolve_ladder_pages(manifest, "999", "s0", corpus)
    with pytest.raises(SystemExit):
        resolve_ladder_pages(manifest, "2", "s99", corpus)


def test_fit_artifacts_integrate_with_offline_search(tmp_path, rng):
    # Key integration test: artifacts produced by fit_all must be directly consumable
    # by bench.mvcomp.offline.offline_search (the same loader r1_grid.py's MethodSpecs
    # use) with no shape errors and finite MaxSim scores.
    src, _pages = _make_cache(tmp_path, "corp", [30], d=16, seed=11)
    cache = CorpusCache([src])
    page_indices = list(range(cache.n_pages))
    out_dir = tmp_path / "fit"
    fit_all(
        cache=cache, page_indices=page_indices, out_dir=out_dir,
        pca_dims=[8], pq_specs=[(8, [4])], sample=1000, ncentroids=8, seed=0,
    )

    spec = MethodSpec(
        name="pcapq8m4",
        pca_path=str(out_dir / "pca.npz"), pca_dim=8,
        pq_path=str(out_dir / "pqpca8_m4.npz"),
    )
    q_embs = [unit_rows(4, 16, rng) for _ in range(3)]
    scores, idx = offline_search(cache, page_indices, q_embs, spec, top_k=5, device="cpu")

    assert scores.shape == idx.shape
    assert scores.shape[0] == 3
    assert scores.shape[1] == min(5, len(page_indices))
    assert np.isfinite(scores).all()
