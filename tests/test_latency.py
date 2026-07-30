import numpy as np
import torch
from sklearn.cluster import KMeans

from bench.mvcomp.cache_index import CorpusCache
from bench.mvcomp.fde import FDEConfig
from bench.mvcomp.latency import materialize_index, run_latency, time_query
from bench.mvcomp.offline import MethodSpec, load_artifacts, offline_search
from tests.conftest import unit_rows
from tests.test_cache_index import _make_cache


def test_latency_protocol_returns_stats(tmp_path, rng):
    src, _ = _make_cache(tmp_path, "a", [6])
    cc = CorpusCache([src])
    qs = [unit_rows(4, 16, rng) for _ in range(5)]
    spec = MethodSpec(name="full")
    out = run_latency(cc, list(range(6)), qs, spec, device="cpu", n_warmup=1, n_measure=5)
    assert out["median_ms"] > 0 and out["p95_ms"] >= out["median_ms"]
    assert out["n_pages"] == 6


def test_materialized_scorers_agree_with_offline(tmp_path, rng):
    """Latency-path scorers must produce the same top-1 as the quality path."""
    src, pages = _make_cache(tmp_path, "a", [8])
    cc = CorpusCache([src])
    q = unit_rows(4, 16, rng)
    # small fitted PQ codebook so the pq spec exercises real ADC (incl. the per-token
    # renorm scale that makes ADC rank-identical to pq_reconstruct's quality path)
    rows = torch.cat(pages).numpy()
    M, C, dsub = 4, 8, 4
    cents = np.stack([KMeans(C, n_init=3, random_state=0)
                      .fit(rows[:, m * dsub:(m + 1) * dsub]).cluster_centers_
                      for m in range(M)]).astype(np.float32)
    np.savez(tmp_path / "pq.npz", centroids=cents)
    for spec in [MethodSpec(name="full"), MethodSpec(name="bin", binary=True),
                 MethodSpec(name="fde", fde=FDEConfig(reps=8, ksim=3, dproj=None)),
                 MethodSpec(name="pq", pq_path=str(tmp_path / "pq.npz"))]:
        art = load_artifacts(spec)
        idx_ref = offline_search(cc, list(range(8)), [q], spec, top_k=8)[1][0]
        index = materialize_index(cc, list(range(8)), spec, art)
        ms, top = time_query(index, q, spec, art, device="cpu", return_top=True)
        assert int(top[0]) == int(idx_ref[0]), spec.name
