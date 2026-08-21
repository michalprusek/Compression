"""Guards for the usable-width estimator check.

The descriptor's headline contrast (a wide encoder spending 40% of its dimensions against a
narrow one spending 80%) is read from a SAMPLE second moment, and the two encoders differ
95-fold in tokens per dimension. This script exists to bound how much of that contrast the
sampling could be producing, so its own arithmetic has to be right.
"""

import numpy as np
import pytest

from r1_width_stability import flat_spectrum_ceiling, sweep_moments, width_from_moment


def test_flat_spectrum_ceiling_is_not_one_hundred_percent():
    """k90 counts the directions carrying 90% of the energy, so a perfectly flat spectrum reads
    about 90%, not 100%. Taking 100% as the reference would invent roughly ten points of bias
    that does not exist -- four times the real effect."""
    for d in (128, 3072, 4096):
        c = flat_spectrum_ceiling(d)
        assert 89.9 < c < 90.7, (d, c)
    # exact, not approximate: ceil(0.9 * 127) / 127
    assert flat_spectrum_ceiling(128) == pytest.approx(100 * 115 / 127)


def test_isotropic_data_reads_at_the_ceiling_when_well_sampled():
    """With plenty of tokens per dimension the estimator recovers the flat spectrum it was
    given; the guard is that the measurement is unbiased where it should be."""
    rng = np.random.default_rng(0)
    d, n = 32, 32_000  # 1000 tokens per dimension
    X = rng.normal(size=(n, d))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    read = width_from_moment(X.T @ X, n)["usable_width_pct"]
    assert abs(read - flat_spectrum_ceiling(d)) < 1.5, read


def test_the_bias_is_downward_and_grows_as_tokens_per_dimension_falls():
    """The direction matters more than the size: under-sampling makes an encoder look NARROWER
    than it is, which is the direction of the paper's own contrast."""
    rng = np.random.default_rng(0)
    d = 64
    reads = []
    for n in (d * 4, d * 32, d * 512):
        X = rng.normal(size=(n, d))
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        reads.append(width_from_moment(X.T @ X, n)["usable_width_pct"])
    assert reads[0] < reads[1] < reads[2], reads
    assert reads[-1] <= flat_spectrum_ceiling(d) + 1.0


def test_sweep_equals_the_direct_computation(tmp_path):
    """One pass snapshotting at each size must give exactly what independent per-size passes
    gave; the single-pass rewrite exists only to avoid re-reading a 60 GB cache twelve times,
    and is worthless if it changes the numbers."""
    from bench.mvcomp.cache_index import CorpusCache

    rng = np.random.default_rng(0)
    d, per_chunk, n_chunks = 32, 8, 6
    for ci in range(n_chunks):
        lo, hi = ci * per_chunk, (ci + 1) * per_chunk
        x = rng.normal(size=(per_chunk, 5, d)).astype(np.float32)
        x /= np.linalg.norm(x, axis=-1, keepdims=True)
        x[:, 4, :] = 0.0  # a padding row per page, which iter_pages must strip
        np.savez(tmp_path / f"mv_{ci:05d}_{lo}_{hi}.npz", kind="padded",
                 q=x.astype(np.float16), scale=np.ones((per_chunk, 5, 1), np.float16))
    cache = CorpusCache([tmp_path])
    idx = sorted(rng.choice(cache.n_pages, size=24, replace=False).tolist())
    sizes = [4, 8, 16, 24]

    swept = {n: width_from_moment(M, t) for n, M, t in sweep_moments(cache, idx, sizes)}
    pages = [p for _, p in cache.iter_pages(idx, device="cpu")]
    for n in sizes:
        X = np.concatenate([np.asarray(p, dtype=np.float64) for p in pages[:n]], axis=0)
        assert width_from_moment(X.T @ X, X.shape[0]) == swept[n], n
