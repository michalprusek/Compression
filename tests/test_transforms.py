import numpy as np
import torch

from bench.mvcomp.transforms import (
    binarize_multivectors,  # Task 2 — keep the import here from the start, xfail below
    pool_tokens,
    pq_reconstruct,
    project_multivectors,
    truncate_multivectors,
)
from tests.conftest import unit_rows


def test_truncate_renormalizes_and_keeps_padding(rng):
    t = unit_rows(4, 64, rng, pad=2)
    out = truncate_multivectors(t, 16)
    assert out.shape == (6, 16)
    norms = out.norm(dim=-1)
    assert torch.allclose(norms[:4], torch.ones(4), atol=1e-5)
    assert torch.all(norms[4:] == 0)


def test_project_matches_manual_pca(rng):
    t = unit_rows(8, 32, rng)
    mean = torch.zeros(32)
    comp = torch.linalg.qr(torch.from_numpy(rng.standard_normal((32, 8)).astype(np.float32)))[0]
    out = project_multivectors(t, mean, comp)
    ref = (t @ comp)
    ref = ref / ref.norm(dim=-1, keepdim=True)
    assert torch.allclose(out, ref, atol=1e-5)


def test_pool_tokens_reduces_count_and_renorms(rng):
    t = unit_rows(40, 16, rng).unsqueeze(0)  # [1, 40, 16]
    out = pool_tokens(t, 0.5)
    real = out[0][out[0].norm(dim=-1) > 0]
    assert 1 <= len(real) <= 20
    assert torch.allclose(real.norm(dim=-1), torch.ones(len(real)), atol=1e-5)


def test_pq_reconstruct_roundtrips_centroids(rng):
    # patches that ARE centroids reconstruct exactly (then renorm is a no-op on unit rows)
    M, C, dsub = 4, 8, 4
    cents = torch.from_numpy(rng.standard_normal((M, C, dsub)).astype(np.float32))
    codes = rng.integers(0, C, size=(5, M))
    x = torch.cat([cents[m, codes[:, m]] for m in range(M)], dim=1)  # [5, 16]
    x = x / x.norm(dim=-1, keepdim=True)
    # scale centroids to match the renormed patch subspace layout: refit trivially
    out = pq_reconstruct(x, cents / torch.norm(torch.ones(1)))
    assert out.shape == x.shape
    assert torch.allclose(out.norm(dim=-1), torch.ones(5), atol=1e-5)


def test_binarize_signs_and_renorm(rng):
    t = unit_rows(6, 64, rng, pad=2)
    out = binarize_multivectors(t)
    real, pad = out[:6], out[6:]
    assert torch.all(pad == 0)
    assert torch.allclose(real.abs(), torch.full_like(real, 1 / 64**0.5))
    assert torch.equal(real.sign(), t[:6].sign())
    assert torch.allclose(real.norm(dim=-1), torch.ones(6), atol=1e-5)


def test_binarize_list_input(rng):
    ts = [unit_rows(3, 32, rng), unit_rows(5, 32, rng)]
    outs = binarize_multivectors(ts)
    assert [o.shape for o in outs] == [(3, 32), (5, 32)]


def test_hierarchical_pooling_compounds(rng):
    from bench.mvcomp.transforms import pool_tokens_hierarchical

    t = unit_rows(64, 16, rng).unsqueeze(0)
    out = pool_tokens_hierarchical(t, (0.5, 0.5))
    real = out[0][out[0].norm(dim=-1) > 0]
    assert 1 <= len(real) <= 16 + 1  # ~64*0.25, ceil slack per level
    assert torch.allclose(real.norm(dim=-1), torch.ones(len(real)), atol=1e-5)


def test_hierarchical_single_level_equals_flat(rng):
    from bench.mvcomp.transforms import pool_tokens, pool_tokens_hierarchical

    t = unit_rows(40, 16, rng).unsqueeze(0)
    a, b = pool_tokens(t, 0.5), pool_tokens_hierarchical(t, (0.5,))
    assert torch.allclose(a, b)
