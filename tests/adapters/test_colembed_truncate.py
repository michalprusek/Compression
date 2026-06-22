"""Unit tests for Matryoshka truncation of ColEmbed multi-vectors."""

import torch

from bench.adapters.nemotron_colembed import (
    pool_tokens,
    pq_reconstruct,
    project_multivectors,
    truncate_multivectors,
)


def test_none_is_noop():
    x = torch.randn(2, 3, 4)
    assert truncate_multivectors(x, None) is x
    assert truncate_multivectors(x, 0) is x


def test_padded_tensor_truncated_and_unit_normed():
    x = torch.randn(2, 3, 8)
    out = truncate_multivectors(x, 4)
    assert out.shape == (2, 3, 4)
    norms = out.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_zero_rows_stay_zero():
    x = torch.zeros(1, 2, 8)
    x[0, 0, :4] = torch.tensor([3.0, 4.0, 0.0, 0.0])  # row 0 non-zero, row 1 all-zero
    out = truncate_multivectors(x, 4)
    assert torch.allclose(out[0, 0].norm(), torch.tensor(1.0), atol=1e-5)
    assert torch.allclose(out[0, 1], torch.zeros(4))  # padding row preserved as zero


def test_list_of_variable_length_tensors():
    embs = [torch.randn(5, 8), torch.randn(3, 8)]
    out = truncate_multivectors(embs, 2)
    assert [t.shape for t in out] == [(5, 2), (3, 2)]
    for t in out:
        assert torch.allclose(t.norm(dim=-1), torch.ones(t.shape[0]), atol=1e-5)


def test_project_multivectors_shape_and_renorm():
    mean = torch.zeros(8)
    components, _ = torch.linalg.qr(torch.randn(8, 4))  # [8,4] orthonormal columns
    out = project_multivectors(torch.randn(2, 3, 8), mean, components)
    assert out.shape == (2, 3, 4)
    n = out.norm(dim=-1)
    assert torch.allclose(n, torch.ones_like(n), atol=1e-5)


def test_project_multivectors_centers_by_mean():
    mean = torch.arange(8, dtype=torch.float32)
    components, _ = torch.linalg.qr(torch.randn(8, 4))
    # a patch exactly equal to the mean centers to zero -> stays zero after renorm
    x = mean.view(1, 1, 8)
    out = project_multivectors(x, mean, components)
    assert torch.allclose(out, torch.zeros(1, 1, 4), atol=1e-5)


def test_project_multivectors_list_form():
    mean = torch.zeros(8)
    components, _ = torch.linalg.qr(torch.randn(8, 4))
    out = project_multivectors([torch.randn(5, 8), torch.randn(3, 8)], mean, components)
    assert [t.shape for t in out] == [(5, 4), (3, 4)]


def test_pool_tokens_noop_when_ratio_full():
    x = torch.randn(2, 5, 4)
    assert pool_tokens(x, None) is x
    assert pool_tokens(x, 1.0) is x


def test_pool_tokens_reduces_count_and_renorms():
    a = torch.tensor([[1.0, 0, 0, 0]]).repeat(3, 1)
    b = torch.tensor([[0.0, 1, 0, 0]]).repeat(3, 1)
    x = torch.stack([torch.cat([a, b], 0), torch.cat([a, b], 0)])  # [2, 6, 4], two clusters
    out = pool_tokens(x, 0.5)  # keep 3 of 6
    assert out.shape[0] == 2 and out.shape[1] <= 3 and out.shape[2] == 4
    n = out.norm(dim=-1)
    assert torch.allclose(n[n > 0], torch.ones_like(n[n > 0]), atol=1e-5)


def test_pq_reconstruct_recovers_centroid_direction_renormed():
    cen = torch.tensor([[[1.0, 0], [0.0, 1]], [[2.0, 0], [0.0, 2]]])  # [M=2, C=2, dsub=2]
    x = torch.tensor([[1.0, 0, 0, 2]])  # subvec0=(1,0)->centroid[0,0], subvec1=(0,2)->centroid[1,1]
    out = pq_reconstruct(x, cen)  # reconstruct == x in direction, then L2-renormalized
    assert torch.allclose(out, x / x.norm(), atol=1e-5)


def test_pq_reconstruct_preserves_shape_and_zero_rows():
    cen = torch.randn(2, 4, 2)
    x = torch.zeros(1, 3, 4)
    x[0, 0] = torch.randn(4)
    out = pq_reconstruct(x, cen)
    assert out.shape == (1, 3, 4)
    assert torch.allclose(out[0, 1], torch.zeros(4)) and torch.allclose(out[0, 2], torch.zeros(4))
