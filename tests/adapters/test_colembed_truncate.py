"""Unit tests for Matryoshka truncation of ColEmbed multi-vectors."""

import torch

from bench.adapters.nemotron_colembed import project_multivectors, truncate_multivectors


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
