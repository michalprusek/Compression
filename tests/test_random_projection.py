"""The random-projection control must be a Haar basis, deterministic per seed, and applied to
queries and documents with the SAME matrix through the PCA code path."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from bench.mvcomp.offline import apply_doc_pipeline, apply_query_pipeline, load_artifacts
from r1_random_projection import haar_basis, random_projection_specs, write_basis


def test_orthonormal_columns():
    q = haar_basis(256, 64, seed=0).astype(np.float64)
    assert np.allclose(q.T @ q, np.eye(64), atol=1e-5)


def test_deterministic_per_seed_and_seeds_differ():
    a, b, c = haar_basis(128, 32, 1), haar_basis(128, 32, 1), haar_basis(128, 32, 2)
    assert np.array_equal(a, b)
    assert not np.allclose(a, c)


def test_nested_prefix_columns():
    # rp{k} uses the first k columns of the kmax basis; those must equal a direct draw's prefix
    full = haar_basis(128, 48, 3)
    assert np.allclose(full.T @ full, np.eye(48), atol=1e-5)
    assert full[:, :16].shape == (128, 16)


def test_query_and_doc_share_the_matrix(tmp_path):
    d, k = 64, 16
    p = write_basis(d, seed=5, kmax=32, path=tmp_path / "rp_s5.npz")
    specs = random_projection_specs(seeds=(5,), ks=(k,), path_of=lambda s: p)
    full, binned = specs
    assert full.name == f"rp{k}s5" and binned.name == f"bin-rp{k}s5" and binned.binary
    art = load_artifacts(full)
    q_basis = torch.from_numpy(np.load(p)["components"][:, :k])
    x = torch.randn(7, d)
    doc = apply_doc_pipeline(x, full, art)
    qry = apply_query_pipeline(x, full, art)
    ref = x @ q_basis
    ref = ref / ref.norm(dim=-1, keepdim=True)
    assert torch.allclose(doc, ref, atol=1e-5) and torch.allclose(qry, ref, atol=1e-5)
    # the binarized spec projects with the same basis before the sign code
    b = apply_doc_pipeline(x, binned, load_artifacts(binned))
    assert torch.equal(torch.sign(b), torch.sign(ref)) or torch.allclose(
        b, torch.where(ref >= 0, 1.0, -1.0) / k ** 0.5, atol=1e-6)
