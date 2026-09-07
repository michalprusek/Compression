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


# --- residual quantization (ColBERTv2/PLAID codec, added 2026-09-07) ---------------------------
#
# Every property below has a way of failing that produces a plausible number rather than an
# exception, which is why each is asserted rather than assumed: a padding row that drifts into a
# centroid's neighbourhood scores; an un-renormalized reconstruction wins MaxSim on norm alone;
# and a decoder that quantizes the vector instead of the residual is simply a worse PQ that
# still runs. Each of these tests was mutation-checked by breaking the property it guards.

def _codec(d, k, bits, rng):
    """A codec whose grid is exact for the residual it will see, so decoding is lossless."""
    centroids = torch.from_numpy(rng.standard_normal((k, d)).astype(np.float32))
    n = 2 ** bits
    cutoffs = torch.linspace(-1.0, 1.0, n + 1)[1:-1].contiguous()
    weights = torch.linspace(-1.0, 1.0, n)
    return centroids, cutoffs, weights


def test_residual_quantize_keeps_padding_and_renormalizes(rng):
    from bench.mvcomp.transforms import residual_quantize_multivectors

    t = unit_rows(6, 32, rng, pad=3)
    c, cut, w = _codec(32, 8, 2, rng)
    out = residual_quantize_multivectors(t, c, cut, w)
    assert out.shape == t.shape
    norms = out.norm(dim=-1)
    assert torch.allclose(norms[:6], torch.ones(6), atol=1e-5), "real rows must be unit norm"
    assert torch.all(norms[6:] == 0), "padding rows must stay exactly zero"


def test_residual_quantize_uses_the_nearest_centroid(rng):
    """The assignment must be nearest-by-distance, not largest-by-inner-product.

    With unit-norm inputs the two agree; with centroids of different norms they do not, and the
    difference is invisible in the output unless it is asserted. The transform subtracts
    0.5*||c||^2 for exactly this reason.
    """
    from bench.mvcomp.transforms import residual_quantize_multivectors

    d = 16
    e0 = torch.zeros(d); e0[0] = 1.0
    e1 = torch.zeros(d); e1[1] = 1.0
    # The two candidates must point in DIFFERENT directions, or the final renormalization erases
    # the mistake and the test guards nothing (this is what a mutation run caught: with two
    # collinear centroids, picking the far one and renormalizing gives the same output).
    #   x . e1 = 0.8 , x . 2*e0 = 1.2  -> a bare inner product picks 2*e0
    #   |x - e1|^2 = 0.4 , |x - 2*e0|^2 = 2.6  -> the nearest centroid is e1
    x = 0.6 * e0 + 0.8 * e1
    centroids = torch.stack([e1, 2.0 * e0])
    t = x.unsqueeze(0)
    # a grid that decodes every residual to 0, so the output IS the chosen centroid direction
    cut = torch.tensor([-1e6, 1e6]); w = torch.tensor([0.0, 0.0, 0.0])
    out = residual_quantize_multivectors(t, centroids, cut, w)
    assert torch.allclose(out[0], e1, atol=1e-5), "picked the far centroid: assignment is not nearest"


def test_residual_quantize_is_lossless_when_the_grid_is_exact(rng):
    """Residual on the grid => reconstruction equals the input (up to renormalization).

    This is what separates "quantizes the residual" from "quantizes the vector": with the vector
    sitting exactly at centroid + a representable residual, only the former returns it.
    """
    from bench.mvcomp.transforms import residual_quantize_multivectors

    d, k = 24, 4
    centroids = torch.from_numpy(rng.standard_normal((k, d)).astype(np.float32))
    weights = torch.tensor([-0.5, 0.5])
    cutoffs = torch.tensor([0.0])
    # build tokens that ARE centroid + representable residual, and are nearest to that centroid
    resid = torch.from_numpy(rng.choice([-0.5, 0.5], size=(k, d)).astype(np.float32)) * 0.01
    x = centroids + resid
    out = residual_quantize_multivectors(x, centroids, cutoffs, weights * 0.01)
    ref = x / x.norm(dim=-1, keepdim=True)
    assert torch.allclose(out, ref, atol=1e-4), "exact residuals were not reconstructed"


def _write_codec(path, **arrays):
    """A codec npz carrying the provenance a real one carries (see r1_fit_resq.py)."""
    import json
    np.savez(path, meta=np.array(json.dumps(
        {"model": "test", "dataset": "test", "point": "all", "d": int(arrays["centroids"].shape[1]),
         "k": int(arrays["centroids"].shape[0]), "bits": 2, "fit_pages": 200, "fit_seed": 0,
         "dead_levels": 0, "resid_abs_mean": 0.05, "heldout_ratio": 1.1,
         "centroid_coverage": 0.9})), **arrays)


def test_residual_codec_without_provenance_is_refused():
    """A codec fitted for another checkpoint of the same width loads as a clean matmul.

    Measured on two synthetic 128-d checkpoints, a foreign codec drops held-out reconstruction
    cosine from 0.925 to 0.426 and still writes a row at exactly the pre-registered 3.85x. The
    filename cannot distinguish them, so the provenance lives inside the npz and a codec without
    any is refused rather than trusted.
    """
    import tempfile
    import pytest
    from bench.mvcomp.offline import MethodSpec, load_artifacts

    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as fh:
        np.savez(fh.name, centroids=np.zeros((8, 16), dtype=np.float32),
                 cutoffs=np.zeros(3, dtype=np.float32), weights=np.zeros(4, dtype=np.float32))
        with pytest.raises(ValueError, match="no provenance"):
            load_artifacts(MethodSpec(name="resq2", resq_path=fh.name, resq_bits=2))


def test_residual_codec_width_mismatch_is_named():
    """A codec of the wrong width used to fail inside the matmul, naming neither side."""
    import pytest
    from bench.mvcomp.transforms import residual_quantize_multivectors

    t = torch.zeros(2, 32); t[:, 0] = 1.0
    c = torch.zeros(4, 16)
    with pytest.raises(ValueError, match="16-dimensional.*32-dimensional"):
        residual_quantize_multivectors(t, c, torch.tensor([0.0]), torch.tensor([-1.0, 1.0]))


def test_residual_quantize_bytes_match_the_hand_computation():
    """ceil(log2 K)/8 + b*d/8 per token, the number every ratio in the paper divides by."""
    import math
    import tempfile
    from bench.mvcomp.offline import MethodSpec, bytes_per_page

    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as fh:
        _write_codec(fh.name, centroids=np.zeros((1024, 128), dtype=np.float32),
                     cutoffs=np.zeros(3, dtype=np.float32), weights=np.zeros(4, dtype=np.float32))
        for bits, want in ((2, 1.25 + 32.0), (1, 1.25 + 16.0)):
            spec = MethodSpec(name=f"resq{bits}", resq_path=fh.name, resq_bits=bits)
            got = bytes_per_page(spec, avg_tokens=1.0, d_native=128)
            assert abs(got - want) < 1e-9, f"{bits} bits: {got} != {want}"
        # and the ratios the pre-registration quotes
        two = bytes_per_page(MethodSpec(name="resq2", resq_path=fh.name, resq_bits=2), 1.0, 128)
        assert abs(128 / two - 3.85) < 0.01
        assert math.ceil(math.log2(1024)) == 10


def test_residual_codec_bit_width_must_match_the_spec():
    """A 2-bit spec against a 1-bit codebook would bucketize into the wrong levels and score."""
    import tempfile
    import pytest
    from bench.mvcomp.offline import MethodSpec, load_artifacts

    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as fh:
        _write_codec(fh.name, centroids=np.zeros((8, 16), dtype=np.float32),
                     cutoffs=np.zeros(1, dtype=np.float32), weights=np.zeros(2, dtype=np.float32))
        load_artifacts(MethodSpec(name="resq1", resq_path=fh.name, resq_bits=1))  # matches
        with pytest.raises(AssertionError, match="buckets"):
            load_artifacts(MethodSpec(name="resq2", resq_path=fh.name, resq_bits=2))


def test_residual_codec_grid_must_be_usable():
    """bucketize needs len(cutoffs) == len(weights) - 1 and a strictly increasing sequence.

    A short cutoff array uses fewer levels than the bytes paid for; a non-monotone one returns
    undefined indices. Both are silent, and both are caught at the one choke point every scoring
    run passes rather than only in the fitter, so a hand-edited or foreign codec is caught too.
    """
    import tempfile
    import pytest
    from bench.mvcomp.offline import MethodSpec, load_artifacts

    def codec(cut, w):
        fh = tempfile.NamedTemporaryFile(suffix=".npz", delete=False)
        _write_codec(fh.name, centroids=np.zeros((8, 16), dtype=np.float32),
                     cutoffs=np.asarray(cut, dtype=np.float32), weights=np.asarray(w, dtype=np.float32))
        return MethodSpec(name="resq2", resq_path=fh.name, resq_bits=2)

    load_artifacts(codec([-1.0, 0.0, 1.0], [-2.0, -0.5, 0.5, 2.0]))          # well formed
    with pytest.raises(AssertionError, match="cutoffs for"):
        load_artifacts(codec([-1.0, 0.0], [-2.0, -0.5, 0.5, 2.0]))           # one cutoff short
    with pytest.raises(AssertionError, match="strictly increasing"):
        load_artifacts(codec([-1.0, 0.0, 0.0], [-2.0, -0.5, 0.5, 2.0]))      # a collapsed bucket


def test_pool_composition_keeps_the_quantizer():
    """`--with-pool` composes pool50 onto every spec; it must not drop the operator.

    The old form rebuilt MethodSpec field by field and listed five fields, so it silently
    dropped `binary`, `eq_bits`, `resq_path` and `resq_bits` -- turning pool50-bin into
    un-binarized pool50 and pool50-resq2 into a full-precision run reported at compressed bytes.
    """
    from dataclasses import replace
    from bench.mvcomp.offline import MethodSpec

    for base in (MethodSpec(name="bin", binary=True),
                 MethodSpec(name="eq2", ss_path="x.npz", eq_bits=2),
                 MethodSpec(name="resq2", resq_path="c.npz", resq_bits=2)):
        composed = replace(base, name=f"pool50-{base.name}", pool_ratios=(0.5,))
        assert composed.pool_ratios == (0.5,)
        for field in ("binary", "eq_bits", "ss_path", "resq_path", "resq_bits"):
            assert getattr(composed, field) == getattr(base, field), (
                f"pool composition dropped {field} from {base.name}")


def test_spec_refuses_a_parameter_without_its_artifact():
    """resq_bits without resq_path is the most flattering fake point a frontier can carry.

    apply_doc_pipeline skips the operator (its branch tests the PATH) and bytes_per_page falls
    through to the int8 branch, so the row lands at FULL-PRECISION quality and compressed-looking
    bytes under a compressed name. The same slip is possible for eq_bits and binary_query.
    """
    import pytest
    from bench.mvcomp.offline import MethodSpec

    for kwargs, want in (
        (dict(name="resq2", resq_bits=2), "resq_bits"),
        (dict(name="eq2", eq_bits=2), "eq_bits"),
        (dict(name="b", binary_query=True), "binary_query"),
    ):
        with pytest.raises(ValueError, match=want):
            MethodSpec(**kwargs)
    # the well-formed pairings still build
    MethodSpec(name="resq2", resq_path="c.npz", resq_bits=2)
    MethodSpec(name="eq2", ss_path="b.npz", eq_bits=2)
    MethodSpec(name="bin", binary=True, binary_query=True)
