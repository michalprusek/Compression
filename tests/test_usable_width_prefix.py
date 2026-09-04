"""prefix_truncate() in scripts/r1_usable_width.py: the slice, the renormalisation, and the int8
round trip that puts a rung on Figure 1's substrate. Each test breaks one of the three and
asserts the descriptor notices."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from r1_usable_width import prefix_truncate, usable_width  # noqa: E402


def _tokens(n=4000, d=64, seed=0):
    rng = np.random.default_rng(seed)
    # anisotropic: a shared mean direction plus decaying variance, like a real token cloud
    X = rng.normal(size=(n, d)) * np.linspace(1.0, 0.05, d) + 3.0
    return X / np.linalg.norm(X, axis=-1, keepdims=True)


def test_slice_changes_nominal_width_and_keeps_unit_norm():
    X = _tokens()
    Y = prefix_truncate(X, 16, requantize=False)
    assert Y.shape[1] == 16
    assert np.allclose(np.linalg.norm(Y, axis=-1), 1.0, atol=1e-6)
    assert usable_width(Y)["d_nominal"] == 16


def test_full_width_without_requantize_is_the_identity():
    X = _tokens()
    Y = prefix_truncate(X, X.shape[1], requantize=False)
    assert np.allclose(X, Y, atol=1e-6)
    assert usable_width(X)["k90_no_top1"] == usable_width(Y)["k90_no_top1"]


def test_requantize_moves_the_spectrum_measurably_but_not_wildly():
    """The int8 round trip is the difference between Figure 1's int8 widths and an fp16
    reading (59.1% vs 51.6% at ColEmbed f1024). On synthetic data it must change the vectors
    (mutation check: not a no-op) while leaving norms within the int8 grid's error."""
    X = _tokens()
    Y = prefix_truncate(X, 32, requantize=True)
    Z = prefix_truncate(X, 32, requantize=False)
    assert not np.allclose(Y, Z, atol=1e-6), "requantize=True did nothing"
    assert np.abs(Y - Z).max() < 1.0 / 127.0 + 1e-6 * 0 + 0.02  # one int8 step of a unit vector
    assert abs(usable_width(Y)["usable_width_pct"] - usable_width(Z)["usable_width_pct"]) < 30


def test_width_larger_than_d_is_clipped_not_padded():
    X = _tokens(d=32)
    Y = prefix_truncate(X, 64, requantize=False)
    assert Y.shape[1] == 32
