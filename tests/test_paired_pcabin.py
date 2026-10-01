"""The two-sided paired test and the Holm step of scripts/r1_paired_pcabin.py."""
import sys

import numpy as np
import pytest

from bench.paths import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from r1_paired_pcabin import holm, paired, signflip_hits_two_sided  # noqa: E402


def test_symmetric_input_is_not_significant():
    x = np.tile([0.1, -0.1], 200)          # mean exactly 0: every pattern is a hit
    assert signflip_hits_two_sided(x, 2_000) == 2_000


def test_shifted_input_is_significant_and_sign_blind():
    rng = np.random.default_rng(1)
    x = rng.normal(0.05, 0.1, 500)
    hi, lo = signflip_hits_two_sided(x, 5_000), signflip_hits_two_sided(-x, 5_000)
    assert hi == lo                        # two-sided: flipping every sign changes nothing
    assert hi < 5


def test_seed_deterministic_and_chunk_invariant():
    x = np.random.default_rng(2).normal(0.01, 0.2, 300)
    a = signflip_hits_two_sided(x, 3_000, seed=0, chunk=3_000)
    b = signflip_hits_two_sided(x, 3_000, seed=0, chunk=700)
    assert a == b


def test_paired_uses_shared_queries_and_reports_ties():
    da = {"q1": 0.1, "q2": 0.0, "q3": 0.2, "extra": 5.0}
    db = {"q1": 0.0, "q2": 0.0, "q3": 0.1}
    r = paired(da, db, n_perm=500)
    assert r["n"] == 3
    assert r["mean_diff"] == pytest.approx(0.2 / 3)
    assert r["frac_tied"] == pytest.approx(1 / 3)
    assert r["frac_A_worse"] == pytest.approx(2 / 3)


def test_holm_matches_the_textbook_example():
    # m = 4: sorted p 0.01, 0.02, 0.03, 0.04 -> 0.04, 0.06, 0.06 (monotone), 0.06
    assert holm([0.03, 0.01, 0.04, 0.02]) == pytest.approx([0.06, 0.04, 0.06, 0.06])
    assert holm([0.9, 0.5]) == pytest.approx([1.0, 1.0])
