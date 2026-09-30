"""The permutation p-value is (hits + 1) / (n_perm + 1), everywhere.

The battery used max(hits / n_perm, 1 / n_perm). That estimator is anti-conservative and, at the
Bonferroni threshold 0.05/344 with 10^5 flips, it certified a cell with 14 hits
(cp-mmdocir/eq3) that the exact estimator refuses. These tests pin the estimator so a
regression to the floored form fails loudly, and pin the chunked sign-flip stream to the
one-shot matrix the shipped battery was drawn from, so flip counts stay comparable.
"""
import sys

import numpy as np
import pytest

from bench.paths import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts"))


def test_perm_p_counts_the_observed_labelling():
    from r1_cert_tests import perm_p
    assert perm_p(0, 100_000) == pytest.approx(1 / 100_001)
    assert perm_p(14, 100_000) == pytest.approx(15 / 100_001)
    # the floored form would give 14 / 100_000 here, and certify under 0.05/344
    assert perm_p(14, 100_000) > 0.05 / 344 > 14 / 100_000
    assert perm_p(13, 100_000) < 0.05 / 344


def test_hits_zero_and_one_no_longer_collide():
    from r1_cert_tests import perm_p
    assert perm_p(0, 100_000) < perm_p(1, 100_000)


def test_chunked_stream_equals_the_one_shot_matrix():
    """signflip_hits draws in int8 row chunks; the battery was drawn as one int64 matrix. The
    counts are only comparable if the two streams are the same, so pin it."""
    from r1_cert_tests import signflip_hits
    rng = np.random.default_rng(3)
    dd = rng.normal(0.004, 0.05, size=301)
    n_perm, margin = 2_000, 0.01
    sh = dd - margin
    flips = np.random.default_rng(0).choice([-1, 1], size=(n_perm, len(dd)))
    one_shot = int(((flips * np.abs(sh)).mean(axis=1) <= sh.mean()).sum())
    for chunk in (7, 500, 2_000, 10_000):
        assert signflip_hits(dd, margin, n_perm, seed=0, chunk=chunk) == one_shot


def test_noninferiority_reports_the_exact_estimator_and_its_count():
    from r1_cert_tests import noninferiority, perm_p
    rng = np.random.default_rng(1)
    full = {f"q{i}": float(v) for i, v in enumerate(rng.uniform(0, 1, 400))}
    meth = {k: v - 0.002 for k, v in full.items()}
    rec = noninferiority(full, meth, n_perm=5_000)
    assert rec["n_perm"] == 5_000
    assert rec["p"] == pytest.approx(perm_p(rec["hits"], 5_000))
    assert rec["p"] > rec["hits"] / 5_000  # the floored form would fail this


@pytest.mark.parametrize("script", ["r1_cert_tests.py", "r1_headless_vs_shipped.py",
                                    "r1_domain_tests.py"])
def test_no_floored_permutation_p_survives(script):
    """A regression to max(x / n, 1 / n) or a hard-coded 1e-4 floor in any permutation p."""
    import re
    src = (REPO_ROOT / "scripts" / script).read_text()
    code = "\n".join(l.split("#", 1)[0] for l in src.splitlines())
    assert not re.search(r"max\([^\n]*1\.0\s*/\s*n_perm", code), script
    assert not re.search(r"max\([^\n]*,\s*1e-4\)", code), script
