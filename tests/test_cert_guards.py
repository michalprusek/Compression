"""Pin the two guards in scripts/r1_cert_tests.py that stop a wrong number reaching a table.

Self-contained on purpose: it adds `scripts/` to sys.path itself and imports nothing from the
rest of the suite, so it runs on a bare checkout of this repository.

The first guard exists because `*nemotron-colembed-v2-8b*` also matches the `-d128` and `-fp16`
run directories, and `hits[-1]` then picks a neighbour by recency -- a "ColEmbed" number that is
silently an fp16 one. The second is about the guard's exception TYPE: `main` catches
AssertionError to mean "no such run" and skips, and that handler used to swallow the ambiguity
guard too, turning the one error it exists to raise into a silent omission. Omissions are not
neutral here: r1_gen_cert_table divides alpha by len(cert), so every lost test makes the
Bonferroni correction weaker for every test that survives.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from r1_cert_tests import AmbiguousRunPattern, per_query  # noqa: E402


def test_a_glob_matching_two_configurations_is_rejected(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("20260715-081114_nemotron-colembed-v2-8b_vidore_v3_image_r1_all_s0_bin",
                 "20260728-103538_nemotron-colembed-v2-8b-fp16_vidore_v3_image_r1_all_s0_bin"):
        (tmp_path / "runs" / name).mkdir(parents=True)
    with pytest.raises(AmbiguousRunPattern, match="different configurations"):
        per_query("*nemotron-colembed-v2-8b*vidore_v3_image_r1_all_s0_bin")


def test_the_ambiguity_guard_cannot_be_caught_by_the_missing_run_handler():
    """This is the assertion that matters: `main` does `except AssertionError: continue`."""
    assert not issubclass(AmbiguousRunPattern, AssertionError)
    assert issubclass(AmbiguousRunPattern, Exception)


def test_two_timestamps_of_one_configuration_are_not_ambiguous(tmp_path, monkeypatch):
    """Re-runs of one configuration are legitimate and taking the newest is intended, so the
    guard must not fire on them -- otherwise it would be unusable."""
    monkeypatch.chdir(tmp_path)
    for ts in ("20260715-081114", "20260728-103538"):
        (tmp_path / "runs" / f"{ts}_m_vidore_v3_image_r1_all_s0_bin").mkdir(parents=True)
    with pytest.raises(Exception) as e:      # fails later, on the absent parquet
        per_query("*_m_vidore_v3_image_r1_all_s0_bin")
    assert not isinstance(e.value, AmbiguousRunPattern)
