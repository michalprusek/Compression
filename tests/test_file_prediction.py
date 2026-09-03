"""The prediction filer must be deterministic, boundary-correct, and refuse to overwrite.

Every assertion here guards a way the pre-registration could be quietly voided:

  * a mis-signed comparison would file "wide" for a narrow checkpoint, which is not a wrong
    prediction so much as a destroyed experiment -- the falsifier would then point the wrong way;
  * an off-by-one at 59 or 67 would move the crossing band, and the band is the thing the
    freshly released mid-width checkpoint was run to test;
  * an overwrite would replace a filed prediction with a better-informed one after the score
    is known, which is the single failure this apparatus exists to prevent.
"""
import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "_c19_file_prediction", REPO / "scripts" / "_c19_file_prediction.py")
fp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fp)


@pytest.mark.parametrize("u,expected", [
    (0.0, "WIDE"),
    (38.7, "WIDE"),      # NemoRet, the reading that certified 8x
    (40.1, "WIDE"),      # ColEmbed
    (58.9, "WIDE"),
    (59.0, "BAND"),      # inclusive lower edge
    (63.0, "BAND"),
    (67.0, "BAND"),      # inclusive upper edge
    (67.1, "NARROW"),
    (69.3, "NARROW"),    # ColPali
    (80.3, "NARROW"),    # ColNomic
    (100.0, "NARROW"),
])
def test_classify_branches_and_edges(u, expected):
    regime, _ = fp.classify(u)
    assert regime == expected, f"usable width {u}% classified {regime}, expected {expected}"


def test_band_is_closed_and_the_two_sides_disagree():
    """The band must be a closed interval: both edges land in it, and stepping off either
    edge changes the regime. A half-open band would silently make one edge a hard verdict."""
    assert fp.classify(fp.BAND_LO)[0] == "BAND"
    assert fp.classify(fp.BAND_HI)[0] == "BAND"
    assert fp.classify(fp.BAND_LO - 0.1)[0] == "WIDE"
    assert fp.classify(fp.BAND_HI + 0.1)[0] == "NARROW"


def test_falsifier_points_the_opposite_way_from_the_prediction():
    """A wide prediction is falsified by failing to certify, a narrow one by certifying.
    If both said the same thing the experiment could not come out against us."""
    assert "FAILS to certify" in fp.falsifier("WIDE")
    assert "certifies 8x binarization anyway" in fp.falsifier("NARROW")


def _write_width(tmp_path, label, pct):
    p = tmp_path / "usable_width.json"
    p.write_text(json.dumps({label: {
        "d_nominal": 2560, "n_tokens": 152000, "k90_no_top1": 900,
        "usable_width_pct": pct, "lambda_top1_share": 0.41,
    }}))
    return p


def test_writes_prediction_naming_the_regime(tmp_path, monkeypatch, capsys):
    w = _write_width(tmp_path, "ck", 38.7)
    rule = tmp_path / "RULE.md"
    rule.write_text("# rule")
    out = tmp_path / "PRED.md"
    monkeypatch.setattr("sys.argv", ["x", "--label", "ck", "--rule", str(rule),
                                     "--out", str(out), "--width-json", str(w)])
    assert fp.main() == 0
    body = out.read_text()
    assert "WIDE branch" in body
    assert "38.7%" in body
    assert "CERTIFIES" in body


def test_refuses_to_overwrite_a_filed_prediction(tmp_path, monkeypatch):
    """The guard that matters most: re-running after the score is known must not refile."""
    w = _write_width(tmp_path, "ck", 80.3)
    rule = tmp_path / "RULE.md"
    rule.write_text("# rule")
    out = tmp_path / "PRED.md"
    out.write_text("ORIGINAL PREDICTION")
    monkeypatch.setattr("sys.argv", ["x", "--label", "ck", "--rule", str(rule),
                                     "--out", str(out), "--width-json", str(w)])
    assert fp.main() == 0
    assert out.read_text() == "ORIGINAL PREDICTION"


def test_missing_label_fails_loudly_rather_than_filing_a_blank(tmp_path, monkeypatch):
    """A typo'd label must not produce a prediction file; the campaign would then score
    against a document that says nothing, which reads as compliance."""
    w = _write_width(tmp_path, "ck", 50.0)
    rule = tmp_path / "RULE.md"
    rule.write_text("# rule")
    out = tmp_path / "PRED.md"
    monkeypatch.setattr("sys.argv", ["x", "--label", "typo", "--rule", str(rule),
                                     "--out", str(out), "--width-json", str(w)])
    assert fp.main() == 2
    assert not out.exists()


def test_missing_rule_file_fails_loudly(tmp_path, monkeypatch):
    w = _write_width(tmp_path, "ck", 50.0)
    out = tmp_path / "PRED.md"
    monkeypatch.setattr("sys.argv", ["x", "--label", "ck", "--rule", str(tmp_path / "nope.md"),
                                     "--out", str(out), "--width-json", str(w)])
    assert fp.main() == 2
    assert not out.exists()


def test_thresholds_match_the_committed_rule_text():
    """The constants here and the prose in the real RULE file must not drift apart: the
    script is only a faithful application of the rule if it uses the rule's own numbers."""
    rule = REPO / "runs" / "r1_cert" / "PREREGISTRATION_colembed4b_RULE.md"
    if not rule.exists():
        pytest.skip("rule file not in this checkout")
    text = rule.read_text()
    assert f"u < {fp.BAND_LO:g}%" in text
    assert f"u > {fp.BAND_HI:g}%" in text
    assert f"{fp.BAND_LO:g}% ≤ u ≤ {fp.BAND_HI:g}%" in text
