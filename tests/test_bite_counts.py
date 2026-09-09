"""Pin the convention-versus-certificate counts, which are four numbers in the paper's abstract.

The selection in scripts/r1_bite_counts.py has one clause its own docstring calls load-bearing:
a row with an empty `mean_diff` was never tested, and its `sig_below_full` / `noninferior`
columns then both read False -- byte-identical to "the conventional test passed it and our
certificate refused it". On the committed ledger 23 of 180 high-power rows are untested, and
every one of them would be counted as a refusal without that clause. The paper's high-power
refusal count is the difference between 0 and 23, so deleting one boolean from `tally` changes
a headline claim and nothing else would notice.

The second test is a golden pin against the committed ledger. It exists because these numbers
were once taken by hand on a ledger that has since been rebuilt, which is how they stopped
reproducing in the first place.
"""
import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from r1_bite_counts import LEDGER, DEEP_POINTS, HIGH_CELLS, margin_sensitivity, mde_range, select, tally  # noqa: E402

HIGH = ("vidore_v3", "all")


def _row(method, mean_diff, sig, nonin, mde="0.02"):
    """One ledger row, with only the columns the selection reads."""
    return {"model": "m", "dataset": HIGH[0], "point": HIGH[1], "method": method,
            "tag_suffix": "", "seed": "s0", "mean_diff": mean_diff, "mde": mde,
            "sig_below_full": sig, "noninferior": nonin}


def test_untested_rows_are_not_counted_as_refusals():
    rows = [
        _row("a", "0.02", "False", "False"),          # tested: convention passes, we refuse
        _row("b", "", "False", "False", mde=""),      # NEVER TESTED -- the trap
        _row("c", "0.001", "False", "True"),          # tested: both agree it is fine
        _row("d", "0.05", "True", "False"),           # tested: convention finds a difference
    ]
    tested, ns, refused, over, *_ = tally("fixture", select(rows, lambda r: True))
    assert tested == 3, "an untested row was counted as a configuration"
    assert ns == 2
    assert refused == 1, (
        "an untested row was counted as a refusal -- this is the defect that turned the "
        "paper's true high-power refusal count of 0 into a claimed 3")
    assert over == 1


def test_a_row_with_no_verdict_columns_at_all_is_still_excluded():
    """Belt and braces: the guard keys on mean_diff, so a row that is missing the verdict
    columns entirely must not slip through on a truthy default."""
    rows = [_row("a", "0.02", "False", "False"),
            {"model": "m", "dataset": HIGH[0], "point": HIGH[1], "method": "b",
             "tag_suffix": "", "seed": "s0", "mean_diff": "", "mde": "",
             "sig_below_full": "", "noninferior": ""}]
    tested, _, refused, _, *_ = tally("fixture", select(rows, lambda r: True))
    assert tested == 1 and refused == 1


def test_baselines_from_other_families_are_excluded():
    """dense* and fde* are not compressed recipes. Counting them was the second reason the
    published figures did not reproduce: 410 and 5.0 come back only with FDE in."""
    rows = [_row("bin", "0.02", "False", "False"),
            _row("dense", "0.02", "False", "False"),
            _row("fde-r16k5p64", "0.02", "False", "False")]
    tested, _, _, _, *_ = tally("fixture", select(rows, lambda r: True))
    assert tested == 1


def test_seed_is_part_of_the_dedup_key_because_the_unit_is_evaluations():
    """The paper reports evaluations AND distinct recipes, so two seeds of one recipe are two
    evaluations. Dropping seed from the key would silently collapse them."""
    rows = [_row("bin", "0.02", "False", "False") | {"seed": "s0"},
            _row("bin", "0.03", "False", "False") | {"seed": "s1"}]
    assert len(select(rows, lambda r: True)) == 2



def _paper_macro(name):
    """What paper/tables/numbers.tex actually typesets for a macro, or None if unavailable."""
    import re
    src = Path(__file__).resolve().parents[1] / "paper" / "tables" / "numbers.tex"
    if not src.exists():
        return None
    m = re.search(r"\\newcommand\{?\\" + name + r"\}?\{([^}]*)\}", src.read_text())
    return m.group(1) if m else None

@pytest.mark.skipif(not LEDGER.exists(), reason="ledger not present")
def test_the_shipped_counts_still_reproduce_from_the_committed_ledger():
    rows = list(csv.DictReader(LEDGER.open()))
    sweep = select(rows, lambda r: r["dataset"] == "vidore_v3" and r["point"] in DEEP_POINTS)
    high = select(rows, lambda r: (r["dataset"], r["point"]) in HIGH_CELLS)

    # These pins are the numbers Sec. 4 prints. They were stale for two rounds: the ledger
    # rebuild of 2026-09-07 regenerated every macro in numbers.tex and left the pins behind, so
    # the suite failed on the FIRST assert and the three below it never ran at all. A pin that
    # trails the paper is worse than no pin -- it fails for the wrong reason and trains you to
    # skip the suite. Hence _paper_macro below: where the paper source is available the pin is
    # checked against what the paper actually typesets, so the two cannot drift apart again.
    assert tally("sweep", sweep)[:4] == (1249, 1053, 895, 566), "the size-sweep counts moved"
    assert tally("high", high)[:4] == (401, 97, 0, 0), (
        "the high-power counts moved; the refusal count in particular is a paper claim")

    hp = [r for r in high if (r["mean_diff"] or "").strip()]
    assert margin_sensitivity(hp) == [(0.005, 62), (0.01, 140), (0.02, 241)]

    # The paper lives in its own repository and is gitignored here, so this half is a bonus
    # check when it happens to be present, never a requirement.
    for macro, value in (("biteDeepN", 1249), ("biteDeepNS", 1053), ("biteDeepRef", 895),
                         ("biteDeepOver", 566), ("biteWideN", 401), ("biteWideNS", 97),
                         ("certAtHalf", 62), ("certAtDelta", 140), ("certAtDouble", 241)):
        printed = _paper_macro(macro)
        if printed is not None:
            assert printed == str(value), (
                f"the paper typesets \\{macro}{{{printed}}} but the ledger yields {value}")

    lo, mid, hi = mde_range(sweep)
    assert (round(lo, 1), round(mid, 1), round(hi, 1)) == (0.6, 2.6, 10.9), (
        "the MDE range moved; Sec. 4 and Limitations both quote it")


def test_truncation_rungs_and_fp16_twins_are_not_configurations():
    """A dose-response rung (<model>-f<width>) or a substrate twin (<model>-fp16) is not a
    recipe on a released encoder; counting it inflates every high-power count. The -d128
    truncation control is a paper checkpoint and stays."""
    rows = [_row("bin", "0.02", "False", "False") | {"model": "nemotron-colembed-v2-4b"},
            _row("bin", "0.02", "False", "False") | {"model": "nemotron-colembed-v2-4b-f1280"},
            _row("bin", "0.02", "False", "False") | {"model": "nemotron-colembed-v2-4b-fp16"},
            _row("bin", "0.02", "False", "False") | {"model": "nemotron-colembed-v2-8b-d128"}]
    kept = {r["model"] for r in select(rows, lambda r: True)}
    assert kept == {"nemotron-colembed-v2-4b", "nemotron-colembed-v2-8b-d128"}
