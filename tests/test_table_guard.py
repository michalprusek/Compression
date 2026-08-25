"""Pin scripts/r1_table_guard.py: a table generator may not silently drop an encoder.

Self-contained like test_cert_guards.py: it adds `scripts/` to sys.path itself and imports
nothing from the rest of the suite.

The situation it guards is real, not hypothetical. paper/tables/cert.tex and production.tex
were regenerated on kajman with a fifth encoder (NemoRet) whose runs are not in this
checkout's ledger or battery; r1_gen_cert_table.py and r1_paper_assets.py run here would
rewrite both as four-encoder tables and exit 0. The guard turns that into a refusal. It must
NOT fire on the harmless cases -- a first write, an identical rewrite, a table that grows,
or a label that changes its descriptive suffix -- or it would be worked around with the
override and protect nothing.
"""
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from r1_table_guard import FORCE_ENV, dropped_encoders, write_table  # noqa: E402

FIVE = ("ColEmbed (4096-d) & binary 8$\\times$ \\\\\n"
        "NemoRet (3072-d) & binary 8$\\times$ \\\\\n"
        "ColNomic (128-d) & EigQ-3 2.7$\\times$ \\\\\n")
FOUR = ("ColEmbed (4096-d) & binary 8$\\times$ \\\\\n"
        "ColNomic (128-d) & EigQ-3 2.7$\\times$ \\\\\n")


def test_a_regeneration_that_drops_an_encoder_is_refused(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv(FORCE_ENV, raising=False)
    tab = tmp_path / "cert.tex"
    tab.write_text(FIVE, encoding="utf-8")
    assert write_table(tab, FOUR) is False
    assert tab.read_text(encoding="utf-8") == FIVE, "the committed table must survive intact"
    out = capsys.readouterr().out
    assert "REFUSED cert.tex" in out and "NemoRet" in out and FORCE_ENV in out


def test_the_override_is_explicit_and_named_in_the_refusal(tmp_path, monkeypatch):
    monkeypatch.setenv(FORCE_ENV, "1")
    tab = tmp_path / "cert.tex"
    tab.write_text(FIVE, encoding="utf-8")
    assert write_table(tab, FOUR) is True
    assert tab.read_text(encoding="utf-8") == FOUR


def test_first_write_identical_rewrite_and_growth_all_pass(tmp_path, monkeypatch):
    monkeypatch.delenv(FORCE_ENV, raising=False)
    tab = tmp_path / "production.tex"
    assert write_table(tab, FOUR) is True            # nothing committed yet
    assert write_table(tab, FOUR) is True            # identical
    assert write_table(tab, FIVE) is True            # grows by an encoder
    assert tab.read_text(encoding="utf-8") == FIVE


def test_a_variant_row_is_its_own_encoder_but_a_descriptive_suffix_is_not():
    # ColEmbed-d128 is a separate row in cert.tex; losing it is a drop.
    assert dropped_encoders("ColEmbed (4096-d)\nColEmbed-d128\n",
                            "ColEmbed (4096-d)\n") == {"ColEmbed-d128"}
    # production.tex writes "ColEmbed-8B (CC-BY-NC)"; cert.tex writes "ColEmbed (4096-d)".
    # Relabelling between the two conventions must not read as an encoder vanishing.
    assert dropped_encoders("ColEmbed-8B (CC-BY-NC) & full\n",
                            "ColEmbed (4096-d) & full\n") == set()
    assert dropped_encoders("NemoRet-4B (non-comm.) & full\n",
                            "NemoRet (3072-d) & binary\n") == set()


def test_the_cert_generator_never_shrinks_the_committed_table(tmp_path, monkeypatch, capsys):
    """End to end, in a sandbox: r1_gen_cert_table.main() run against a copy of the committed
    cert.tex and this checkout's evidence either refuses (exit 1, file byte-identical) or
    writes a table naming every encoder the committed one names. Today it refuses (the
    battery here has no NemoRet tests); the day the rows land it writes; a third outcome --
    a quietly shrunken table -- is the bug. Needs the paper worktree; skips without it."""
    committed = ROOT / "paper" / "tables" / "cert.tex"
    if not committed.exists():
        pytest.skip("paper worktree not checked out at ./paper")
    (tmp_path / "runs" / "r1_cert").mkdir(parents=True)
    (tmp_path / "paper" / "tables").mkdir(parents=True)
    shutil.copy(ROOT / "runs" / "r1_frontier.csv", tmp_path / "runs")
    shutil.copy(ROOT / "runs" / "r1_cert" / "noninferiority.json", tmp_path / "runs" / "r1_cert")
    shutil.copy(committed, tmp_path / "paper" / "tables")
    before = committed.read_text(encoding="utf-8")
    monkeypatch.delenv(FORCE_ENV, raising=False)
    monkeypatch.chdir(tmp_path)
    import r1_gen_cert_table  # noqa: E402  (relative paths inside; hence the chdir)
    try:
        r1_gen_cert_table.main()
    except SystemExit as e:
        assert e.code == 1, "a refusal must fail the run"
        assert "REFUSED cert.tex" in capsys.readouterr().out
        assert (tmp_path / "paper" / "tables" / "cert.tex").read_text(encoding="utf-8") == before
    else:
        after = (tmp_path / "paper" / "tables" / "cert.tex").read_text(encoding="utf-8")
        assert dropped_encoders(before, after) == set()
