"""The battery's permutation count must travel with the battery.

The paper claims 10^5 permutations and a p-floor of 10^-5. scripts/r1_cert_tests.py defaults
to 10^4. A rebuild that forgets BENCH_CERT_NPERM therefore produces a battery whose p-values
bottom out an order of magnitude higher than the text says, and every verdict still looks
reasonable, so nothing complains. That happened. These guards make the artifact carry its own
spec and make the table generator check it.
"""

import json

import pytest


def test_table_generator_refuses_an_under_powered_battery(tmp_path, monkeypatch):
    import runpy
    (tmp_path / "runs" / "r1_cert").mkdir(parents=True)
    (tmp_path / "runs" / "r1_cert" / "noninferiority.json").write_text(json.dumps({
        "a/bin": {"p": 1e-4, "certified": True, "mean_deficit": 0.001},
        "_meta": {"n_perm": 10_000, "p_floor": 1e-4, "n_tests": 1},
    }))
    (tmp_path / "runs" / "r1_frontier.csv").write_text(
        "model,dataset,point,seed,method,fit_tag,tag_suffix,bytes_page,ndcg10\n")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="10.5|100000|permutations"):
        runpy.run_path(__import__("bench.paths", fromlist=["paths"]).REPO_ROOT
                       / "scripts" / "r1_gen_cert_table.py", run_name="__main__")


def test_the_paper_and_the_default_disagree_on_purpose():
    """A regression alarm: if the script's default ever becomes 10^5, this guard and its
    BENCH_CERT_NPERM ritual are dead weight and should be removed rather than left to rot."""
    import os
    import re

    from bench.paths import REPO_ROOT
    src = (REPO_ROOT / "scripts" / "r1_cert_tests.py").read_text()
    m = re.search(r'BENCH_CERT_NPERM",\s*([0-9_]+)\)', src)
    assert m, "the permutation default moved; this guard needs updating"
    assert int(m.group(1).replace("_", "")) == 10_000, (
        "the default changed -- re-check whether the BENCH_CERT_NPERM ritual is still needed")
    assert os.environ.get("BENCH_CERT_NPERM") in (None, "100000")


def test_committed_battery_declares_its_permutation_count():
    """The committed artifact must say what it was built with, or the paper's 10^5 claim rests
    on nobody having forgotten an environment variable."""
    from bench.paths import REPO_ROOT
    p = REPO_ROOT / "runs" / "r1_cert" / "noninferiority.json"
    if not p.exists():
        pytest.skip("battery not present in this checkout")
    meta = json.loads(p.read_text()).get("_meta")
    assert meta is not None, "battery carries no _meta: rebuild it with the current script"
    assert meta["n_perm"] >= 100_000, f"battery built at {meta['n_perm']} permutations"
