import json
from pathlib import Path

import yaml

from bench import paths
from bench.mvcomp.cache_index import CorpusCache
from bench.mvcomp.offline import MethodSpec
from scripts.r1_grid import expand_grid, run_grid
from tests.conftest import unit_rows
from tests.test_cache_index import _make_cache


def test_expand_grid_counts_and_names():
    grid = yaml.safe_load(open("configs/r1_grid.yaml"))
    specs = expand_grid(grid, family="4096")
    names = [s.name for s in specs]
    assert "full" in names
    assert len(names) == len(set(names))  # unique names
    assert any(s.fde is not None and s.fde_rescore == 20 for s in specs)
    assert any(s.binary and s.binary_query for s in specs)
    assert 25 <= len(specs) <= 40


def test_expand_grid_128_family_unique_and_fit_tag_threaded():
    grid = yaml.safe_load(open("configs/r1_grid.yaml"))
    specs = expand_grid(grid, family="128", fit_tag="vidore2000")
    names = [s.name for s in specs]
    assert names[0] == "full" and len(names) == len(set(names))
    # fit_tag flows into every artifact path (fit-transfer ablation)
    pca_specs = [s for s in specs if s.pca_path]
    assert pca_specs and all("vidore2000" in s.pca_path for s in pca_specs)
    assert any(s.pq_path and "vidore2000" in s.pq_path for s in specs)


def test_expand_grid_fit_paths_resolve_via_index_dir():
    # offline._load_npz resolves relative strings against REPO_ROOT, but on kajman
    # DATA_ROOT (BENCH_DATA_ROOT=/data) diverges from the repo — fit artifact paths
    # must therefore be absolute and rooted at paths.INDEX_DIR.
    grid = yaml.safe_load(open("configs/r1_grid.yaml"))
    for family in ("4096", "128"):
        specs = expand_grid(grid, family=family, fit_tag="corpusA")
        art_paths = [p for s in specs for p in (s.pca_path, s.pq_path) if p]
        assert art_paths
        for p in art_paths:
            assert Path(p).is_absolute()
            assert p.startswith(str(paths.INDEX_DIR))
            assert "_r1_fits/corpusA" in p


def test_run_grid_writes_runs_meta_and_skips_on_rerun(tmp_path, rng):
    # synthetic full-precision cache (no GPU): 10 pages of 16-d unit token vectors
    src, _pages = _make_cache(tmp_path, "corp", [5, 5], d=16)
    cache = CorpusCache([src])
    n = cache.n_pages
    doc_ids = [f"p{i}" for i in range(n)]
    page_indices = list(range(n))
    uids = ["q0", "q1"]
    q_embs = [unit_rows(4, 16, rng) for _ in uids]
    qrels_dict = {"q0": {"p0": 1, "p1": 1}, "q1": {"p7": 1}}
    specs = [
        MethodSpec(name="full"),
        MethodSpec(name="bin", binary=True),
        MethodSpec(name="pool50", pool_ratios=(0.5,)),
    ]
    runs = tmp_path / "runs"
    common = dict(
        cache=cache, page_indices=page_indices, doc_ids=doc_ids, uids=uids, q_embs=q_embs,
        specs=specs, qrels_dict=qrels_dict, runs_dir=runs, model="m", dataset="d",
        point="all", seed="s0", fit_tag="t", d_native=16, avg_tokens=6.0, top_k=n,
    )

    res = run_grid(ts="20260101-000000", **common)
    assert len(res) == 3
    run_dirs = list(runs.iterdir())
    assert {d.name for d in run_dirs} == {
        "20260101-000000_m_d_image_r1_all_s0_full",
        "20260101-000000_m_d_image_r1_all_s0_bin",
        "20260101-000000_m_d_image_r1_all_s0_pool50",
    }
    for d in run_dirs:
        assert (d / "run.parquet").exists()
        meta = json.loads((d / "meta.json").read_text())
        assert meta["point"] == "all" and meta["seed"] == "s0" and meta["fit_tag"] == "t"
        assert meta["model"] == "m" and meta["dataset"] == "d"
        assert meta["bytes_per_page"] > 0 and meta["avg_tokens"] == 6.0
        assert meta["method"] == meta["spec"]["name"]

    # resumable: a rerun with a new timestamp writes nothing new and skips all three
    res2 = run_grid(ts="20260202-000000", **common)
    assert res2 == []
    assert len(list(runs.iterdir())) == 3

    # a PARTIAL dir (crash between mkdir and writes -> no meta.json) must NOT be skipped:
    # simulate by dropping bin's meta.json; the rerun redoes ONLY bin, under a fresh
    # timestamp (write_run makes a new dir, so no collision with the partial one)
    (runs / "20260101-000000_m_d_image_r1_all_s0_bin" / "meta.json").unlink()
    res3 = run_grid(ts="20260303-000000", **common)
    assert [r["method"] for r in res3] == ["bin"]
    fresh = runs / "20260303-000000_m_d_image_r1_all_s0_bin"
    assert (fresh / "meta.json").exists() and (fresh / "run.parquet").exists()
    assert len(list(runs.iterdir())) == 4  # partial dir left in place + fresh completed one


def test_run_grid_tag_suffix_avoids_skip_glob_collision(tmp_path, rng):
    # fit-transfer ablation: same (point, seed, method) as an existing base run but a
    # FOREIGN --fit-tag. Without --tag-suffix these would collide with the base run's
    # skip-glob and get silently skipped; --tag-suffix must keep them disjoint.
    src, _pages = _make_cache(tmp_path, "corp", [5, 5], d=16)
    cache = CorpusCache([src])
    n = cache.n_pages
    doc_ids = [f"p{i}" for i in range(n)]
    page_indices = list(range(n))
    uids = ["q0", "q1"]
    q_embs = [unit_rows(4, 16, rng) for _ in uids]
    qrels_dict = {"q0": {"p0": 1, "p1": 1}, "q1": {"p7": 1}}
    specs = [MethodSpec(name="full"), MethodSpec(name="bin", binary=True)]
    runs = tmp_path / "runs"
    common = dict(
        cache=cache, page_indices=page_indices, doc_ids=doc_ids, uids=uids, q_embs=q_embs,
        specs=specs, qrels_dict=qrels_dict, runs_dir=runs, model="m", dataset="d",
        point="all", seed="s0", d_native=16, avg_tokens=6.0, top_k=n,
    )

    # base run, native fit-tag
    base = run_grid(ts="20260101-000000", fit_tag="d", **common)
    assert len(base) == 2
    assert {d.name for d in runs.iterdir()} == {
        "20260101-000000_m_d_image_r1_all_s0_full",
        "20260101-000000_m_d_image_r1_all_s0_bin",
    }

    # fit-transfer run, foreign fit-tag + tag_suffix: must NOT skip against the base run
    transfer = run_grid(ts="20260202-000000", fit_tag="foreign", tag_suffix="foreign", **common)
    assert len(transfer) == 2
    assert {r["method"] for r in transfer} == {"full", "bin"}

    expected_dirs = {
        "20260101-000000_m_d_image_r1_all_s0_full",
        "20260101-000000_m_d_image_r1_all_s0_bin",
        "20260202-000000_m_d_image_r1_all_s0_full_foreign",
        "20260202-000000_m_d_image_r1_all_s0_bin_foreign",
    }
    assert {d.name for d in runs.iterdir()} == expected_dirs

    for name in ("20260202-000000_m_d_image_r1_all_s0_full_foreign",
                 "20260202-000000_m_d_image_r1_all_s0_bin_foreign"):
        meta = json.loads((runs / name / "meta.json").read_text())
        assert meta["fit_tag"] == "foreign"
        assert meta["tag_suffix"] == "foreign"

    # a further rerun with the same tag_suffix must skip (resumability preserved)
    rerun = run_grid(ts="20260303-000000", fit_tag="foreign", tag_suffix="foreign", **common)
    assert rerun == []
    assert len(list(runs.iterdir())) == 4


def test_every_grid_family_expands_and_campaign_only_lists_resolve():
    """Every family in r1_grid.yaml expands, and each campaign's --only names exist in it.

    Both halves of this caught a real bug when the 2560 and 4096f families were added for the
    C19 campaign, and both bugs were of the kind that surfaces only at the scoring stage --
    hours of embedding later, on a machine one is not watching:

      * `stacks: [{pool: 0.5, ...}]` raised "float object is not iterable" inside _pool_tag,
        because `pool` is a LIST of successive ratios and a scalar is not one;
      * a family without `fde: []` raised KeyError, because expand_grid indexes f["fde"]
        unconditionally rather than treating the section as optional.

    A --only name that does not exist in its family is the same class of failure: r1_grid would
    run, match nothing, and write no runs, which reads as "already done" rather than as an error.
    """
    repo_root = Path(__file__).resolve().parents[1]
    grid = yaml.safe_load((repo_root / "configs" / "r1_grid.yaml").read_text())

    # What each C19 chain passes as --only, keyed by the family its encoder dispatches to.
    campaign_only = {
        "2560": "full,bin,bin-pca256,pca320,pcapq256m64,stack-pool50-pca256-m64,pool50",
        "128": "full,bin,pca64,pcapq64m16,pool50,pool25",
    }
    # _c20_slides.sh (the third corpus) passes one list per family; each must expand too.
    c20_only = {
        "128": "full,bin,pca64,pcapq64m16,pool50,pool33,pool25",
        "2560": "full,bin,bin-pca256,pca320,pcapq256m64,stack-pool50-pca256-m64,pool50,pool33,pool25",
        "3072": "full,bin,pca384,pcapq256m64,stack-pool50-pca256-m64,pool50,pool33,pool25",
        "4096": "full,bin,bin-pca256,pca512,pcapq256m64,stack-pool50-pca256-m64,pool50,pool33,pool25",
    }
    for fam, only in c20_only.items():
        campaign_only[fam] = campaign_only.get(fam, "") + ("," if fam in campaign_only else "") + only

    for family in grid["families"]:
        specs = expand_grid(grid, family, fit_tag="FIT")
        assert specs, f"family {family} expanded to nothing"
        names = {s.name for s in specs}
        assert len(names) == len(specs), f"family {family} has duplicate spec names"

    for family, only in campaign_only.items():
        names = {s.name for s in expand_grid(grid, family, fit_tag="FIT")}
        missing = [n for n in only.split(",") if n not in names]
        assert not missing, f"family {family}: --only names absent from the grid: {missing}"
