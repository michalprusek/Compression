import json

import yaml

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
