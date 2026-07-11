import json

from bench.mvcomp.cache_index import CorpusCache
from bench.mvcomp.offline import MethodSpec
from scripts.r1_latency import run_latency_grid
from tests.conftest import unit_rows
from tests.test_cache_index import _make_cache


def test_run_latency_grid_writes_json_and_skips_on_rerun(tmp_path, rng):
    src, _pages = _make_cache(tmp_path, "corp", [5, 5], d=16)
    cache = CorpusCache([src])
    page_indices = list(range(cache.n_pages))
    queries = [unit_rows(4, 16, rng) for _ in range(3)]
    specs = [MethodSpec(name="full"), MethodSpec(name="bin", binary=True)]
    latency_dir = tmp_path / "r1_latency"

    results = run_latency_grid(
        cache=cache, page_indices=page_indices, queries=queries, specs=specs,
        latency_dir=latency_dir, model="m", dataset="d", point="all", seed="s0",
        device="cpu", n_warmup=1, n_measure=3,
    )
    assert [r["method"] for r in results] == ["full", "bin"]

    for method in ("full", "bin"):
        out = latency_dir / f"m_d_all_s0_{method}_cpu.json"
        assert out.exists()
        records = json.loads(out.read_text())
        assert isinstance(records, list) and len(records) == 1  # a bare dict would
        # silently list.extend() over its keys in r1_frontier.py's load_latency
        rec = records[0]
        assert rec["model"] == "m" and rec["dataset"] == "d" and rec["point"] == "all"
        assert rec["seed"] == "s0" and rec["method"] == method and rec["device"] == "cpu"
        assert rec["median_ms"] > 0 and rec["p95_ms"] >= rec["median_ms"]
        assert rec["n_pages"] == cache.n_pages
        assert rec["n_warmup"] == 1 and rec["n_measure"] == 3

    jsonl = latency_dir / "latency.jsonl"
    assert jsonl.exists()
    lines = jsonl.read_text().strip().splitlines()
    assert len(lines) == 2
    for line in lines:
        json.loads(line)  # each line independently parseable (JSON Lines, not one array)

    # resumable: rerun with a fresh spec list writes nothing new and appends nothing
    results2 = run_latency_grid(
        cache=cache, page_indices=page_indices, queries=queries, specs=specs,
        latency_dir=latency_dir, model="m", dataset="d", point="all", seed="s0",
        device="cpu", n_warmup=1, n_measure=3,
    )
    assert results2 == []
    assert jsonl.read_text().strip().splitlines() == lines
