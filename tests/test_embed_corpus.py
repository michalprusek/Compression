import numpy as np

from bench.mvcomp.cache_index import CorpusCache
from scripts.r1_embed_corpus import embed_corpus
from tests.conftest import unit_rows


class _FakeAdapter:
    """Stands in for a real EmbeddingAdapter: `embed_images` returns a fixed-shape random
    list of per-page token tensors (mimics a maxsim adapter's ragged multi-vector output)
    and records every call so tests can assert which/how-many pages were actually embedded
    (resume + sharding must not re-embed cached or foreign-shard pages)."""

    def __init__(self, d=8, seed=0):
        self.d = d
        self.rng = np.random.default_rng(seed)
        self.calls: list[list[str]] = []

    def embed_images(self, image_paths: list[str]):
        self.calls.append(list(image_paths))
        lens = self.rng.integers(3, 9, size=len(image_paths))
        return [unit_rows(int(t), self.d, self.rng) for t in lens]

    @property
    def n_calls(self) -> int:
        return len(self.calls)

    @property
    def n_embedded_pages(self) -> int:
        return sum(len(c) for c in self.calls)


def _payloads(n: int) -> list[str]:
    return [f"page_{i:04d}.png" for i in range(n)]


def _n_chunks(n_pages: int, chunk_size: int) -> int:
    return (n_pages + chunk_size - 1) // chunk_size


def test_full_coverage_and_naming_matches_corpus_cache(tmp_path):
    """One shard, no pre-existing cache: every chunk gets embedded and named
    mv_<ci>_<lo>_<hi>.npz; CorpusCache must load the result back with n_pages ==
    len(payloads) (the exact contract `late_interaction`/`CorpusCache` consumers rely on)."""
    payloads = _payloads(23)
    cache_dir = tmp_path / "cache"
    adapter = _FakeAdapter()

    n_embedded, n_skipped = embed_corpus(adapter, payloads, cache_dir, chunk_size=5)

    assert n_skipped == 0
    assert n_embedded == _n_chunks(len(payloads), 5) == 5
    assert adapter.n_embedded_pages == len(payloads)

    files = sorted(cache_dir.glob("mv_*.npz"))
    assert len(files) == 5
    expected_names = [f"mv_{ci:05d}_{lo}_{min(lo + 5, 23)}.npz" for ci, lo in enumerate(range(0, 23, 5))]
    assert [f.name for f in files] == expected_names

    cc = CorpusCache([cache_dir])
    assert cc.n_pages == len(payloads)
    got = dict(cc.iter_pages(range(len(payloads))))
    assert set(got) == set(range(len(payloads)))


def test_sharding_disjoint_and_complete(tmp_path):
    """Two shards writing into the SAME cache_dir must each touch a disjoint set of chunks
    and together cover every chunk exactly once -- no chunk embedded twice, none missed."""
    payloads = _payloads(37)
    chunk_size = 4
    cache_dir = tmp_path / "cache"
    n_chunks = _n_chunks(len(payloads), chunk_size)

    adapter0 = _FakeAdapter(seed=1)
    adapter1 = _FakeAdapter(seed=2)
    n0, skip0 = embed_corpus(adapter0, payloads, cache_dir, chunk_size, shard=0, n_shards=2)
    n1, skip1 = embed_corpus(adapter1, payloads, cache_dir, chunk_size, shard=1, n_shards=2)

    assert skip0 == 0 and skip1 == 0
    assert n0 + n1 == n_chunks  # every chunk processed exactly once across the two shards

    ci_shard0 = {i for i in range(n_chunks) if i % 2 == 0}
    ci_shard1 = {i for i in range(n_chunks) if i % 2 == 1}
    assert n0 == len(ci_shard0)
    assert n1 == len(ci_shard1)
    assert ci_shard0.isdisjoint(ci_shard1)  # disjointness is definitional (i % 2) but assert it anyway

    files = sorted(cache_dir.glob("mv_*.npz"))
    assert len(files) == n_chunks  # completeness: union covers every chunk, none written twice

    cc = CorpusCache([cache_dir])
    assert cc.n_pages == len(payloads)


def test_resume_skips_already_cached_chunks(tmp_path):
    """A second invocation over the same cache_dir must not re-embed any page: every chunk
    file from the first run already exists, so the fake adapter should record zero calls."""
    payloads = _payloads(19)
    cache_dir = tmp_path / "cache"

    adapter_first = _FakeAdapter(seed=3)
    n_embedded_first, n_skipped_first = embed_corpus(adapter_first, payloads, cache_dir, chunk_size=6)
    assert n_skipped_first == 0
    assert n_embedded_first == _n_chunks(len(payloads), 6)

    adapter_second = _FakeAdapter(seed=4)
    n_embedded_second, n_skipped_second = embed_corpus(adapter_second, payloads, cache_dir, chunk_size=6)

    assert n_embedded_second == 0
    assert n_skipped_second == _n_chunks(len(payloads), 6)
    assert adapter_second.n_calls == 0  # resumed: no embed_images call at all on the rerun

    cc = CorpusCache([cache_dir])
    assert cc.n_pages == len(payloads)


def test_partial_resume_only_embeds_missing_chunks(tmp_path):
    """If some chunk files already exist (e.g. a crashed prior run) and others don't, only
    the missing ones should trigger embed_images -- and with the exact page slice expected."""
    payloads = _payloads(15)
    chunk_size = 5
    cache_dir = tmp_path / "cache"

    # pre-populate chunk 0 (pages 0-5) only, via a first full-shard run restricted with n_shards
    # trick: embed just chunk index 0 by using a 3-shard split and taking shard 0's chunk(s)
    seed_adapter = _FakeAdapter(seed=5)
    embed_corpus(seed_adapter, payloads, cache_dir, chunk_size, shard=0, n_shards=3)
    pre_existing = sorted(p.name for p in cache_dir.glob("mv_*.npz"))
    assert pre_existing  # sanity: something was pre-populated

    adapter = _FakeAdapter(seed=6)
    n_embedded, n_skipped = embed_corpus(adapter, payloads, cache_dir, chunk_size)

    n_chunks = _n_chunks(len(payloads), chunk_size)
    assert n_skipped == len(pre_existing)
    assert n_embedded == n_chunks - len(pre_existing)
    # every embed_images call operated on the expected [lo:hi) slice of payloads
    embedded_paths = {p for call in adapter.calls for p in call}
    already_cached_paths = set()
    for name in pre_existing:
        _, ci, lo, hi = name.removesuffix(".npz").split("_")
        already_cached_paths.update(payloads[int(lo):int(hi)])
    assert embedded_paths == set(payloads) - already_cached_paths

    cc = CorpusCache([cache_dir])
    assert cc.n_pages == len(payloads)
