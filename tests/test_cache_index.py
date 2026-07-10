import numpy as np
import torch

from bench.mvcomp.cache_index import CorpusCache
from tests.conftest import unit_rows


def _write_chunk(path, pages):  # mimic late_interaction._save_chunk "list" kind
    lens = np.array([len(p) for p in pages], dtype=np.int32)
    x = torch.cat(pages).numpy()
    scale = np.abs(x).max(axis=-1, keepdims=True).astype(np.float32) / 127.0
    scale[scale == 0] = 1.0
    np.savez(path, kind="list", q=np.round(x / scale).astype(np.int8), scale=scale.astype(np.float16), lens=lens)


def _make_cache(tmp_path, name, page_counts, d=16, seed=0):
    rng = np.random.default_rng(seed)
    src = tmp_path / name
    src.mkdir()
    pages, lo = [], 0
    for ci, n in enumerate(page_counts):
        chunk = [unit_rows(int(t), d, rng) for t in rng.integers(3, 9, size=n)]
        _write_chunk(src / f"mv_{ci:05d}_{lo}_{lo + n}.npz", chunk)
        pages += chunk
        lo += n
    return src, pages


def test_page_count_and_roundtrip(tmp_path, rng):
    src, pages = _make_cache(tmp_path, "a", [3, 2])
    cc = CorpusCache([src])
    assert cc.n_pages == 5
    got = dict(cc.iter_pages([0, 4]))
    for i in (0, 4):
        assert got[i].shape == pages[i].shape
        assert torch.allclose(got[i], pages[i], atol=0.02)  # int8 quantization tolerance


def test_multi_source_offsets(tmp_path, rng):
    src_a, pages_a = _make_cache(tmp_path, "a", [3], seed=1)
    src_b, pages_b = _make_cache(tmp_path, "b", [2, 2], seed=2)
    cc = CorpusCache([src_a, src_b])
    assert cc.n_pages == 7
    got = dict(cc.iter_pages([2, 3, 6]))
    assert torch.allclose(got[3], pages_b[0], atol=0.02)  # first page of source b
    assert torch.allclose(got[6], pages_b[3], atol=0.02)
