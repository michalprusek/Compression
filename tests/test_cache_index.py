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


def _write_padded_chunk(path, pages):  # mimic late_interaction._save_chunk "padded" kind
    """`_save_chunk`'s padded branch fires when the adapter hands back a single
    already-padded [B, T, D] torch.Tensor (rather than a list of ragged [T_i, D]
    tensors) -- e.g. a fixed-length page-image embedding. Build that [B, Tmax, D]
    tensor by zero-padding `pages` (variable real-token counts) up to the chunk's
    max, quantize it exactly like `_save_chunk` does, and save with no `lens` array
    (CorpusCache.iter_pages strips padding for this kind via the near-zero-norm
    check, not a stored length)."""
    tmax = max(len(p) for p in pages)
    d = pages[0].shape[-1]
    padded = torch.zeros(len(pages), tmax, d)
    for i, p in enumerate(pages):
        padded[i, : len(p)] = p
    x = padded.numpy()
    scale = np.abs(x).max(axis=-1, keepdims=True).astype(np.float32) / 127.0
    scale[scale == 0] = 1.0
    np.savez(path, kind="padded", q=np.round(x / scale).astype(np.int8), scale=scale.astype(np.float16))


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


def test_padded_kind_roundtrip_strips_padding(tmp_path, rng):
    """`_write_chunk`'s "list" kind covers every other test in this file; the
    "padded" [B, T, D] branch (real-world path for fixed-length image embeddings)
    is never exercised anywhere else. Pages here have deliberately different real
    token counts (3, 6, 2) so the chunk is zero-padded up to Tmax=6, and the
    shorter pages MUST have their trailing zero rows stripped back out by
    `CorpusCache.iter_pages`'s norm filter -- if stripping silently failed, the
    returned shape would be (6, d) for every page instead of each page's own
    real length, and the shape assertions below would catch it."""
    lens = [3, 6, 2]
    pages = [unit_rows(n, 16, rng) for n in lens]
    src = tmp_path / "padded"
    src.mkdir()
    _write_padded_chunk(src / f"mv_00000_0_{len(pages)}.npz", pages)

    cc = CorpusCache([src])
    assert cc.n_pages == len(pages)
    got = dict(cc.iter_pages(list(range(len(pages)))))
    for i, n in enumerate(lens):
        assert got[i].shape == (n, 16)  # padding rows stripped, not left at Tmax=6
        assert torch.allclose(got[i], pages[i], atol=0.02)  # int8 quantization tolerance


def _mk_chunk(d, lo, hi, dim=4, tmp=False):
    """One cache chunk in the on-disk (codes, scale) shape, optionally as an unfinished tmp."""
    import numpy as np
    n = hi - lo
    q = np.ones((n, 2, dim), dtype=np.int8)
    scale = np.ones((n, 2, 1), dtype=np.float16)
    name = f"mv_{lo // (hi - lo):05d}_{lo}_{hi}.npz"
    if tmp:
        name = name.replace(".npz", ".tmp.npz")
    np.savez(d / name, kind="padded", q=q, scale=scale)


def test_unfinished_tmp_chunk_is_not_read_as_a_chunk(tmp_path):
    """_save_chunk writes <name>.tmp.npz then renames, and that name matches mv_*.npz. Before
    this was handled, globbing a cache mid-write parsed '64.tmp' as an int and died."""
    from bench.mvcomp.cache_index import CorpusCache
    _mk_chunk(tmp_path, 0, 64)
    _mk_chunk(tmp_path, 64, 128, tmp=True)
    assert CorpusCache([tmp_path]).n_pages == 64


def test_a_gap_between_chunks_is_refused(tmp_path):
    """A missing middle chunk does not shorten the index, it shifts every later page onto the
    wrong document -- the failure mode that once cost this study four runs. Must raise."""
    import pytest
    from bench.mvcomp.cache_index import CorpusCache
    _mk_chunk(tmp_path, 0, 64)
    _mk_chunk(tmp_path, 128, 192)  # 64-128 missing
    with pytest.raises(FileNotFoundError, match="not contiguous"):
        CorpusCache([tmp_path])


def test_contiguous_chunks_still_load(tmp_path):
    """The guard must be a no-op on every cache that was already fine."""
    from bench.mvcomp.cache_index import CorpusCache
    for lo in (0, 64, 128):
        _mk_chunk(tmp_path, lo, lo + 64)
    assert CorpusCache([tmp_path]).n_pages == 192
