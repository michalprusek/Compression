"""Page-level random access over int8 multi-vector chunk caches.

`stream_search` caches embeddings as mv_<ci>_<lo>_<hi>.npz keyed by corpus ORDER —
subcorpora (scale-ladder points) must therefore select pages *inside* one cache
rather than build new caches. CorpusCache concatenates one or more cache dirs
(e.g. the 19k pooled corpus + an external distractor pool) into a single global
page index and serves per-page float32 tensors with padding rows stripped."""

from pathlib import Path

import numpy as np


class CorpusCache:
    def __init__(self, sources: list[Path]):
        self._chunks: list[tuple[int, int, Path]] = []  # (global_lo, global_hi, file)
        offset = 0
        for src in sources:
            files = sorted(Path(src).glob("mv_*.npz"))
            if not files:
                raise FileNotFoundError(f"no mv_*.npz in {src}")
            n_pages_src = 0
            for f in files:
                parts = f.stem.split("_")  # mv_00001_128_256
                lo, hi = int(parts[-2]), int(parts[-1])
                self._chunks.append((offset + lo, offset + hi, f))
                n_pages_src = hi  # files are sorted & contiguous; last file's hi = source page count
            offset += n_pages_src
        self.n_pages = offset

    def iter_pages(self, indices, device: str = "cpu"):
        """Yield (global_index, [T_real, D] float32 tensor) for each requested page,
        loading every chunk file at most once (indices are grouped by chunk)."""
        import torch

        want = sorted(int(i) for i in indices)
        pos = 0
        for lo, hi, f in self._chunks:
            here = []
            while pos < len(want) and want[pos] < hi:
                if want[pos] < lo:
                    raise IndexError(f"page {want[pos]} below chunk range {lo}")
                here.append(want[pos])
                pos += 1
            if not here:
                continue
            z = np.load(f, allow_pickle=False)
            x = z["q"].astype(np.float32) * z["scale"].astype(np.float32)
            t = torch.from_numpy(x).to(device)
            if str(z["kind"]) == "list":
                pages = list(torch.split(t, z["lens"].tolist()))
            else:  # padded [B, T, D]
                pages = list(t)
            for gi in here:
                page = pages[gi - lo]
                yield gi, page[page.norm(dim=-1) > 1e-6]
        if pos != len(want):
            raise IndexError(f"pages {want[pos:]} beyond n_pages={self.n_pages}")
