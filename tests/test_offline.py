import json

import numpy as np
import pytest
import torch

from bench.mvcomp.cache_index import CorpusCache
from bench.mvcomp.fde import FDEConfig
from bench.mvcomp.offline import (
    MethodSpec,
    bytes_per_page,
    load_artifacts,
    offline_search,
    write_run,
)
from tests.conftest import unit_rows
from tests.test_cache_index import _make_cache


def _queries(rng, n=4, d=16):
    return [unit_rows(5, d, rng) for _ in range(n)]


def _write_pca(path, d=16, seed=1):
    """Minimal PCA fit npz (mean [d], components [d, d]) for load_artifacts; the offline
    engine slices components[:, :pca_dim] itself."""
    r = np.random.default_rng(seed)
    comp, _ = np.linalg.qr(r.standard_normal((d, d)))
    np.savez(path, mean=r.standard_normal(d).astype(np.float32), components=comp.astype(np.float32))
    return str(path)


def exact_maxsim(q, pages, pad_floor=True):
    out = []
    for p in pages:
        sims = q @ p.T
        m = sims.max(dim=1).values
        if pad_floor:
            m = m.clamp_min(0)
        out.append(m.sum())
    return torch.stack(out)


def test_identity_spec_matches_exact_maxsim(tmp_path, rng):
    src, pages = _make_cache(tmp_path, "a", [4, 3])
    cc = CorpusCache([src])
    qs = _queries(rng)
    scores, idx = offline_search(cc, list(range(7)), qs, MethodSpec(name="full"), top_k=7)
    for qi, q in enumerate(qs):
        ref = exact_maxsim(q, pages)
        order = torch.argsort(ref, descending=True)
        assert list(idx[qi]) == [int(o) for o in order][:7] or torch.allclose(
            torch.as_tensor(scores[qi]), ref[order][:7], atol=0.05
        )


def test_page_subset_restricts_candidates(tmp_path, rng):
    src, _ = _make_cache(tmp_path, "a", [4, 3])
    cc = CorpusCache([src])
    subset = [1, 3, 5]
    _, idx = offline_search(cc, subset, _queries(rng), MethodSpec(name="full"), top_k=3)
    assert set(np.unique(idx)) <= {0, 1, 2}  # positions into `subset`


def test_fde_spec_runs_and_rescore_matches_exact_top1(tmp_path, rng):
    src, pages = _make_cache(tmp_path, "a", [8])
    cc = CorpusCache([src])
    qs = _queries(rng, n=2)
    spec = MethodSpec(name="fde", fde=FDEConfig(reps=8, ksim=3, dproj=None), fde_rescore=8)
    scores, idx = offline_search(cc, list(range(8)), qs, spec, top_k=8)
    for qi, q in enumerate(qs):
        ref_top1 = int(torch.argmax(exact_maxsim(q, pages)))
        assert int(idx[qi][0]) == ref_top1  # full-depth exact rescore == exact ranking


@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
)
def test_offline_search_device_robust_fde_and_full(tmp_path, rng, device):
    """offline_search(..., device=...) must not crash when doc pages land on
    `device` (e.g. cuda) while queries are built CPU-side: regression test for
    the FDE branch's `qf @ dmat.T` device mismatch (qf stayed CPU, dmat followed
    the doc pages onto `device`). Runs both the FDE (with fde_rescore, which
    round-trips through `_maxsim` with cuda pages) and the plain MaxSim ("full")
    paths, parametrized over cpu (+ cuda when available, e.g. on the GPU server)."""
    src, pages = _make_cache(tmp_path, "a", [8])
    cc = CorpusCache([src])
    qs = _queries(rng, n=2)

    fde_spec = MethodSpec(name="fde", fde=FDEConfig(reps=4, ksim=3, dproj=None), fde_rescore=4)
    scores, idx = offline_search(cc, list(range(8)), qs, fde_spec, top_k=4, device=device)
    assert scores.shape == (2, 4)
    assert idx.shape == (2, 4)

    fde_spec_full = MethodSpec(name="fde_full", fde=FDEConfig(reps=4, ksim=3, dproj=None))
    scores_f, idx_f = offline_search(cc, list(range(8)), qs, fde_spec_full, top_k=4, device=device)
    assert scores_f.shape == (2, 4)
    assert idx_f.shape == (2, 4)

    full_spec = MethodSpec(name="full")
    scores2, idx2 = offline_search(cc, list(range(8)), qs, full_spec, top_k=4, device=device)
    assert scores2.shape == (2, 4)
    assert idx2.shape == (2, 4)
    for qi, q in enumerate(qs):
        ref_top1 = int(torch.argmax(exact_maxsim(q, pages)))
        assert int(idx2[qi][0]) == ref_top1


def test_fde_rescore_keeps_pages_off_device_until_needed(tmp_path, rng, monkeypatch):
    """Regression test for a cuda OOM: the FDE+rescore branch used to store
    every corpus page directly in `kept_pages` on the compute device, so an
    8000-page cuda corpus of full-precision [T, D] token tensors would retain
    ~100GB of VRAM at once (see cache_index.py's `torch.from_numpy(x).to(device)`,
    which crashed once memory filled up). The fix stores kept pages via
    `.cpu()` and only moves each query's small `fde_rescore` candidate set
    back to the compute device right before `_maxsim`.

    We can't reproduce the OOM itself on a CPU-only test box, so instead
    assert the code path that prevents it actually runs: `Tensor.cpu()` must
    be called at least once per accumulated corpus page. Without the fix
    (`kept_pages[...] = page`, no `.cpu()`), the call count drops well below
    this floor (down to just the handful of unrelated `.cpu()` calls already
    made on queries/indices/scores elsewhere in `offline_search`/`_maxsim`)."""
    n_pages = 8
    src, _ = _make_cache(tmp_path, "a", [n_pages])
    cc = CorpusCache([src])
    qs = _queries(rng, n=2)
    spec = MethodSpec(name="fde", fde=FDEConfig(reps=4, ksim=3, dproj=None), fde_rescore=4)

    calls = {"n": 0}
    orig_cpu = torch.Tensor.cpu

    def counting_cpu(self, *a, **kw):
        calls["n"] += 1
        return orig_cpu(self, *a, **kw)

    monkeypatch.setattr(torch.Tensor, "cpu", counting_cpu)
    scores, idx = offline_search(cc, list(range(n_pages)), qs, spec, top_k=4, device="cpu")
    assert scores.shape == (2, 4)
    assert calls["n"] >= n_pages  # one `.cpu()` per kept page, at minimum


@pytest.mark.parametrize("spec_kind", ["pool", "stack"])
def test_transform_workers_identical_to_serial(tmp_path, rng, spec_kind):
    """Process-parallel doc-side transforms (transform_workers>0) must produce
    byte-for-byte identical scores/idx to the serial path — same apply_doc_pipeline
    on the same CPU inputs, deterministic scipy linkage. Covers a plain pool spec and
    a stack (PCA -> pool -> binary, which also round-trips the PCA artifact tensors
    through the spawn ProcessPool's initializer). Uses a small batch_pages so multiple
    batches flush, checking that stream order (hence top-k tie-breaking) is preserved.
    Runs the spawn context (default on macOS)."""
    src, _ = _make_cache(tmp_path, "a", [12, 9])  # 21 pages -> real pooling + multi-batch
    cc = CorpusCache([src])
    qs = _queries(rng, n=3)
    n = cc.n_pages
    if spec_kind == "pool":
        spec = MethodSpec(name="pool50", pool_ratios=(0.5,))
    else:
        spec = MethodSpec(
            name="stack", pool_ratios=(0.5,),
            pca_path=_write_pca(tmp_path / "pca.npz"), pca_dim=8, binary=True,
        )

    s0, i0 = offline_search(cc, list(range(n)), qs, spec, top_k=n, batch_pages=4, transform_workers=0)
    s2, i2 = offline_search(cc, list(range(n)), qs, spec, top_k=n, batch_pages=4, transform_workers=2)
    assert np.array_equal(i0, i2), "parallel transform changed the ranking order"
    assert np.array_equal(s0, s2), "parallel transform changed the scores"


def test_bytes_per_page_formulas(tmp_path):
    assert bytes_per_page(MethodSpec(name="full"), avg_tokens=100, d_native=128) == 100 * 128
    assert bytes_per_page(MethodSpec(name="b", binary=True), 100, 128) == 100 * 16
    assert bytes_per_page(MethodSpec(name="p", pool_ratios=(0.5,)), 100, 128) == 50 * 128
    spec = MethodSpec(name="f", fde=FDEConfig(reps=8, ksim=4, dproj=32))
    assert bytes_per_page(spec, 100, 128) == 8 * 16 * 32 * 2
    M = 8
    np.savez(tmp_path / "pq.npz", centroids=np.zeros((M, 4, 16), dtype=np.float32))
    spec = MethodSpec(name="q", pq_path=str(tmp_path / "pq.npz"))
    assert bytes_per_page(spec, 100, 128) == 100 * (M + 2)  # M code bytes + fp16 renorm scale


def test_write_run_layout(tmp_path):
    out = write_run(
        tmp_path, "20260710-000000_m_d_image_tag",
        query_uids=["q1"], doc_ids=["p1", "p2"],
        scores=np.array([[2.0, 1.0]]), idx=np.array([[1, 0]]),
        qrels_dict={"q1": {"p2": 1}}, meta={"method": "full"},
    )
    import pandas as pd

    df = pd.read_parquet(out / "run.parquet")
    assert list(df.columns) == ["query_uid", "doc_id", "rank", "score"]
    assert df.iloc[0].doc_id == "p2" and df.iloc[0]["rank"] == 1
    assert json.loads((out / "qrels.json").read_text()) == {"q1": {"p2": 1}}
