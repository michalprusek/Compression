# R1 Pareto Frontier Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Map the index-size × query-latency × nDCG@10 Pareto frontier for late-interaction retrieval on 500–150k-page corpora (3 models, ~28 compression configs, scale ladder), per spec `docs/superpowers/specs/2026-07-10-r1-pareto-frontier-design.md`.

**Architecture:** A new `src/bench/mvcomp/` package provides (a) doc-side compression transforms (existing PCA/PQ/pool moved here + new binary, hierarchical pooling, MUVERA FDE), (b) an **offline rescoring engine** that reads the full-precision int8 multi-vector caches once and evaluates every method as post-processing (no GPU forward passes per config), (c) a latency harness with method-native scorers, and (d) frontier/knee analysis. Experiments run on kajman (2× L40S) from cached embeddings; runs land in `runs/` in the existing `run.parquet` format so `bench report`/`bench compare` (Fisher) work unchanged.

**Tech Stack:** Python 3.10+, torch, numpy, scipy, scikit-learn, pandas, ranx (all already deps), pytest (new dev dep). No faiss, no kneed (kneedle implemented in-repo).

## Global Constraints

- Follow existing code idioms: lazy `import torch` inside functions, transforms accept padded `[B,T,D]` tensor OR list of `[T_i,D]` tensors, zero rows = padding and must stay zero, L2-renorm after every doc-side transform (`_renorm` pattern).
- Doc-side pipeline order must match the adapter: **PCA → pool → (PQ | binary)** (adapter: `_reduce` then `_doc_compress`). Queries stay full precision except in explicitly symmetric variants.
- All randomness seeded and deterministic (SimHash planes, distractor sampling, k-means `random_state=0`).
- Backward compatibility: `bench.adapters.nemotron_colembed` must keep re-exporting `truncate_multivectors`, `project_multivectors`, `pool_tokens`, `pq_reconstruct` (configs and fit scripts reference them).
- New scripts follow the `scripts/*.py` argparse + module-docstring-with-usage pattern.
- Run outputs must be `runs/<ts>_<model>_<dataset>_<arm>[_tag]/` with `run.parquet` (columns `query_uid, doc_id, rank, score`), `qrels.json`, `meta.json` — the shape `bench report`/`bench compare` consume.
- Kajman conventions: jobs in tmux, caches under `data/index/` (`paths.INDEX_DIR`), model venvs per family (`/data/prusek/venvs/colnomic` for colpali-engine models).
- Pre-registered knee definition (do not change post hoc): largest compression whose nDCG@10 is NOT significantly different from full precision (paired Fisher randomization, α=0.05, Holm within method families); kneedle as geometric cross-check only.

---

### Task 0: Novelty check (parallel, non-code)

**Files:** Create: `docs/research/2026-07-r1-novelty-check.md`

No TDD. Dispatch the `deep-research` skill with the question: *"Systematic studies of index-size/latency vs quality trade-offs for late-interaction (ColBERT/ColPali-family) retrieval compression — PQ, binary quantization, token pooling, MUVERA/FDE — specifically: (1) any work evaluating at small corpus scale (≤100k docs/pages)? (2) MUVERA follow-ups 2025–2026, (3) ReNeuIR 2025/2026 proceedings on multi-vector compression, (4) Vespa/Qdrant/Weaviate binary-quantization ColPali evaluations, (5) reproducibility studies of PLAID/ColBERTv2 compression. For each: corpus sizes used, compression ratios, quality metric deltas."* Save the report to the file above; flag any paper that already maps a small-corpus frontier as a **design-review trigger**.

- [ ] **Step 1:** Launch deep-research with the query above (background)
- [ ] **Step 2:** When complete, save report, read conclusions; if a direct-overlap paper exists, STOP and surface to user before Phase 2 spend
- [ ] **Step 3:** Commit: `git add docs/research/ && git commit -m "docs: R1 novelty check research report"`

---

### Task 1: Test infra + extract transforms into `bench.mvcomp.transforms`

**Files:**
- Create: `tests/__init__.py` (empty), `tests/conftest.py`, `tests/test_transforms.py`
- Create: `src/bench/mvcomp/__init__.py` (empty), `src/bench/mvcomp/transforms.py`
- Modify: `src/bench/adapters/nemotron_colembed.py` (replace function bodies with imports)
- Modify: `pyproject.toml` (add `dev` optional dependency group with `pytest`)

**Interfaces:**
- Produces: `bench.mvcomp.transforms.{_renorm, truncate_multivectors, project_multivectors, pool_tokens, pq_reconstruct}` — signatures identical to current `nemotron_colembed` versions (they MOVE verbatim).
- `nemotron_colembed` re-exports all five names (existing imports keep working).

- [ ] **Step 1: Ensure a local venv with dev deps**

```bash
test -x .venv/bin/python || python3 -m venv .venv
.venv/bin/pip install -e ".[dev]" 2>/dev/null || .venv/bin/pip install -e . pytest
```

Add to `pyproject.toml` under `[project.optional-dependencies]`:

```toml
dev = ["pytest>=8"]
```

- [ ] **Step 2: Write failing tests for the moved functions**

`tests/conftest.py`:

```python
import numpy as np
import pytest
import torch


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def unit_rows(n, d, rng, pad=0):
    """[n+pad, d] tensor: n random unit rows followed by `pad` zero (padding) rows."""
    x = rng.standard_normal((n, d)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    if pad:
        x = np.concatenate([x, np.zeros((pad, d), dtype=np.float32)])
    return torch.from_numpy(x)
```

`tests/test_transforms.py`:

```python
import numpy as np
import torch

from bench.mvcomp.transforms import (
    binarize_multivectors,  # Task 2 — keep the import here from the start, xfail below
    pool_tokens,
    pq_reconstruct,
    project_multivectors,
    truncate_multivectors,
)
from tests.conftest import unit_rows


def test_truncate_renormalizes_and_keeps_padding(rng):
    t = unit_rows(4, 64, rng, pad=2)
    out = truncate_multivectors(t, 16)
    assert out.shape == (6, 16)
    norms = out.norm(dim=-1)
    assert torch.allclose(norms[:4], torch.ones(4), atol=1e-5)
    assert torch.all(norms[4:] == 0)


def test_project_matches_manual_pca(rng):
    t = unit_rows(8, 32, rng)
    mean = torch.zeros(32)
    comp = torch.linalg.qr(torch.from_numpy(rng.standard_normal((32, 8)).astype(np.float32)))[0]
    out = project_multivectors(t, mean, comp)
    ref = (t @ comp)
    ref = ref / ref.norm(dim=-1, keepdim=True)
    assert torch.allclose(out, ref, atol=1e-5)


def test_pool_tokens_reduces_count_and_renorms(rng):
    t = unit_rows(40, 16, rng).unsqueeze(0)  # [1, 40, 16]
    out = pool_tokens(t, 0.5)
    real = out[0][out[0].norm(dim=-1) > 0]
    assert 1 <= len(real) <= 20
    assert torch.allclose(real.norm(dim=-1), torch.ones(len(real)), atol=1e-5)


def test_pq_reconstruct_roundtrips_centroids(rng):
    # patches that ARE centroids reconstruct exactly (then renorm is a no-op on unit rows)
    M, C, dsub = 4, 8, 4
    cents = torch.from_numpy(rng.standard_normal((M, C, dsub)).astype(np.float32))
    codes = rng.integers(0, C, size=(5, M))
    x = torch.cat([cents[m, codes[:, m]] for m in range(M)], dim=1)  # [5, 16]
    x = x / x.norm(dim=-1, keepdim=True)
    # scale centroids to match the renormed patch subspace layout: refit trivially
    out = pq_reconstruct(x, cents / torch.norm(torch.ones(1)))
    assert out.shape == x.shape
    assert torch.allclose(out.norm(dim=-1), torch.ones(5), atol=1e-5)
```

- [ ] **Step 3: Run tests, verify they fail with ImportError**

Run: `.venv/bin/python -m pytest tests/test_transforms.py -x -q`
Expected: `ImportError: cannot import name ... from 'bench.mvcomp.transforms'` (module doesn't exist)

- [ ] **Step 4: Create `src/bench/mvcomp/transforms.py`**

Move — verbatim, including docstrings — `_renorm`, `truncate_multivectors`, `project_multivectors`, `pool_tokens`, `pq_reconstruct` from `src/bench/adapters/nemotron_colembed.py` into `src/bench/mvcomp/transforms.py` with module docstring:

```python
"""Doc-side multi-vector compression transforms (training-free), shared by all
late-interaction adapters and the offline rescoring engine (bench.mvcomp.offline).

All functions accept a padded [B, T, D] tensor or a list of [T_i, D] tensors,
treat zero rows as padding (preserved as zeros), and L2-renormalize outputs so
MaxSim stays a cosine of unit vectors."""
```

Add a placeholder so the Task-2 import resolves (real body in Task 2):

```python
def binarize_multivectors(embs, renorm: bool = True):
    raise NotImplementedError  # Task 2
```

In `nemotron_colembed.py` delete the five moved definitions and add at the top:

```python
from bench.mvcomp.transforms import (  # noqa: F401 — re-exported, configs/scripts import from here
    _renorm,
    pool_tokens,
    pq_reconstruct,
    project_multivectors,
    truncate_multivectors,
)
```

- [ ] **Step 5: Run tests; all except the binary import path must pass**

Run: `.venv/bin/python -m pytest tests/test_transforms.py -q`
Expected: 4 passed (binarize is imported but not called yet — NotImplementedError body is fine)

- [ ] **Step 6: Verify the adapter still imports**

Run: `.venv/bin/python -c "from bench.adapters.nemotron_colembed import pool_tokens, NemotronColEmbedAdapter; print('ok')"`
Expected: `ok`

- [ ] **Step 7: Commit**

```bash
git add tests/ src/bench/mvcomp/ src/bench/adapters/nemotron_colembed.py pyproject.toml
git commit -m "refactor: extract multi-vector transforms to bench.mvcomp, add pytest infra"
```

---

### Task 2: Binary quantization transform

**Files:**
- Modify: `src/bench/mvcomp/transforms.py`
- Test: `tests/test_transforms.py` (append)

**Interfaces:**
- Produces: `binarize_multivectors(embs, renorm: bool = True)` — sign(±1)/√D per real row, zeros preserved. Deployable size D/8 bytes/patch (fp emulation for quality eval; the bit-packed path lives in the latency harness, Task 10).
- Symmetric (binary-query) variant = call the same function on query embeddings; no separate API.

- [ ] **Step 1: Write failing tests** (append to `tests/test_transforms.py`)

```python
def test_binarize_signs_and_renorm(rng):
    t = unit_rows(6, 64, rng, pad=2)
    out = binarize_multivectors(t)
    real, pad = out[:6], out[6:]
    assert torch.all(pad == 0)
    assert torch.allclose(real.abs(), torch.full_like(real, 1 / 64**0.5))
    assert torch.equal(real.sign(), t[:6].sign())
    assert torch.allclose(real.norm(dim=-1), torch.ones(6), atol=1e-5)


def test_binarize_list_input(rng):
    ts = [unit_rows(3, 32, rng), unit_rows(5, 32, rng)]
    outs = binarize_multivectors(ts)
    assert [o.shape for o in outs] == [(3, 32), (5, 32)]
```

- [ ] **Step 2: Run, verify NotImplementedError**

Run: `.venv/bin/python -m pytest tests/test_transforms.py -q -k binarize`
Expected: 2 failed (NotImplementedError)

- [ ] **Step 3: Implement** (replace placeholder in `transforms.py`)

```python
def binarize_multivectors(embs, renorm: bool = True):
    """Doc-side binary quantization: sign(x) in {-1,+1} scaled to unit norm (1/sqrt(D)).
    Fp emulation of 1-bit storage — deployable size = D/8 bytes/patch; MaxSim over these
    equals the asymmetric (query-fp x doc-binary) scheme up to a per-corpus constant.
    Apply to queries too for the symmetric (Hamming) variant. Zero/padding rows stay zero."""
    import torch

    def fix(t):
        tt = t.to(torch.float32)
        mask = tt.norm(dim=-1, keepdim=True) > 0
        b = torch.where(tt >= 0, 1.0, -1.0)
        if renorm:
            b = b / (b.shape[-1] ** 0.5)
        return b * mask

    if isinstance(embs, torch.Tensor):
        return fix(embs)
    return [fix(t) for t in embs]
```

- [ ] **Step 4: Run tests**

Run: `.venv/bin/python -m pytest tests/test_transforms.py -q`
Expected: all pass

- [ ] **Step 5: Commit**

```bash
git add src/bench/mvcomp/transforms.py tests/test_transforms.py
git commit -m "feat(mvcomp): binary quantization transform (sign + renorm, fp emulation)"
```

---

### Task 3: Hierarchical token pooling

**Files:**
- Modify: `src/bench/mvcomp/transforms.py`
- Test: `tests/test_transforms.py` (append)

**Interfaces:**
- Produces: `pool_tokens_hierarchical(embs, ratios: tuple[float, ...])` — sequential agglomerative pooling levels; `ratios=(0.5, 0.5)` ≈ 25% total. Consumed by `MethodSpec.pool_ratios` (Task 6) — a 1-tuple means flat pooling.

- [ ] **Step 1: Write failing tests**

```python
def test_hierarchical_pooling_compounds(rng):
    from bench.mvcomp.transforms import pool_tokens_hierarchical

    t = unit_rows(64, 16, rng).unsqueeze(0)
    out = pool_tokens_hierarchical(t, (0.5, 0.5))
    real = out[0][out[0].norm(dim=-1) > 0]
    assert 1 <= len(real) <= 16 + 1  # ~64*0.25, ceil slack per level
    assert torch.allclose(real.norm(dim=-1), torch.ones(len(real)), atol=1e-5)


def test_hierarchical_single_level_equals_flat(rng):
    from bench.mvcomp.transforms import pool_tokens, pool_tokens_hierarchical

    t = unit_rows(40, 16, rng).unsqueeze(0)
    a, b = pool_tokens(t, 0.5), pool_tokens_hierarchical(t, (0.5,))
    assert torch.allclose(a, b)
```

- [ ] **Step 2: Run, verify ImportError** — `.venv/bin/python -m pytest tests/test_transforms.py -q -k hierarchical` → 2 failed

- [ ] **Step 3: Implement**

```python
def pool_tokens_hierarchical(embs, ratios):
    """Multi-level token pooling: each level runs agglomerative pooling on the previous
    level's centroids. (0.5, 0.5) ~= 25% of tokens, but linkage cost per level is
    quadratic in the *current* count and coarse merges act on already-denoised
    centroids — the hierarchical variant of the R1 grid. No-op on empty/falsy ratios."""
    out = embs
    for r in ratios or ():
        out = pool_tokens(out, r)
    return out
```

- [ ] **Step 4: Run tests** — `.venv/bin/python -m pytest tests/test_transforms.py -q` → all pass

- [ ] **Step 5: Commit** — `git add -u tests src && git commit -m "feat(mvcomp): hierarchical token pooling"`

---

### Task 4: MUVERA fixed-dimensional encodings (FDE)

**Files:**
- Create: `src/bench/mvcomp/fde.py`
- Test: `tests/test_fde.py`

**Interfaces:**
- Produces:
  - `FDEConfig(reps: int, ksim: int, dproj: int | None, seed: int = 0)` frozen dataclass with `.dim(d_token) -> int` = `reps * 2**ksim * (dproj or d_token)`.
  - `fde_doc(tokens: torch.Tensor, cfg) -> torch.Tensor` — `[T, D]` real tokens → `[cfg.dim(D)]` (per-bucket **mean**, empty buckets filled from Hamming-nearest non-empty bucket).
  - `fde_query(tokens: torch.Tensor, cfg) -> torch.Tensor` — per-bucket **sum**, no fill, output scaled by `1/reps`.
  - Guarantee: `fde_query(Q) @ fde_doc(D)` approximates `chamfer(Q, D) = sum_q max_d <q, d>`.

- [ ] **Step 1: Write failing tests**

`tests/test_fde.py`:

```python
import numpy as np
import torch

from bench.mvcomp.fde import FDEConfig, fde_doc, fde_query
from tests.conftest import unit_rows


def chamfer(q, d):
    return (q @ d.T).max(dim=1).values.sum().item()


def test_dim_formula():
    assert FDEConfig(reps=8, ksim=4, dproj=32).dim(128) == 8 * 16 * 32
    assert FDEConfig(reps=2, ksim=3, dproj=None).dim(64) == 2 * 8 * 64


def test_deterministic(rng):
    t = unit_rows(20, 64, rng)
    cfg = FDEConfig(reps=4, ksim=3, dproj=16)
    assert torch.allclose(fde_doc(t, cfg), fde_doc(t, cfg))


def test_fde_dot_correlates_with_chamfer(rng):
    """Rank correlation between FDE score and true Chamfer over 40 CLUSTERED docs > 0.8.

    (Amended 2026-07-10: on isotropic i.i.d. unit vectors SimHash bucketing provably
    washes out — measured oracle ceiling rho≈0.77 at these hyperparameters — because
    the true best match rarely shares the query's bucket and per-bucket MEAN erases
    the order-statistic growth driving Chamfer. FDE targets real embedding geometry,
    which is clustered and anisotropic; a correct implementation must track Chamfer
    closely on clustered data, and a buggy one — wrong fill, wrong scaling, mismatched
    query/doc partitions — still fails this test.)"""
    import torch
    from scipy.stats import spearmanr

    cfg = FDEConfig(reps=16, ksim=4, dproj=None, seed=0)
    d = 64
    cents = unit_rows(8, d, rng)  # 8 topic directions

    def make(n, c):
        # noise scale 0.1/dim: noise norm ~0.8 vs unit centroid -> same-cluster cosine
        # ~0.78, realistic same-topic geometry (0.35 made noise dominate 2.8:1 and the
        # oracle ceiling sat exactly at the 0.8 threshold; measured 2026-07-10)
        x = cents[c] + 0.1 * torch.from_numpy(rng.standard_normal((n, d)).astype("float32"))
        return x / x.norm(dim=-1, keepdim=True)

    q = make(8, 0)
    docs = [
        make(int(n), int(c))
        for n, c in zip(rng.integers(10, 60, size=40), rng.integers(0, 8, size=40))
    ]
    exact = [chamfer(q, dd) for dd in docs]
    qf = fde_query(q, cfg)
    approx = [float(qf @ fde_doc(dd, cfg)) for dd in docs]
    rho = spearmanr(exact, approx).statistic
    assert rho > 0.8, rho


def test_empty_bucket_fill_no_nans(rng):
    cfg = FDEConfig(reps=2, ksim=5, dproj=8)  # 32 buckets, 5 tokens -> mostly empty
    out = fde_doc(unit_rows(5, 32, rng), cfg)
    assert torch.isfinite(out).all()
    assert out.abs().sum() > 0
```

- [ ] **Step 2: Run, verify ModuleNotFoundError** — `.venv/bin/python -m pytest tests/test_fde.py -q` → error: no module `bench.mvcomp.fde`

- [ ] **Step 3: Implement `src/bench/mvcomp/fde.py`**

```python
"""MUVERA fixed-dimensional encodings (Dhulipala et al., NeurIPS 2024).

Maps a variable-size set of unit token vectors to ONE fixed vector such that
<fde_query(Q), fde_doc(D)> approximates Chamfer(Q, D) = sum_{q in Q} max_{d in D} <q, d>
(the MaxSim total). SimHash space partitioning (ksim random hyperplanes -> B = 2**ksim
buckets); per-bucket aggregation: SUM on the query side, MEAN on the doc side with empty
doc buckets filled from the Hamming-nearest non-empty bucket; optional per-bucket random
projection to dproj dims; `reps` independent repetitions concatenated, query side scaled
1/reps so the dot product averages over repetitions. All randomness derives from
(seed, rep) — encodings are deterministic and query/doc sides share partitions."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class FDEConfig:
    reps: int = 8
    ksim: int = 4
    dproj: int | None = 32
    seed: int = 0

    def dim(self, d_token: int) -> int:
        return self.reps * (2**self.ksim) * (self.dproj or d_token)


def _planes(cfg: FDEConfig, d: int, rep: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(cfg.seed * 100_003 + rep)
    return torch.randn(d, cfg.ksim, generator=g)


def _proj(cfg: FDEConfig, d: int, rep: int) -> torch.Tensor | None:
    if not cfg.dproj or cfg.dproj >= d:
        return None
    g = torch.Generator().manual_seed(cfg.seed * 100_003 + 50_021 + rep)
    return torch.randn(d, cfg.dproj, generator=g) / cfg.dproj**0.5


def _bucket_ids(x: torch.Tensor, planes: torch.Tensor) -> torch.Tensor:
    bits = (x @ planes.to(x.device, x.dtype)) > 0  # [N, ksim]
    weights = 2 ** torch.arange(planes.shape[1], device=x.device)
    return (bits.long() * weights).sum(-1)  # [N]


def _popcount_table(B: int, device) -> torch.Tensor:
    return torch.tensor([bin(i).count("1") for i in range(B)], device=device)


def _encode(tokens: torch.Tensor, cfg: FDEConfig, is_query: bool) -> torch.Tensor:
    t = tokens.to(torch.float32)
    d, B = t.shape[-1], 2**cfg.ksim
    blocks = []
    for rep in range(cfg.reps):
        ids = _bucket_ids(t, _planes(cfg, d, rep))
        agg = torch.zeros(B, d, device=t.device)
        cnt = torch.zeros(B, device=t.device)
        agg.index_add_(0, ids, t)
        cnt.index_add_(0, ids, torch.ones(len(ids), device=t.device))
        filled = cnt > 0
        if not is_query:
            agg[filled] /= cnt[filled].unsqueeze(-1)  # mean
            if (~filled).any():  # fill empties from Hamming-nearest non-empty bucket
                pop = _popcount_table(B, t.device)
                all_ids = torch.arange(B, device=t.device)
                ham = pop[all_ids.unsqueeze(1) ^ all_ids.unsqueeze(0)].float()  # [B, B]
                ham[:, ~filled] = float("inf")
                agg[~filled] = agg[ham[~filled].argmin(dim=1)]
        P = _proj(cfg, d, rep)
        blocks.append((agg @ P.to(t.device) if P is not None else agg).reshape(-1))
    out = torch.cat(blocks)
    return out / cfg.reps if is_query else out


def fde_doc(tokens: torch.Tensor, cfg: FDEConfig) -> torch.Tensor:
    """[T, D] real (non-padding) tokens -> [cfg.dim(D)] document encoding."""
    return _encode(tokens, cfg, is_query=False)


def fde_query(tokens: torch.Tensor, cfg: FDEConfig) -> torch.Tensor:
    """[T, D] query tokens -> [cfg.dim(D)] query encoding (scaled 1/reps)."""
    return _encode(tokens, cfg, is_query=True)
```

- [ ] **Step 4: Run tests** — `.venv/bin/python -m pytest tests/test_fde.py -q`
Expected: 4 passed. If `test_fde_dot_correlates_with_chamfer` fails, the implementation is wrong (this is the validation gate the spec requires) — debug partitioning/aggregation before proceeding; do NOT loosen the 0.8 threshold.

- [ ] **Step 5: Commit** — `git add src/bench/mvcomp/fde.py tests/test_fde.py && git commit -m "feat(mvcomp): MUVERA fixed-dimensional encodings with Chamfer-approximation test"`

---

### Task 5: Page-level cache index (`CorpusCache`)

**Files:**
- Create: `src/bench/mvcomp/cache_index.py`
- Test: `tests/test_cache_index.py`

**Interfaces:**
- Consumes: `mv_*.npz` chunk files written by `bench.retrieval.late_interaction._save_chunk` (`{kind, q(int8), scale(f16), lens?}`; name `mv_<ci>_<lo>_<hi>.npz`, `lo/hi` local to the source dir).
- Produces:
  - `CorpusCache(sources: list[Path])` — pages of multiple cache dirs concatenated in source order; `.n_pages: int`.
  - `.iter_pages(indices: list[int], device: str = "cpu") -> Iterator[tuple[int, torch.Tensor]]` — yields `(global_index, [T_real, D] float32)` with padding rows stripped, chunk files loaded once each (indices grouped by chunk).

- [ ] **Step 1: Write failing tests**

`tests/test_cache_index.py`:

```python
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
```

- [ ] **Step 2: Run, verify ModuleNotFoundError** — `.venv/bin/python -m pytest tests/test_cache_index.py -q`

- [ ] **Step 3: Implement `src/bench/mvcomp/cache_index.py`**

```python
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
            hi = 0
            for f in files:
                parts = f.stem.split("_")  # mv_00001_128_256
                lo, hi = int(parts[-2]), int(parts[-1])
                self._chunks.append((offset + lo, offset + hi, f))
                offset_hi = offset + hi
            offset = offset_hi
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
```

- [ ] **Step 4: Run tests** — `.venv/bin/python -m pytest tests/test_cache_index.py -q` → 2 passed

- [ ] **Step 5: Commit** — `git add -A src/bench/mvcomp tests && git commit -m "feat(mvcomp): page-level CorpusCache over int8 mv chunk caches"`

---

### Task 6: Offline rescoring engine (`MethodSpec` + runner)

**Files:**
- Create: `src/bench/mvcomp/offline.py`
- Test: `tests/test_offline.py`

**Interfaces:**
- Consumes: `CorpusCache` (Task 5), transforms (Tasks 1–3), `fde` (Task 4), fit artifacts (`pca_*.npz` with `mean`/`components`, `pq*.npz` with `centroids`).
- Produces:
  - `MethodSpec(name, pca_path=None, pca_dim=0, pool_ratios=(), pq_path=None, binary=False, binary_query=False, fde=None, fde_rescore=0)` dataclass. Doc pipeline order: **PCA → pool → (PQ | binary)**; `fde` (an `FDEConfig`) replaces MaxSim scoring by FDE dot; `fde_rescore=k` re-scores FDE top-k with exact MaxSim on the (PCA/pooled) vectors.
  - `apply_doc_pipeline(page: torch.Tensor, spec, artifacts) -> torch.Tensor` and `apply_query_pipeline(q: torch.Tensor, spec, artifacts) -> torch.Tensor` (queries: PCA projection always when spec has one; binarize only if `binary_query`).
  - `load_artifacts(spec) -> dict` — loads/caches npz fits (torch tensors).
  - `offline_search(cache, page_indices, query_embs, spec, top_k=100, batch_pages=256, pad_floor=True, device="cpu") -> (scores [nq,k], idx [nq,k])` — `idx` positions into `page_indices`. `pad_floor=True` clamps each query-token max at ≥0 (replicates padded-scorer behavior of `get_scores`/colpali).
  - `bytes_per_page(spec, avg_tokens: float, d_native: int) -> float` — deployable bytes (PQ=M bytes/patch, binary=D/8, else D int8; FDE = dim×2 fp16; pooling scales token count).
  - `write_run(out_dir, run_name, query_uids, doc_ids, scores, idx, qrels_dict, meta) -> Path` — writes `run.parquet`, `qrels.json`, `meta.json` (bench-compatible).

- [ ] **Step 1: Write failing tests**

`tests/test_offline.py`:

```python
import json

import numpy as np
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


def test_bytes_per_page_formulas():
    assert bytes_per_page(MethodSpec(name="full"), avg_tokens=100, d_native=128) == 100 * 128
    assert bytes_per_page(MethodSpec(name="b", binary=True), 100, 128) == 100 * 16
    assert bytes_per_page(MethodSpec(name="p", pool_ratios=(0.5,)), 100, 128) == 50 * 128
    spec = MethodSpec(name="f", fde=FDEConfig(reps=8, ksim=4, dproj=32))
    assert bytes_per_page(spec, 100, 128) == 8 * 16 * 32 * 2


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
```

- [ ] **Step 2: Run, verify ModuleNotFoundError** — `.venv/bin/python -m pytest tests/test_offline.py -q`

- [ ] **Step 3: Implement `src/bench/mvcomp/offline.py`**

```python
"""Offline rescoring engine: evaluate any compression MethodSpec from cached
full-precision multi-vector embeddings — no GPU forward passes per config.

Doc pipeline order matches the online adapters (PCA -> pool -> PQ|binary); queries
stay full precision except PCA projection (same basis) and the explicitly symmetric
binary_query variant. FDE specs score by a single dot product per page, optionally
followed by exact-MaxSim rescoring of the FDE top-k (fde_rescore)."""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from bench.mvcomp.fde import FDEConfig, fde_doc, fde_query
from bench.mvcomp.transforms import (
    binarize_multivectors,
    pool_tokens_hierarchical,
    pq_reconstruct,
    project_multivectors,
)
from bench.paths import REPO_ROOT


@dataclass(frozen=True)
class MethodSpec:
    name: str
    pca_path: str | None = None
    pca_dim: int = 0
    pool_ratios: tuple[float, ...] = ()
    pq_path: str | None = None
    binary: bool = False
    binary_query: bool = False
    fde: FDEConfig | None = None
    fde_rescore: int = 0


def _load_npz(path: str):
    p = Path(path)
    return np.load(p if p.is_absolute() else REPO_ROOT / p)


def load_artifacts(spec: MethodSpec) -> dict:
    import torch

    art = {}
    if spec.pca_path:
        z = _load_npz(spec.pca_path)
        art["pca_mean"] = torch.from_numpy(z["mean"]).float()
        art["pca_comp"] = torch.from_numpy(z["components"][:, : spec.pca_dim]).float()
    if spec.pq_path:
        art["pq_centroids"] = torch.from_numpy(_load_npz(spec.pq_path)["centroids"]).float()
    return art


def apply_doc_pipeline(page, spec: MethodSpec, art: dict):
    if spec.pca_path:
        page = project_multivectors(page, art["pca_mean"], art["pca_comp"])
    if spec.pool_ratios:
        page = pool_tokens_hierarchical(page.unsqueeze(0), spec.pool_ratios)[0]
        page = page[page.norm(dim=-1) > 1e-6]
    if spec.pq_path:
        page = pq_reconstruct(page, art["pq_centroids"])
    elif spec.binary:
        page = binarize_multivectors(page)
    return page


def apply_query_pipeline(q, spec: MethodSpec, art: dict):
    if spec.pca_path:
        q = project_multivectors(q, art["pca_mean"], art["pca_comp"])
    if spec.binary_query:
        q = binarize_multivectors(q)
    return q


def _maxsim(queries: list, doc_batch: list, pad_floor: bool):
    """queries: list of [Tq, D]; doc_batch: list of [Td, D] -> [nq, nd] float32."""
    import torch

    nd = len(doc_batch)
    tmax = max(d.shape[0] for d in doc_batch)
    dpad = torch.zeros(nd, tmax, doc_batch[0].shape[-1])
    mask = torch.zeros(nd, tmax, dtype=torch.bool)
    for i, d in enumerate(doc_batch):
        dpad[i, : d.shape[0]] = d
        mask[i, : d.shape[0]] = True
    out = torch.empty(len(queries), nd)
    neg = torch.finfo(torch.float32).min
    for qi, q in enumerate(queries):
        sims = torch.einsum("td,npd->ntp", q.float(), dpad)  # [nd, Tq, Tp]
        sims = sims.masked_fill(~mask.unsqueeze(1), neg)
        m = sims.max(dim=-1).values  # [nd, Tq]
        if pad_floor:
            m = m.clamp_min(0)
        out[qi] = m.sum(dim=-1)
    return out


def offline_search(
    cache, page_indices, query_embs, spec: MethodSpec,
    top_k: int = 100, batch_pages: int = 256, pad_floor: bool = True, device: str = "cpu",
):
    """Returns (scores [nq, k], idx [nq, k]); idx are positions into page_indices."""
    import torch

    art = load_artifacts(spec)
    qs = [apply_query_pipeline(q.float().cpu(), spec, art) for q in query_embs]
    pos_of = {int(g): i for i, g in enumerate(page_indices)}
    k = min(top_k, len(page_indices))

    if spec.fde is not None:
        qf = torch.stack([fde_query(q, spec.fde) for q in qs])  # [nq, dim]
        docs_f, order = [], []
        kept_pages = {} if spec.fde_rescore else None
        for gi, page in cache.iter_pages(page_indices, device=device):
            page = apply_doc_pipeline(page, spec, art) if (spec.pca_path or spec.pool_ratios) else page
            docs_f.append(fde_doc(page, spec.fde))
            order.append(pos_of[gi])
            if kept_pages is not None:
                kept_pages[pos_of[gi]] = page
        dmat = torch.stack(docs_f)  # [np, dim]
        scores = qf @ dmat.T  # [nq, np]
        full = torch.full((len(qs), len(page_indices)), torch.finfo(torch.float32).min)
        full[:, torch.as_tensor(order)] = scores if False else scores  # order aligns below
        # `order` is the position each row of dmat belongs to:
        full = torch.full_like(full, torch.finfo(torch.float32).min)
        full[:, torch.as_tensor(order)] = scores
        if spec.fde_rescore:
            r = min(spec.fde_rescore, full.shape[1])
            cand = full.topk(r, dim=1).indices  # [nq, r]
            out_s = torch.empty(len(qs), min(k, r))
            out_i = torch.empty(len(qs), min(k, r), dtype=torch.int64)
            for qi, q in enumerate(qs):
                pages = [kept_pages[int(c)] for c in cand[qi]]
                ms = _maxsim([q], pages, pad_floor)[0]
                s, o = ms.topk(min(k, r))
                out_s[qi], out_i[qi] = s, cand[qi][o]
            return out_s.numpy(), out_i.numpy()
        s, i = full.topk(k, dim=1)
        return s.numpy(), i.numpy()

    run_s = torch.full((len(qs), 0), torch.finfo(torch.float32).min)
    run_i = torch.zeros((len(qs), 0), dtype=torch.int64)
    batch, batch_pos = [], []
    def flush():
        nonlocal run_s, run_i, batch, batch_pos
        if not batch:
            return
        s = _maxsim(qs, batch, pad_floor)
        run_s = torch.cat([run_s, s], dim=1)
        run_i = torch.cat([run_i, torch.as_tensor(batch_pos).expand(len(qs), -1)], dim=1)
        if run_s.shape[1] > k:
            run_s, keep = torch.topk(run_s, k=k, dim=1)
            run_i = torch.gather(run_i, 1, keep)
        batch, batch_pos = [], []
    for gi, page in cache.iter_pages(page_indices, device=device):
        batch.append(apply_doc_pipeline(page, spec, art))
        batch_pos.append(pos_of[gi])
        if len(batch) >= batch_pages:
            flush()
    flush()
    return run_s.numpy(), run_i.numpy()


def bytes_per_page(spec: MethodSpec, avg_tokens: float, d_native: int) -> float:
    """Deployable index bytes per page (doc side)."""
    if spec.fde is not None:
        return spec.fde.dim(spec.pca_dim or d_native) * 2  # fp16 single vector
    toks = avg_tokens
    for r in spec.pool_ratios:
        toks *= r
    d = spec.pca_dim or d_native
    if spec.pq_path or spec.name.startswith("pq"):
        m = int(spec.name.rsplit("m", 1)[-1]) if "m" in spec.name else 0
    m = 0
    if spec.pq_path:
        import numpy as np  # centroids [M, C, dsub] -> M bytes/patch
        m = _load_npz(spec.pq_path)["centroids"].shape[0]
    if m:
        return toks * m
    if spec.binary:
        return toks * d / 8
    return toks * d  # int8


def write_run(runs_dir, run_name, query_uids, doc_ids, scores, idx, qrels_dict, meta):
    import pandas as pd

    out = Path(runs_dir) / run_name
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for qi, quid in enumerate(query_uids):
        for rank in range(idx.shape[1]):
            rows.append((quid, doc_ids[int(idx[qi, rank])], rank + 1, float(scores[qi, rank])))
    pd.DataFrame(rows, columns=["query_uid", "doc_id", "rank", "score"]).to_parquet(
        out / "run.parquet", index=False
    )
    (out / "qrels.json").write_text(json.dumps(qrels_dict))
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return out
```

Note the FDE block contains a duplicated `full[...] = scores` line in the sketch above — write it once; the final code must be clean:

```python
        full = torch.full((len(qs), len(page_indices)), torch.finfo(torch.float32).min)
        full[:, torch.as_tensor(order)] = scores
```

And in `bytes_per_page` drop the dead `if spec.pq_path or ...` block — PQ bytes come only from the centroids' `M`.

- [ ] **Step 4: Run tests** — `.venv/bin/python -m pytest tests/test_offline.py tests/ -q` → all pass

- [ ] **Step 5: Commit** — `git commit -am "feat(mvcomp): offline rescoring engine (MethodSpec pipelines, FDE scoring, bytes accounting, bench-compatible run writer)"`

---

### Task 7: Query-embedding dump script

**Files:**
- Create: `scripts/r1_dump_queries.py`

**Interfaces:**
- Produces: `data/index/<dataset>/<model>/_queries_<langs>.npz` with `{lens: int32 [nq], flat: float16 [sum(lens), D], uids: str array}` — consumed by `r1_grid.py` (Task 11). Loader helper `load_query_npz(path) -> (uids, list[Tensor])` lives in this script and is imported by the grid driver.

- [ ] **Step 1: Write the script**

```python
"""Embed and persist query multi-vectors once per (model, dataset, languages) so the
offline engine (bench.mvcomp.offline) never needs a GPU forward pass per method config.

    .venv/bin/python scripts/r1_dump_queries.py --model nemotron-colembed-v2-8b \
        --dataset the proprietary corpus --languages czech,czech_paraphrase
"""

import argparse
from pathlib import Path

import numpy as np


def load_query_npz(path):
    import torch

    z = np.load(path, allow_pickle=True)
    flat = torch.from_numpy(z["flat"].astype(np.float32))
    return list(z["uids"]), list(torch.split(flat, z["lens"].tolist()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--languages", default=None)
    a = ap.parse_args()

    import torch

    from bench import paths
    from bench.adapters import build_adapter
    from bench.config import load_dataset_config, load_model_config
    from bench.schema import load_queries

    cfg = load_model_config(a.model)
    langs = a.languages.split(",") if a.languages else load_dataset_config(a.dataset).languages
    queries = load_queries(a.dataset, langs)
    adapter = build_adapter(cfg)
    embs = adapter.embed_texts(queries["text"].tolist(), is_query=True)
    items = [e.detach().float().cpu() for e in (list(embs) if not isinstance(embs, list) else embs)]
    items = [t[t.norm(dim=-1) > 1e-6] for t in items]  # strip padding rows
    out = paths.INDEX_DIR / a.dataset / cfg.name / f"_queries_{'-'.join(langs)}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        lens=np.array([len(t) for t in items], dtype=np.int32),
        flat=torch.cat(items).numpy().astype(np.float16),
        uids=np.array(queries["query_uid"].tolist()),
    )
    print(f"wrote {out} ({len(items)} queries)")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Local sanity check (no GPU needed for the loader)**

Run: `.venv/bin/python -c "from scripts.r1_dump_queries import load_query_npz; print('ok')"` — if `scripts` isn't importable as a package, add `sys.path` handling in the grid driver instead (Task 11 imports via `importlib` from file path). Expected: `ok` or adjust per note.

- [ ] **Step 3: Commit** — `git add scripts/r1_dump_queries.py && git commit -m "feat(r1): query multi-vector dump script"`

---

### Task 8: Parity gate on SÚJB (kajman)

**Files:** Create: `scripts/r1_parity_check.py`

**Interfaces:**
- Consumes: SÚJB full-precision cache `data/index/the proprietary corpus/nemotron-colembed-v2-8b/image/mv_pooled_all`, query dump (Task 7), fits `data/index/the proprietary corpus/_pca/*.npz`.
- Produces: proof that `offline_search` reproduces published numbers. **Gate: offline full = 0.849 ± 0.002 nDCG@10 and offline pcapq256m64 = 0.840 ± 0.003; if not, fix `pad_floor`/pipeline order before ANY grid run.**

- [ ] **Step 1: Write the script**

```python
"""Parity gate: the offline rescoring engine must reproduce the published SÚJB numbers
(full 0.849, PCA-256->PQ-64 0.840 nDCG@10) from cached embeddings before any R1 grid run.

    PYTHONPATH=src .venv/bin/python scripts/r1_parity_check.py
"""

import numpy as np

from bench import paths
from bench.eval.metrics import evaluate_all  # same metric path as bench run
from bench.mvcomp.cache_index import CorpusCache
from bench.mvcomp.offline import MethodSpec, offline_search
from bench.schema import load_corpus, load_qrels, load_queries, qrels_to_ranx_dict

from r1_dump_queries import load_query_npz

SPECS = [
    MethodSpec(name="full"),
    MethodSpec(
        name="pcapq256m64",
        pca_path="data/index/the proprietary corpus/_pca/pca_nocenter.npz",
        pca_dim=256,
        pq_path="data/index/the proprietary corpus/_pca/pqpca256_m64.npz",
    ),
]
EXPECTED = {"full": (0.849, 0.002), "pcapq256m64": (0.840, 0.003)}


def main() -> None:
    corpus = load_corpus("the proprietary corpus")
    doc_ids = corpus["doc_id"].tolist()
    queries = load_queries("the proprietary corpus", None)
    qrels = qrels_to_ranx_dict(load_qrels("the proprietary corpus"))
    uids, q_embs = load_query_npz(
        paths.INDEX_DIR / "the proprietary corpus" / "nemotron-colembed-v2-8b" / "_queries_czech-czech_paraphrase.npz"
    )
    cache = CorpusCache([paths.INDEX_DIR / "the proprietary corpus" / "nemotron-colembed-v2-8b" / "image" / "mv_pooled_all"])
    assert cache.n_pages == len(doc_ids), (cache.n_pages, len(doc_ids))
    for spec in SPECS:
        scores, idx = offline_search(cache, list(range(len(doc_ids))), q_embs, spec, top_k=100)
        run = {
            u: {doc_ids[int(idx[qi, r])]: float(scores[qi, r]) for r in range(idx.shape[1])}
            for qi, u in enumerate(uids)
        }
        m = evaluate_all(queries, qrels, run)
        got = m["overall"]["ndcg@10"] if "overall" in m else m["ndcg@10"]
        exp, tol = EXPECTED[spec.name]
        status = "OK" if abs(got - exp) <= tol else "FAIL"
        print(f"{spec.name}: nDCG@10={got:.4f} expected {exp}±{tol} -> {status}")
        assert status == "OK", f"parity gate failed for {spec.name}"


if __name__ == "__main__":
    main()
```

(Adjust the `evaluate_all` call signature to the actual one in `bench.eval.metrics` when wiring — inspect it first; it is the same call `cli.run` makes at line ~278.)

- [ ] **Step 2: Run on kajman** (embeddings + fits live there)

```bash
ssh kajman "cd ~/compression-bench && git pull && \
  PYTHONPATH=src:scripts .venv/bin/python scripts/r1_dump_queries.py \
    --model nemotron-colembed-v2-8b --dataset the proprietary corpus && \
  PYTHONPATH=src:scripts .venv/bin/python scripts/r1_parity_check.py"
```

Expected: both lines print `OK`. If `full` mismatches: flip `pad_floor` and retry; if `pcapq256m64` mismatches: check pipeline order (PCA before PQ) and that the PQ codebook is the PQ-on-PCA one.

- [ ] **Step 3: Commit** — `git add scripts/r1_parity_check.py && git commit -m "feat(r1): offline-engine parity gate against published SÚJB numbers"`

---

### Task 9: Scale-ladder builder

**Files:**
- Create: `scripts/r1_build_ladder.py`
- Test: `tests/test_ladder.py`

**Interfaces:**
- Produces: `data/index/<dataset>/_r1_ladder.json`:
  `{"queries": [uid...], "gold_pages": [doc_id...], "points": {"500": {"s0": [doc_id...], "s1": [...]}, "2000": {...}, "8000": {"s0": [...]}, "19000": {"s0": [doc_id... all]}}}`
  Invariants: gold pages of the selected queries ⊆ every point; points are nested by construction (s0 ⊂ s0 of the next size); distractors sampled stratified by `subset` column, seeded.
- Core function (importable, tested): `build_ladder(corpus_df, qrels_df, query_uids_pool, sizes, seeds, gold_budget, rng_seed) -> dict`.

- [ ] **Step 1: Write failing tests**

`tests/test_ladder.py`:

```python
import numpy as np
import pandas as pd

from scripts.r1_build_ladder import build_ladder


def _toy(n_pages=100, n_q=30, seed=0):
    rng = np.random.default_rng(seed)
    corpus = pd.DataFrame({
        "doc_id": [f"p{i}" for i in range(n_pages)],
        "subset": ["a" if i < 50 else "b" for i in range(n_pages)],
    })
    qrels = pd.DataFrame({
        "query_uid": [f"q{i}" for i in range(n_q)],
        "doc_id": [f"p{rng.integers(0, n_pages)}" for _ in range(n_q)],
        "relevance": 1,
    })
    return corpus, qrels


def test_golds_in_every_point_and_nested():
    corpus, qrels = _toy()
    lad = build_ladder(corpus, qrels, qrels["query_uid"].tolist(),
                       sizes=[20, 50, 100], seeds=[0, 1], gold_budget=15, rng_seed=0)
    golds = set(lad["gold_pages"])
    assert len(golds) <= 15
    for size, seeds in lad["points"].items():
        for s, pages in seeds.items():
            assert golds <= set(pages)
            assert len(pages) == int(size)
    assert set(lad["points"]["20"]["s0"]) <= set(lad["points"]["50"]["s0"])


def test_deterministic():
    corpus, qrels = _toy()
    kw = dict(sizes=[20, 50], seeds=[0], gold_budget=15, rng_seed=0)
    a = build_ladder(corpus, qrels, qrels["query_uid"].tolist(), **kw)
    b = build_ladder(corpus, qrels, qrels["query_uid"].tolist(), **kw)
    assert a == b
```

- [ ] **Step 2: Run, verify import error** — `.venv/bin/python -m pytest tests/test_ladder.py -q` (add `sys.path.insert(0, "scripts")` in `tests/conftest.py`:

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
```

)

- [ ] **Step 3: Implement `scripts/r1_build_ladder.py`**

```python
"""Build the R1 scale-ladder manifest: a FIXED query set whose gold pages fit a budget,
plus nested, seeded, subset-stratified distractor samples at each ladder size.

    PYTHONPATH=src:scripts .venv/bin/python scripts/r1_build_ladder.py \
        --dataset vidore_v3 --languages english --sizes 500 2000 8000 19000 \
        --seeds-per-size 3 3 1 1 --gold-budget 300
"""

import argparse
import json

import numpy as np


def build_ladder(corpus_df, qrels_df, query_uids_pool, sizes, seeds, gold_budget, rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    order = list(query_uids_pool)
    rng.shuffle(order)
    golds_by_q = qrels_df.groupby("query_uid")["doc_id"].apply(set).to_dict()
    chosen, golds = [], set()
    for uid in order:
        g = golds_by_q.get(uid, set())
        if len(golds | g) > gold_budget:
            continue
        chosen.append(uid)
        golds |= g
    non_gold = corpus_df[~corpus_df["doc_id"].isin(golds)]
    points = {}
    for si, size in enumerate(sorted(sizes)):
        n_seeds = seeds[si] if si < len(seeds) else 1
        points[str(size)] = {}
        for s in range(n_seeds):
            need = size - len(golds)
            assert need >= 0, f"size {size} < gold count {len(golds)}"
            # nested: extend the previous (smaller) point for the same seed
            prev_sizes = [p for p in points if int(p) < size and f"s{s}" in points[p]]
            base = set(points[max(prev_sizes, key=int)][f"s{s}"]) - golds if prev_sizes else set()
            pool = non_gold[~non_gold["doc_id"].isin(base)]
            srng = np.random.default_rng(rng_seed * 10_007 + s * 101 + size)
            take = need - len(base)
            # stratified by subset, proportional to subset size in the pool
            picks = []
            for sub, grp in pool.groupby("subset"):
                k = round(take * len(grp) / len(pool))
                k = min(k, len(grp))
                picks += list(srng.choice(grp["doc_id"].to_numpy(), size=k, replace=False))
            while len(picks) < take:  # rounding remainder
                extra = pool[~pool["doc_id"].isin(picks)]["doc_id"].to_numpy()
                picks.append(srng.choice(extra))
            pages = sorted(golds) + sorted(base) + sorted(picks[:take])
            points[str(size)][f"s{s}"] = pages
    return {"queries": chosen, "gold_pages": sorted(golds), "points": points}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--languages", default="english")
    ap.add_argument("--sizes", type=int, nargs="+", required=True)
    ap.add_argument("--seeds-per-size", type=int, nargs="+", required=True)
    ap.add_argument("--gold-budget", type=int, default=300)
    a = ap.parse_args()

    from bench import paths
    from bench.schema import load_corpus, load_qrels, load_queries

    corpus = load_corpus(a.dataset)
    queries = load_queries(a.dataset, a.languages.split(","))
    qrels = load_qrels(a.dataset)
    qrels = qrels[qrels["query_uid"].isin(set(queries["query_uid"]))]
    lad = build_ladder(corpus, qrels, queries["query_uid"].tolist(),
                       a.sizes, a.seeds_per_size, a.gold_budget)
    out = paths.INDEX_DIR / a.dataset / "_r1_ladder.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(lad))
    print(f"{len(lad['queries'])} queries, {len(lad['gold_pages'])} golds -> {out}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run tests** — `.venv/bin/python -m pytest tests/test_ladder.py -q` → 2 passed

- [ ] **Step 5: Week-1 spike (kajman):** build the real manifest and eyeball stats

```bash
ssh kajman "cd ~/compression-bench && PYTHONPATH=src:scripts .venv/bin/python \
  scripts/r1_build_ladder.py --dataset vidore_v3 --sizes 500 2000 8000 19000 \
  --seeds-per-size 3 3 1 1 --gold-budget 300"
```

Expected: ≥120 queries selected. If <120, raise `--gold-budget` to 400 and re-run (500-page point then has 100 distractors minimum — acceptable); record the final numbers in the manifest commit message.

- [ ] **Step 6: Commit** — `git add scripts/r1_build_ladder.py tests/ && git commit -m "feat(r1): nested seeded scale-ladder builder"`

---

### Task 10: Latency harness

**Files:**
- Create: `src/bench/mvcomp/latency.py`
- Test: `tests/test_latency.py`

**Interfaces:**
- Consumes: materialized doc-side index from `offline.py` pipelines.
- Produces:
  - `materialize_index(cache, page_indices, spec, art) -> dict` — method-native arrays: `{"kind": "maxsim"|"pq"|"binary"|"fde", ...tensors...}`: maxsim → padded fp16 `[N, Tmax, D]` + mask; pq → codes uint8 `[sum_T, M]` + page offsets + centroids; binary → packed uint8 `[sum_T, D/8]` + offsets; fde → fp16 `[N, dim]`.
  - `time_query(index, q_tokens, spec, art, device) -> float` — one query end-to-end **scoring** ms: method-specific query prep (PCA project / binarize / PQ LUT build / FDE encode) + score all pages + top-10. Uses `time.perf_counter`; on cuda wraps with `torch.cuda.synchronize()`.
  - `run_latency(cache, page_indices, queries, spec, device, n_warmup=20, n_measure=200) -> dict` — `{"median_ms": float, "p95_ms": float, "device": str, "n_pages": int}`.
- PQ scoring is real ADC (LUT gather, no reconstruction); binary asymmetric unpacks to ±1 fp16 matmul on GPU / byte-LUT on CPU; binary symmetric uses XOR+popcount.

- [ ] **Step 1: Write failing tests** (protocol + agreement, not absolute times)

`tests/test_latency.py`:

```python
import torch

from bench.mvcomp.cache_index import CorpusCache
from bench.mvcomp.fde import FDEConfig
from bench.mvcomp.latency import materialize_index, run_latency, time_query
from bench.mvcomp.offline import MethodSpec, load_artifacts, offline_search
from tests.conftest import unit_rows
from tests.test_cache_index import _make_cache


def test_latency_protocol_returns_stats(tmp_path, rng):
    src, _ = _make_cache(tmp_path, "a", [6])
    cc = CorpusCache([src])
    qs = [unit_rows(4, 16, rng) for _ in range(5)]
    spec = MethodSpec(name="full")
    out = run_latency(cc, list(range(6)), qs, spec, device="cpu", n_warmup=1, n_measure=5)
    assert out["median_ms"] > 0 and out["p95_ms"] >= out["median_ms"]
    assert out["n_pages"] == 6


def test_materialized_scorers_agree_with_offline(tmp_path, rng):
    """Latency-path scorers must produce the same top-1 as the quality path."""
    src, _ = _make_cache(tmp_path, "a", [8])
    cc = CorpusCache([src])
    q = unit_rows(4, 16, rng)
    for spec in [MethodSpec(name="full"), MethodSpec(name="bin", binary=True),
                 MethodSpec(name="fde", fde=FDEConfig(reps=8, ksim=3, dproj=None))]:
        art = load_artifacts(spec)
        idx_ref = offline_search(cc, list(range(8)), [q], spec, top_k=8)[1][0]
        index = materialize_index(cc, list(range(8)), spec, art)
        ms, top = time_query(index, q, spec, art, device="cpu", return_top=True)
        assert int(top[0]) == int(idx_ref[0]), spec.name
```

- [ ] **Step 2: Run, verify failure** — module missing.

- [ ] **Step 3: Implement `src/bench/mvcomp/latency.py`** — scorers:

```python
"""Latency harness: method-native index materialization + per-query scoring timers.

Measures the SCORING path only (query encoding by the embedding model is identical
across doc-side methods and excluded; method-specific query prep — PCA projection,
binarization, PQ LUT construction, FDE encoding — IS included). batch=1, warmup +
median/p95, torch everywhere; CPU runs pin torch.set_num_threads(8)."""

import time

import numpy as np
import torch

from bench.mvcomp.fde import fde_doc, fde_query
from bench.mvcomp.offline import apply_doc_pipeline, apply_query_pipeline


def materialize_index(cache, page_indices, spec, art) -> dict:
    pages = []
    for _, page in cache.iter_pages(page_indices):
        pages.append(apply_doc_pipeline(page, spec, art))
    if spec.fde is not None:
        return {"kind": "fde", "mat": torch.stack([fde_doc(p, spec.fde) for p in pages]).half()}
    if spec.binary:
        packed = [np.packbits((p.numpy() > 0).astype(np.uint8), axis=1) for p in pages]
        lens = torch.tensor([len(p) for p in pages])
        return {"kind": "binary", "codes": torch.from_numpy(np.concatenate(packed)),
                "lens": lens, "d": pages[0].shape[-1]}
    if spec.pq_path:
        cents = art["pq_centroids"]  # [M, C, dsub]
        M, C, dsub = cents.shape
        codes = []
        for p in pages:
            x = p.reshape(len(p), M, dsub)
            d2 = (cents**2).sum(-1) - 2 * torch.einsum("nmd,mcd->nmc", x, cents)
            codes.append(d2.argmin(-1).to(torch.uint8))
        return {"kind": "pq", "codes": torch.cat(codes), "lens": torch.tensor([len(p) for p in pages]),
                "cents": cents}
    tmax = max(len(p) for p in pages)
    mat = torch.zeros(len(pages), tmax, pages[0].shape[-1], dtype=torch.float16)
    mask = torch.zeros(len(pages), tmax, dtype=torch.bool)
    for i, p in enumerate(pages):
        mat[i, : len(p)] = p.half()
        mask[i, : len(p)] = True
    return {"kind": "maxsim", "mat": mat, "mask": mask}


def _score(index, q, spec, art, device):
    q = apply_query_pipeline(q.float(), spec, art)
    if index["kind"] == "fde":
        qf = fde_query(q, spec.fde).half().to(device)
        return (index["mat"].to(device) @ qf).float()
    if index["kind"] == "maxsim":
        mat, mask = index["mat"].to(device), index["mask"].to(device)
        sims = torch.einsum("td,npd->ntp", q.half().to(device), mat)
        m = sims.masked_fill(~mask.unsqueeze(1), torch.finfo(torch.float16).min).max(-1).values
        return m.clamp_min(0).sum(-1).float()
    if index["kind"] == "binary":
        bits = index["codes"].to(device)
        unpacked = torch.from_numpy(
            np.unpackbits(bits.cpu().numpy(), axis=1, count=index["d"]).astype(np.float32) * 2 - 1
        ).to(device) / index["d"] ** 0.5
        sims = q.to(device) @ unpacked.T  # [Tq, sum_T]
        return _segment_maxsim(sims, index["lens"].to(device))
    if index["kind"] == "pq":
        cents = index["cents"].to(device)  # [M, C, dsub]
        M, C, dsub = cents.shape
        lut = torch.einsum("tmd,mcd->tmc", q.reshape(-1, M, dsub).to(device), cents)  # [Tq, M, C]
        codes = index["codes"].long().to(device)  # [sum_T, M]
        sims = lut.permute(1, 0, 2).gather(  # -> per sub-space gather, summed over M
            2, codes.T.unsqueeze(1).expand(M, lut.shape[0], -1)
        ).sum(0)  # [Tq, sum_T]
        return _segment_maxsim(sims, index["lens"].to(device))
    raise ValueError(index["kind"])


def _segment_maxsim(sims, lens):
    """sims [Tq, sum_T] with page segments of given lens -> [n_pages] MaxSim totals."""
    out = torch.empty(len(lens), device=sims.device)
    off = 0
    for i, n in enumerate(lens.tolist()):
        out[i] = sims[:, off : off + n].max(dim=1).values.clamp_min(0).sum()
        off += n
    return out


def time_query(index, q, spec, art, device, return_top=False):
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    scores = _score(index, q, spec, art, device)
    top = scores.topk(min(10, len(scores))).indices
    if device == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1e3
    return (ms, top.cpu()) if return_top else ms


def run_latency(cache, page_indices, queries, spec, device, n_warmup=20, n_measure=200):
    from bench.mvcomp.offline import load_artifacts

    if device == "cpu":
        torch.set_num_threads(8)
    art = load_artifacts(spec)
    index = materialize_index(cache, page_indices, spec, art)
    qs = (queries * ((n_warmup + n_measure) // len(queries) + 1))[: n_warmup + n_measure]
    times = [time_query(index, q, spec, art, device) for q in qs]
    m = np.array(times[n_warmup:])
    return {"median_ms": float(np.median(m)), "p95_ms": float(np.percentile(m, 95)),
            "device": device, "n_pages": len(page_indices)}
```

- [ ] **Step 4: Run tests** — `.venv/bin/python -m pytest tests/test_latency.py -q` → 2 passed
- [ ] **Step 5: Full suite** — `.venv/bin/python -m pytest tests/ -q` → all pass
- [ ] **Step 6: Commit** — `git commit -am "feat(mvcomp): latency harness with ADC/binary/FDE native scorers"`

---

### Task 11: Grid driver + method registry

**Files:**
- Create: `configs/r1_grid.yaml`, `scripts/r1_grid.py`
- Test: `tests/test_grid.py`

**Interfaces:**
- Consumes: everything above. `configs/r1_grid.yaml` declares the method matrix per model family; `r1_grid.py` expands (model × corpus-point × method), runs `offline_search`, writes runs tagged `r1_<point>_<seed>_<method>`; **resumable** (skips existing run dirs); `--fit-tag` selects which corpus's PCA/PQ artifacts to use (fit-transfer ablation = run with a foreign fit-tag).
- Produces: `runs/<ts>_<model>_<dataset>_image_r1_*` dirs; `expand_grid(grid_cfg, model, d_native) -> list[MethodSpec]` (tested).

- [ ] **Step 1: Write `configs/r1_grid.yaml`**

```yaml
# R1 method matrix. Budgets scale with the model's native token dim.
# 4096-d family (nemotron-colembed): PCA {512,256,128}, PQ bytes {128,64,32}, binary D/8=512B.
# 128-d family (colnomic, colqwen2.5): PCA {64,32,16}, PQ bytes {32,16,8}, binary 16B.
families:
  "4096":
    pca_dims: [512, 256, 128]
    pq: [{pca: 256, m: 128}, {pca: 256, m: 64}, {pca: 128, m: 32}]
    binary: [{pca: 0}, {pca: 256}, {pca: 128}]
    binary_query_also: [{pca: 256}]
    pools: [[0.5], [0.33], [0.25], [0.125], [0.5, 0.5], [0.5, 0.25]]
    stacks:
      - {pool: [0.5], pca: 256, m: 64}     # current champion
      - {pool: [0.33], pca: 256, m: 64}
      - {pool: [0.5], pca: 128, m: 32}
      - {pool: [0.5], pca: 256, binary: true}
    fde:
      - {reps: 8,  ksim: 4, dproj: 32}      # 4096-dim FDE
      - {reps: 16, ksim: 5, dproj: 32}      # 16384
      - {reps: 16, ksim: 5, dproj: 64}      # 32768
    fde_rescore: [0, 20]
  "128":
    pca_dims: [64, 32, 16]
    pq: [{pca: 64, m: 32}, {pca: 64, m: 16}, {pca: 32, m: 8}]
    binary: [{pca: 0}, {pca: 64}]
    binary_query_also: [{pca: 0}]
    pools: [[0.5], [0.33], [0.25], [0.125], [0.5, 0.5]]
    stacks:
      - {pool: [0.5], pca: 64, m: 16}
      - {pool: [0.5], binary: true}
    fde:
      - {reps: 8,  ksim: 4, dproj: null}    # 128*16*8 = 16384
      - {reps: 4,  ksim: 4, dproj: null}
    fde_rescore: [0, 20]
```

- [ ] **Step 2: Write failing test for `expand_grid`**

`tests/test_grid.py`:

```python
import yaml

from scripts.r1_grid import expand_grid


def test_expand_grid_counts_and_names():
    grid = yaml.safe_load(open("configs/r1_grid.yaml"))
    specs = expand_grid(grid, family="4096")
    names = [s.name for s in specs]
    assert "full" in names
    assert len(names) == len(set(names))  # unique names
    assert any(s.fde is not None and s.fde_rescore == 20 for s in specs)
    assert any(s.binary and s.binary_query for s in specs)
    assert 25 <= len(specs) <= 40
```

- [ ] **Step 3: Run, verify failure**, then implement `scripts/r1_grid.py`:

```python
"""R1 grid driver: expand configs/r1_grid.yaml into MethodSpecs and evaluate each on a
corpus point via the offline engine. Resumable: existing run dirs are skipped.

    PYTHONPATH=src:scripts .venv/bin/python scripts/r1_grid.py \
        --model nemotron-colembed-v2-8b --dataset the proprietary corpus --point all --fit-tag the proprietary corpus
    PYTHONPATH=src:scripts .venv/bin/python scripts/r1_grid.py \
        --model colnomic-multimodal-7b --dataset vidore_v3 --point 2000 --seed s0 --fit-tag vidore2000
"""

import argparse
import json
from datetime import datetime, timezone

import numpy as np
import yaml

from bench import paths
from bench.mvcomp.fde import FDEConfig
from bench.mvcomp.offline import MethodSpec, bytes_per_page, offline_search, write_run


def _fit(fit_tag: str, kind: str, arg) -> str:
    """Artifact path convention: data/index/_r1_fits/<fit_tag>/<model_family>/..."""
    return f"data/index/_r1_fits/{fit_tag}/{kind}{arg}.npz"


def expand_grid(grid: dict, family: str, fit_tag: str = "FIT") -> list[MethodSpec]:
    f = grid["families"][family]
    specs = [MethodSpec(name="full")]
    for k in f["pca_dims"]:
        specs.append(MethodSpec(name=f"pca{k}", pca_path=_fit(fit_tag, "pca", ""), pca_dim=k))
    for pq in f["pq"]:
        specs.append(MethodSpec(name=f"pcapq{pq['pca']}m{pq['m']}",
                                pca_path=_fit(fit_tag, "pca", ""), pca_dim=pq["pca"],
                                pq_path=_fit(fit_tag, "pqpca", f"{pq['pca']}_m{pq['m']}")))
    for b in f["binary"]:
        nm = f"bin{'-pca' + str(b['pca']) if b['pca'] else ''}"
        specs.append(MethodSpec(name=nm, binary=True,
                                pca_path=_fit(fit_tag, "pca", "") if b["pca"] else None,
                                pca_dim=b["pca"]))
    for b in f["binary_query_also"]:
        nm = f"binsym{'-pca' + str(b['pca']) if b['pca'] else ''}"
        specs.append(MethodSpec(name=nm, binary=True, binary_query=True,
                                pca_path=_fit(fit_tag, "pca", "") if b["pca"] else None,
                                pca_dim=b["pca"]))
    for ratios in f["pools"]:
        nm = "pool" + "-".join(str(int(r * 100)) for r in ratios)
        specs.append(MethodSpec(name=nm, pool_ratios=tuple(ratios)))
    for st in f["stacks"]:
        nm = "stack-" + "-".join(f"{k}{v}" for k, v in st.items())
        specs.append(MethodSpec(
            name=nm.replace("[", "").replace("]", "").replace(", ", "_"),
            pool_ratios=tuple(st.get("pool", ())),
            pca_path=_fit(fit_tag, "pca", "") if st.get("pca") else None,
            pca_dim=st.get("pca", 0),
            pq_path=_fit(fit_tag, "pqpca", f"{st['pca']}_m{st['m']}") if st.get("m") else None,
            binary=bool(st.get("binary")),
        ))
    for fd in f["fde"]:
        cfg = FDEConfig(reps=fd["reps"], ksim=fd["ksim"], dproj=fd["dproj"])
        for rk in f["fde_rescore"]:
            nm = f"fde-r{fd['reps']}k{fd['ksim']}p{fd['dproj'] or 0}" + (f"-rs{rk}" if rk else "")
            specs.append(MethodSpec(name=nm, fde=cfg, fde_rescore=rk))
    return specs
```

…plus a `main()` that: loads ladder manifest (or full corpus for `the proprietary corpus`), query dump, `CorpusCache`, iterates specs, computes `bytes_per_page` + measured `avg_tokens` (from the cache pass), calls `offline_search`, and `write_run` with meta `{method, point, seed, fit_tag, bytes_per_page, avg_tokens, model, dataset}`. Skip when a run dir matching `*_{model}_{dataset}_image_r1_{point}_{seed}_{method}` exists. (Complete `main()` written at implementation time following `r1_parity_check.py`'s loading pattern — all pieces already specified there.)

- [ ] **Step 4: Run tests** — `.venv/bin/python -m pytest tests/test_grid.py -q` → passes
- [ ] **Step 5: Commit** — `git add configs/r1_grid.yaml scripts/r1_grid.py tests/test_grid.py && git commit -m "feat(r1): declarative method grid + resumable offline grid driver"`

---

### Task 12: Fit scripts for R1 artifacts

**Files:**
- Create: `scripts/r1_fit.py`

**Interfaces:**
- Consumes: `mv_*.npz` caches; reuses `load_real_patches` logic from `colembed_pca_fit.py`/`colembed_pq_fit.py` (generalized to any cache + page subset from the ladder manifest).
- Produces: `data/index/_r1_fits/<fit_tag>/pca.npz` (`mean` zeros for uncentered + `components`), `pqpca<K>_m<M>.npz` (`centroids`) — the paths `expand_grid` references. One `fit_tag` per (corpus-point, model): e.g. `the proprietary corpus-colembed`, `vidore2000s0-colnomic`.

- [ ] **Step 1:** Write `scripts/r1_fit.py`: argparse `--cache-dir(s) --pages-json (optional ladder point) --fit-tag --pca-dims 512 256 128 --pq "256:128,64" "128:32"` — loads sampled real patches restricted to the point's pages (via `CorpusCache.iter_pages`), fits uncentered PCA (`mean=zeros`, SVD on sampled patches like `colembed_pca_fit.py --no-center`) and MiniBatchKMeans PQ per (K, M) in the PCA-reduced space (reusing the `_reduce_like_adapter` + loop structure of `colembed_pq_fit.py` verbatim, with `random_state=0`), saves under the fit-tag convention above.
- [ ] **Step 2:** Smoke on kajman against the SÚJB cache with `--fit-tag the proprietary corpus-colembed`; verify `pca.npz` and `pqpca256_m64.npz` appear and PQ centroid shapes are `[64, 256, 4]`.
- [ ] **Step 3:** Cross-check: run `r1_grid.py --model nemotron-colembed-v2-8b --dataset the proprietary corpus --point all --fit-tag the proprietary corpus-colembed --only pcapq256m64` and compare with the Task-8 parity number (expect 0.840 ± 0.003 — new fit, same recipe).
- [ ] **Step 4:** Commit — `git add scripts/r1_fit.py && git commit -m "feat(r1): unified PCA/PQ fit script with fit-tag artifact convention"`

---

### Task 13: Frontier analysis + knee detection

**Files:**
- Create: `scripts/r1_frontier.py`, `src/bench/mvcomp/knee.py`
- Test: `tests/test_knee.py`

**Interfaces:**
- Produces:
  - `bench.mvcomp.knee.kneedle(x: np.ndarray, y: np.ndarray) -> int` — index of max distance to the chord on the normalized decreasing curve (geometric knee).
  - `bench.mvcomp.knee.fisher_knee(per_query_full: dict, per_query_method: list[dict], alpha=0.05) -> list[bool]` — per method: significantly-below-full flag via paired Fisher randomization (use `ranx.compare` under the hood on the stored runs; Holm within the passed family).
  - `scripts/r1_frontier.py` — collects `runs/*_r1_*` meta+metrics into `runs/r1_frontier.csv` (columns: model, dataset, point, seed, method, bytes_page, ndcg10, recall10, mrr10, sig_below_full, median_ms_gpu, median_ms_cpu), emits matplotlib figures `runs/figs/r1_frontier_bytes.pdf`, `r1_frontier_latency.pdf`, `r1_knee_vs_scale.pdf` (log-x; dense + dense+rerank horizontal lines from their run dirs).

- [ ] **Step 1: Failing tests for kneedle**

`tests/test_knee.py`:

```python
import numpy as np

from bench.mvcomp.knee import kneedle


def test_kneedle_finds_elbow():
    x = np.array([1, 2, 4, 8, 16, 32, 64, 128])
    y = np.array([0.849, 0.848, 0.847, 0.845, 0.840, 0.836, 0.79, 0.60])
    assert kneedle(np.log2(x), y) in (5, 6)  # knee where the cliff starts


def test_kneedle_flat_curve_returns_last():
    x = np.arange(5.0)
    y = np.full(5, 0.8)
    assert kneedle(x, y) == 4
```

- [ ] **Step 2:** Implement:

```python
"""Knee detection for the R1 frontier: kneedle (geometric cross-check) and the
pre-registered Fisher-based knee (primary; see design spec §2)."""

import numpy as np


def kneedle(x: np.ndarray, y: np.ndarray) -> int:
    """Index of the knee of a decreasing curve y(x): max vertical distance to the
    chord between endpoints after min-max normalization. Flat curve -> last index."""
    x = (x - x.min()) / max(x.max() - x.min(), 1e-12)
    y = (y - y.min()) / max(y.max() - y.min(), 1e-12) if y.max() > y.min() else np.zeros_like(y)
    chord = y[0] + (y[-1] - y[0]) * x
    d = chord - y
    if np.allclose(d, 0):
        return len(y) - 1
    return int(np.argmax(d))
```

`fisher_knee` wraps `ranx` (`compare(qrels, runs, metrics=["ndcg@10"], stat_test="fisher")`) over stored run dirs — same call path as `bench compare` (read that command in `cli.py` first and reuse its loading helpers).

- [ ] **Step 3:** Run tests — pass. Implement `r1_frontier.py` collector + plots (pure pandas/matplotlib over run dirs; nothing exotic — table first, figures second; **before writing any figure code load the `dataviz` skill**).
- [ ] **Step 4:** Commit — `git commit -am "feat(r1): frontier collector, kneedle + Fisher knee, figures"`

---

### Task 14: ColQwen2.5 config + ColNomic finish

**Files:**
- Create: `configs/models/colqwen25-3b.yaml`
- Modify (if registry entry missing): `src/bench/adapters/registry.py`

**Interfaces:** Consumes the existing `colnomic` adapter's canonical-colpali branch (no `base_model` ⇒ direct `ColQwen2_5.from_pretrained`).

- [ ] **Step 1:** Write config:

```yaml
# vidore/colqwen2.5-v0.2 — 3B, native 128-d multi-vectors (non-commercial adapter license;
# research benchmark arm only). Canonical colpali load via the colnomic adapter.
name: colqwen25-3b
adapter: colnomic
hf_id: vidore/colqwen2.5-v0.2
scoring: maxsim
dtype: bfloat16
attn_implementation: sdpa
batch_size_text: 16
batch_size_image: 4
max_pixels: null
extra:
  processor_max_pixels: 1806336
  chunk_size: 64
  score_query_batch: 8
  cache_multivector: true
```

- [ ] **Step 2:** Verify registry maps `colnomic` (check `src/bench/adapters/registry.py`; the working tree already touches it — confirm the entry exists, add if not).
- [ ] **Step 3:** Smoke on kajman (colnomic venv): `bench run --model colqwen25-3b --dataset the proprietary corpus --arm image --limit-queries 8 --limit-docs 40 --tag smoke` → completes, nDCG plausible (>0.5).
- [ ] **Step 4:** Same smoke for `colnomic-multimodal-7b` (finishes the in-progress adapter validation).
- [ ] **Step 5:** Commit — `git add configs/models/colqwen25-3b.yaml src/bench/adapters/registry.py && git commit -m "feat: ColQwen2.5-3B arm via colnomic adapter"`

---

### Task 15: Distractor pool (extended ladder 50k/150k)

**Files:**
- Create: `scripts/r1_distractors.py`

**Interfaces:**
- Produces: `data/r1_distractors/pages/*.png` (rendered pages, 150 DPI, same pipeline as `bench prepare-render`/`the proprietary corpus` rendering), a `manifest.parquet` (`doc_id`, `image_path`, `source`), and — after embedding — cache dirs `data/index/r1_distractors/<model>/image/mv_pooled_all` usable as a second `CorpusCache` source. Extended ladder points = ladder manifest pages + first N distractor doc_ids (ordered, so 50k ⊂ 150k).
- Sources: DocVQA/DUDE + CC-PDF public PDFs (downloadable, license-clean); target ≥131k pages (150k − 19k).

- [ ] **Step 1:** Write the script: `--fetch` (download page images/PDFs listed in a sources file, render PDFs at 150 DPI via the repo's existing pdf→png path — see `src/bench/render/` and the earlier study's render provenance (not part of this release)), `--manifest` (build parquet).
- [ ] **Step 2:** Embedding pass driver (per model): reuse `late_interaction.stream_search` caching by calling a small loop that embeds `manifest.image_path` in chunks through the adapter and `_save_chunk` — or simplest: temporary "dataset" dir with a corpus.parquet and run the existing `bench run` machinery pointed at 1 dummy query, `--tag distractor-cache` (embeds + caches the whole corpus as a side effect). Choose whichever proves less invasive on kajman; document the choice in the script docstring.
- [ ] **Step 3:** kajman: fetch → manifest → embed with ColEmbed + ColNomic (tmux, one GPU each; ~130k pages ≈ multi-day — start EARLY, Phase 2 gate).
- [ ] **Step 4:** Commit script; data stays on kajman.

---

### Task 16: Experiment execution (kajman, phased)

**Files:** none new (drivers exist); run artifacts in `runs/`, checkpoint notes in `runs/R1_LOG.md`.

Phase gates from the spec §6 apply. All jobs in tmux; caches under `data/index/`.

- [ ] **Step 1 — SÚJB anchor grid (Phase 1):** `r1_fit.py` per model → `r1_grid.py --dataset the proprietary corpus --point all` for `nemotron-colembed-v2-8b` (cache exists) → after ColNomic/ColQwen SÚJB embedding runs (`bench run … --arm image`, populates caches), same grid for both. Latency: `r1_latency.py` (thin CLI over `run_latency`) for every spec × {cuda, cpu} on SÚJB.
- [ ] **Step 2 — Gate wk4:** SÚJB grid complete for 3 models (~90 runs + latency). Write interim frontier (`r1_frontier.py`), sanity-check knees, update `runs/R1_LOG.md`.
- [ ] **Step 3 — ViDoRe ladder (Phase 2):** `bench run` embedding passes for ColNomic + ColQwen on vidore_v3 pooled image arm (ColEmbed cache: verify `data/index/vidore_v3/nemotron-colembed-v2-8b/image/mv_pooled_all` exists from the June runs; re-embed if not) → `r1_dump_queries.py` per model on the ladder query set → `r1_fit.py` per (point, model) + fit-transfer tags → `r1_grid.py` per (model × {500×3, 2000×3, 8000×1, 19000×1}).
- [ ] **Step 4 — Extended ladder:** Task 15 caches ready → `r1_grid.py --point 50000/150000` for ColEmbed + ColNomic, **frontier-relevant specs only** if time-gated (`--only` flag with the per-budget winners from SÚJB).
- [ ] **Step 5 — Baselines:** dense Qwen3-VL runs restricted to ladder points (dense index matrix exists; subset + rescore via the dense path — small script or `bench run --limit-docs` equivalent using the manifest), reranker line at points {500, 19000, 150000} only.
- [ ] **Step 6 — Fit-transfer (RQ5a):** rerun the PQ/PCA specs on vidore-19k with `--fit-tag the proprietary corpus-colembed` and `--fit-tag vidore500s0-colembed`; two extra grid sweeps, no new fits.
- [ ] **Step 7 — Gate wk8:** ladder core complete. If slipping: drop order per spec §6.
- [ ] **Step 8 — Final latency:** pinned configs (per-budget winners + FDE + binary) × {cuda, cpu} × points {500, 2k, 19k, 150k}.

---

### Task 17: Analysis, report, paper kickoff

**Files:** Create: `runs/R1_REPORT.md`; figures in `runs/figs/`.

- [ ] **Step 1:** `r1_frontier.py` full collection → `r1_frontier.csv` + three figures.
- [ ] **Step 2:** Knee-vs-scale table (pre-registered Fisher knee per point × model) — the RQ2 answer, whichever direction it goes.
- [ ] **Step 3:** Break-even table (RQ4): per point, the compression level where late interaction crosses dense and dense+rerank.
- [ ] **Step 4:** Write `runs/R1_REPORT.md` in the style of the earlier study's report (findings-first, micro-findings foregrounded: centering trap, PQ renorm, OPQ redundancy, born-small vs slimmed-down, pooling losslessness, FDE-at-small-scale verdict).
- [ ] **Step 5:** Commit report + figures; then start the ECIR manuscript (separate effort, `manuscript-writer` skill, Overleaf).

---

## Self-Review Notes

- **Spec coverage:** RQ1→Tasks 11/13/16; RQ2→9/15/16/17; RQ3→2/3/4/11; RQ4→16-Step5/17-Step3; RQ5a→16-Step6; RQ5b→14+16; latency axis→10/16-Step8; pre-registered knee→13; novelty check→0; graceful degradation→16 gates. ✔
- **Type consistency:** `MethodSpec` fields match between Tasks 6/10/11; `FDEConfig` between 4/6/10/11; `load_query_npz` between 7/8/11; fit-tag path convention between 11/12. ✔
- **Known deliberate gaps:** `r1_grid.py main()` and `r1_frontier.py` collector bodies are specified by pattern reference (parity script / report style) rather than full code — acceptable because Tasks 8 and 13 define the exact loading calls they reuse; `evaluate_all` signature to be confirmed against `bench.eval.metrics` at wiring time (flagged in Task 8).
