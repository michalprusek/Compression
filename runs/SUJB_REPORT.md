# SÚJB (Czech legal) retrieval benchmark — results & ViDoRe v3 comparison

**Date:** 2026-06-22 · **Corpus:** 5 Czech nuclear-safety decrees, **517 pages**, rendered
from `source_pdfs/` at 150 DPI · **Queries:** 1,010 answerable synthetic (510 `czech`
standard + 500 `czech_paraphrase`), 1 gold page each · **Metric:** nDCG@10 (recall@10 =
Hit@10 here, single gold). Runs on kajman (2× L40S). All `--scope pooled` over the 517-page corpus.

Dataset reconstructed from the TSD-2026 release (`queries.json` + `relevance_matrix.npz`);
preparer `src/bench/datasets/sujb.py`. Reference: the release ships precomputed
`similarity_matrix_vision.npz` (Qwen3-VL-Embedding-8B both sides = the production image arm).

---

## 1. Do the ViDoRe v3 retrieval findings hold on Czech legal text? **Yes.**

| Arm | SÚJB overall | czech | czech_para | recall@10 | ViDoRe v3 (our runs) |
|---|---|---|---|---|---|
| Qwen3-VL-Embedding-8B image (Apache) | 0.749 | 0.781 | 0.717 | 0.903 | 0.585 macro / 0.599 EN |
| + Qwen3-VL-Reranker-8B (d20, image; Apache) | **0.824** (+0.075) | 0.867 | 0.780 | 0.936 | 0.653 EN (+5.4) |
| ColEmbed v2 image (`nemotron-colembed-vl-8b-v2`, CC-BY-NC) | **0.849** | 0.888 | 0.808 | 0.969 | 0.636 macro / 0.639 EN |

**Validation gate:** the bundle's precomputed Qwen-VL-image matrix scores **0.698** overall;
our fresh run on the rendered pages scores **0.749** — a *uniform* +0.05 lift across every
metric, i.e. a level shift from higher render resolution / query instruction, **not** a
per-query corruption. Reconstruction is faithful; the three arms (same pages) are comparable.

**What replicates (and what differs):**
1. **Image retrieval works** on Czech legal — absolute scores *higher* than ViDoRe (monolingual,
   single domain, synthetic single-gold queries → easier). The *behaviour*, not the level, is the test.
2. **ColEmbed > Qwen** replicates, gap **larger** on Czech (+0.099 vs ViDoRe +0.05).
3. **Reranker gain replicates and is larger**: **+7.5 nDCG@10** (ViDoRe +5.4). Read page images
   (no parsed text for SÚJB); 367 ms/pair, ~7.3 s/query at depth 20.
4. **Ordering flip vs ViDoRe:** on SÚJB **single-stage ColEmbed (0.849) beats Qwen+reranker
   (0.824)**; on ViDoRe the reranked bi-encoder (0.653) edges out ColEmbed (0.639). ColEmbed's
   base lead on Czech is too large for the reranker to overtake.
5. **Paraphrase robustness drop** on every arm (czech → czech_paraphrase ≈ −6 to −9 pts).

**Production read (Czech):** ColEmbed v2 is the strongest single-stage retriever but is
**CC-BY-NC (not deployable)**. The Apache path — Qwen3-VL image → Qwen3-VL-Reranker — reaches
0.824 and is commercial-safe; reranking is the biggest Apache-only gain (+7.5).

---

## 2. Shrinking the ColEmbed multi-vector index (storage study)

ColEmbed v2 emits one **4096-d vector per patch** (~773 patches/page) → **1.6 GB int8 for 517
pages** (~3 MB/page). Goal: reduce storage *unsupervised*. **ColEmbed is NOT Matryoshka** (paper
arXiv 2602.03992 + card + weights: dim-reduction is a *learned* linear projection to 512/128,
absent from the public checkpoint). Three axes tested, all training-free: **per-vector dimension**,
**per-vector bytes** (PQ), **vector count** (token pooling).

### 2a. Dimension reduction — linear projections (nDCG@10, same bytes per dim)

| method | 512-d | 256-d | 128-d | fit? |
|---|---|---|---|---|
| full 4096-d | 0.849 | | | — |
| **uncentered PCA** | **0.845** | **0.840** | **0.831** | yes (cheap) |
| whitened uncentered PCA | — | 0.830 | 0.827 | yes |
| Gaussian random projection | — | 0.826 | 0.805 | **none** |
| sparse random projection | — | 0.828 | 0.798 | **none** |
| prefix-truncation | 0.839 | 0.813 | 0.770 | none |
| centered PCA | 0.807 | 0.784 | 0.735 | yes |
| index size (int8) | 196 MB | 99 MB | 50 MB | |

- **Uncentered PCA wins.** **PCA-128 = 0.831 (97.9% of full) at 50 MB (32×).** Centering is the
  trap: the patch vectors are highly anisotropic (a shared mean direction carries signal);
  centered PCA subtracts it → −0.06 to −0.10. (Attribution: query∪doc union fit ≈ centered, so
  modality mismatch is *not* the cause; whitening ≈ neutral — keeping the subspace is what matters.)
- **Random projection beats prefix-truncation** (0.805 vs 0.770 @128) with **zero fit/zero data** —
  a strong, free fallback. Centered PCA is the worst option.

### 2b. Byte reduction — Product Quantization (doc-side; M bytes/patch)

| PQ (decode+renorm) | nDCG@10 | recall@10 | bytes/patch | reduction |
|---|---|---|---|---|
| pq256 | 0.841 | 0.959 | 256 B | 16× |
| pq128 | 0.824 | 0.955 | 128 B | 32× |
| pq64 | 0.791 | 0.940 | 64 B | 64× |

**Decode-then-renormalize is essential:** without it PQ collapses (pq256 0.341 → **0.841**). MaxSim
punishes the norm bias of raw PQ reconstructions; one L2-renorm on decode fixes it (reconstruct-
then-dot = exact ADC). At equal 128 B/patch, **PQ-128 (0.824) ≈ uncentered-PCA-128 (0.831)**.

### 2c. Vector-count reduction — token pooling (doc-side, agglomerative, training-free)

| token pooling | nDCG@10 | recall@10 | patches/page | index |
|---|---|---|---|---|
| full | 0.849 | 0.969 | 773 | 1.6 GB |
| pool-50% | 0.849 | 0.970 | 387 | 782 MB |
| pool-33% | **0.851** | 0.969 | 258 | 522 MB |

**Token pooling is essentially lossless** — pool-33% *matches* full at 3× less storage (pooling
denoises redundant margin/whitespace patches). This is the single best low-effort win.

### 2d. Stacking the axes & the storage/quality frontier

The axes compose. **Uncentered-PCA-128 + pool-50% = 0.831 nDCG@10 at 25 MB — 64× smaller** than
1.6 GB at 97.9% quality. Pareto frontier (best quality per budget):

| storage | reduction | best method | nDCG@10 |
|---|---|---|---|
| 1.6 GB | 1× | full | 0.849 |
| 522 MB | 3× | token pool-33% | **0.851** (lossless) |
| 196 MB | 8× | uncentered-PCA-512 | 0.845 |
| 99 MB | 16× | PQ-256 / PCA-256 | 0.841 / 0.840 |
| 50 MB | 32× | uncentered-PCA-128 | 0.831 |
| **25 MB** | **64×** | **PCA-128 + pool-50%** | **0.831** |

### Recommendation (unsupervised, on the public 4096-d weights)
1. **Always token-pool** — free, lossless, ~3× (pool-33%). Stacks with everything.
2. **Dimension:** **uncentered PCA** (never centered; never raw truncation). PCA-128 = 32× at 98%.
3. **Bytes:** **PQ with decode+renorm** is a comparable alternative at equal budget (PQ-256 ≈ 16×,
   near-lossless); raw PQ without renorm is broken.
4. **Aggressive:** **PCA-128 + pool-50% → 25 MB (64×), 97.9%**. Random projection is the zero-fit
   fallback (beats truncation). Centered PCA and raw PQ are the traps.

Literature (consistent): PCA/Kernel-PCA strongest, RP "moderate", AE/UMAP degrade (arXiv 2403.14001);
token pooling −50% at ~no loss (arXiv 2409.14683 / Answer.AI); PQ is the ColBERTv2 byte-compressor.

---

## Artifacts
- Preparer `src/bench/datasets/sujb.py`; reducers in `src/bench/adapters/nemotron_colembed.py`
  (`truncate_multivectors`, `project_multivectors`, `pq_reconstruct`, `pool_tokens`) via
  `embedding_dim` / `extra.{pca_path,pq_path,pool_ratio}`.
- Fit: `scripts/colembed_pca_fit.py` (`--no-center/--whiten/--extra-npz`), `colembed_pq_fit.py`,
  `colembed_make_rp.py`. Tables: `scripts/sujb_show.py`, `scripts/sujb_matrix_metrics.py`.
- Configs `configs/models/nemotron-colembed-v2-8b-*.yaml`; run dirs `runs/*sujb*` on kajman.
