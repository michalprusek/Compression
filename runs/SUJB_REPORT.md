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

**PQ on PCA-reduced vectors >> raw PQ; OPQ adds nothing (nDCG@10, doc-side):**

| budget | raw PQ | PQ-on-PCA (uncentered) | OPQ (faiss) |
|---|---|---|---|
| 128 B/patch (32×) | 0.824 | **0.840** (PCA-256→PQ128) | 0.837 (d2=256,M=128) |
| 64 B/patch (64×) | 0.791 | **0.840** (PCA-256→PQ64) | 0.839 (d2=256,M=64) |
| 32 B/patch (128×) | — | **0.829** (PCA-128→PQ32) | 0.827 (d2=128,M=32) |

- **Reduce dim *before* PQ** — quantizing 256 decorrelated PCA dims beats quantizing 4096 correlated
  ones by +0.016 to +0.049 (gap grows as bytes shrink).
- **OPQ ≈ PQ-on-PCA (no gain).** OPQ learns a rotation to balance/decorrelate the PQ subspaces, but
  uncentered PCA *already* decorrelates optimally — nothing left to optimize. Skip OPQ's cost.
- **PQ-on-PCA beats PCA-int8 at equal bytes:** PCA-256→PQ-64 (0.840 @ 64 B) > uncentered-PCA-128-int8
  (0.831 @ 128 B) — higher quality at *half* the bytes (64 PQ bytes encode 256 dims vs int8's 128 B
  for 128 dims). This is the new frontier champion below 128 B.

### 2c. Vector-count reduction — token pooling (doc-side, agglomerative, training-free)

| token pooling | nDCG@10 | recall@10 | patches/page | index |
|---|---|---|---|---|
| full | 0.849 | 0.969 | 773 | 1.6 GB |
| pool-50% | 0.849 | 0.970 | 387 | 782 MB |
| pool-33% | **0.851** | 0.969 | 258 | 522 MB |

**Token pooling is essentially lossless** — pool-33% *matches* full at 3× less storage (pooling
denoises redundant margin/whitespace patches). This is the single best low-effort win.

### 2d. Stacking the axes & the storage/quality frontier

The axes compose (dimension × bytes × count). Pareto frontier (best *measured* quality per budget):

| storage | reduction | best method | nDCG@10 |
|---|---|---|---|
| 1.6 GB | 1× | full | 0.849 |
| 522 MB | 3× | token pool-33% | **0.851** (lossless) |
| 196 MB | 8× | uncentered-PCA-512 | 0.845 |
| 99 MB | 16× | raw PQ-256 | 0.841 |
| 50 MB | 32× | **PCA-256 → PQ-128** | **0.840** |
| **25 MB** | **64×** | **PCA-256 → PQ-64** | **0.840** |
| **12.8 MB** | **128×** | **pool-50% + PCA-256 → PQ-64** | **0.836** |
| 12.5 MB | 128× | PCA-128 → PQ-32 | 0.829 |

The frontier is nearly **flat at ~0.84 down to 64× (25 MB)**, and the full stacked recipe
(**token-pool-50% + uncentered-PCA-256 + PQ-64**, measured) holds **0.836 (98.5% of full) at 128×
/ 12.8 MB** — pooling on top of PCA→PQ costs only −0.004 for 2× more compression. This is the
**recommended ColEmbed index recipe**: pool (count) × uncentered-PCA (dim) × PQ-decode+renorm (bytes),
all doc-side; queries stay full; MaxSim via ADC.

### Recommendation (unsupervised, on the public 4096-d weights)
1. **Always token-pool** — free, lossless, ~3× (pool-33%); stacks with everything.
2. **Best storage/quality = PCA → PQ** (reduce dim with uncentered PCA, *then* PQ the reduced
   vectors): **PCA-256 → PQ-64 = 0.840 at 64× (25 MB)** — near-lossless, and it *beats*
   uncentered-PCA-128-int8 (0.831) at half the bytes. PCA-128 → PQ-32 = 0.829 at 128×.
3. **Skip OPQ** — once you PCA-reduce, the learned rotation is redundant (≈ PQ-on-PCA).
4. **Traps:** centered PCA, raw prefix-truncation, and raw PQ-without-renorm all underperform.
   Random projection is a decent zero-fit fallback. **Decode+renorm is mandatory for any PQ.**

Literature (consistent): PCA/Kernel-PCA strongest, RP "moderate", AE/UMAP degrade (arXiv 2403.14001);
token pooling −50% at ~no loss (arXiv 2409.14683 / Answer.AI); PQ is the ColBERTv2 byte-compressor.

---

## Artifacts
- Preparer `src/bench/datasets/sujb.py`; reducers in `src/bench/adapters/nemotron_colembed.py`
  (`truncate_multivectors`, `project_multivectors`, `pq_reconstruct`, `pool_tokens`) via
  `embedding_dim` / `extra.{pca_path,pq_path,pool_ratio}`.
- Fit: `scripts/colembed_pca_fit.py` (`--no-center/--whiten/--extra-npz`), `colembed_pq_fit.py`
  (`--pca-path` for PQ-on-PCA), `colembed_opq_fit.py` (faiss OPQ), `colembed_make_rp.py`.
  Tables: `scripts/sujb_show.py`, `scripts/sujb_matrix_metrics.py`.
- Configs `configs/models/nemotron-colembed-v2-8b-*.yaml`; run dirs `runs/*sujb*` on kajman.
