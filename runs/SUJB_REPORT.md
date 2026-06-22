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
metric (recall@1…10), i.e. a level shift from higher render resolution / query-instruction,
**not** a per-query corruption. So the reconstruction is faithful and the three arms (same
rendered pages) are directly comparable. The matrix stays the "production reference".

**What replicates (and what differs):**
1. **Image retrieval works** on Czech legal — absolute scores are *higher* than ViDoRe
   (monolingual, single domain, synthetic single-gold-page queries → easier than ViDoRe's
   hard cross-lingual multi-domain set). The *behaviour*, not the absolute level, is the test.
2. **ColEmbed > Qwen** replicates, and the gap is **larger** on Czech (+0.099 vs ViDoRe +0.05).
3. **Reranker gain replicates and is larger**: **+7.5 nDCG@10** (ViDoRe +5.4). The reranker read
   page images (no parsed text exists for SÚJB); cost was 367 ms/pair, ~7.3 s/query at depth 20.
4. **Ordering flip vs ViDoRe:** on SÚJB **single-stage ColEmbed (0.849) beats Qwen+reranker
   (0.824)**; on ViDoRe the reranked bi-encoder (0.653) edges out ColEmbed (0.639). ColEmbed's
   base lead on Czech is too large for the reranker to overtake.
5. **Paraphrase robustness drop** on every arm (czech → czech_paraphrase ≈ −6 to −9 pts),
   analogous to ViDoRe's cross-lingual drop (the paraphrase set includes cross-lingual variants).

**Production read for the Czech corpus:** ColEmbed v2 is the strongest single-stage retriever
but is **CC-BY-NC (not deployable)**. The Apache path — Qwen3-VL image → Qwen3-VL-Reranker —
reaches 0.824 and is commercial-safe; reranking is the biggest Apache-only gain (+7.5).

---

## 2. Shrinking the ColEmbed multi-vector index (storage study)

ColEmbed v2 emits one **4096-d vector per patch** (~773 patches/page) → **1.6 GB int8 for 517
pages** (~3 MB/page). Question: reduce the per-patch dimension *unsupervised*.

**Does ColEmbed support Matryoshka? No.** Paper (arXiv 2602.03992) + model card + the cached
weights confirm dim-reduction is a **learned linear projection** (to 512/128), **not** MRL, and
that projection is **not in the public checkpoint**. So we test unsupervised reducers on the
released 4096-d vectors. (Sources: arXiv 2602.03992, HF `nvidia/nemotron-colembed-vl-8b-v2`.)

nDCG@10 / recall@10 / on-disk int8 index size (517 pages), matched dimensions:

| method | 512-d | 256-d | 128-d | index (512/256/128) |
|---|---|---|---|---|
| **full 4096-d** | 0.849 / 0.969 (1.6 GB) | | | |
| prefix-truncation (+renorm) | 0.839 / 0.966 | 0.813 / 0.954 | 0.770 / 0.925 | 196 / 99 / 50 MB |
| centered PCA | 0.807 / 0.952 | 0.784 / 0.940 | 0.735 / 0.910 | 196 / 99 / 50 MB |
| **uncentered PCA** | **0.845 / 0.962** | **0.840 / 0.958** | **0.831 / 0.957** | 196 / 99 / 50 MB |
| union PCA (query∪doc, centered) | 0.806 | 0.795 | 0.745 | (≈ centered) |

**Verdict — best unsupervised reducer = uncentered PCA.** **Uncentered PCA-128 = 0.831 nDCG@10
(97.9% of full) at 50 MB — a 32× storage cut, essentially lossless.** It beats both
prefix-truncation (0.770) and centered PCA (0.735) at the same 128-d / 50 MB.

**Why centered PCA loses (attribution ablation):**
- **Centering is the culprit.** The patch vectors are highly **anisotropic** — they share a
  strong common-mean direction that carries real retrieval signal. Centered PCA subtracts it
  away before projecting (it lands in the discarded residual); uncentered PCA keeps it. Switching
  centering off is worth **+0.06 to +0.10 nDCG@10** and flips PCA from worst to best. (Fingerprint:
  uncentered fit explains 95% of variance at 128-d vs centered 59%.)
- **Query/doc basis mismatch is negligible:** fitting PCA on the query∪doc union ≈ centered
  doc-only PCA. The deficit was never about modality coverage.
- Prefix-truncation works *decently* (the Qwen3-VL backbone gives the leading dims partial
  importance-ordering) but is **not** the winner once PCA is done without centering.

**Recommendation:** store ColEmbed patches as **uncentered-PCA-128 int8** → 1.6 GB → 50 MB (32×)
at ~98% quality. PCA matrix is one 4096×128 file. Truncation is a fine no-fit fallback (−0.06 at
128-d). Token-pooling (fewer vectors) stacks multiplicatively on top.

---

## Artifacts
- Preparer: `src/bench/datasets/sujb.py`; configs `configs/datasets/sujb.yaml`,
  `configs/models/nemotron-colembed-v2-8b-{d,pca,pcanc,pcaun}{128,256,512}.yaml`.
- Reducers: `src/bench/adapters/nemotron_colembed.py` (`truncate_multivectors`,
  `project_multivectors`); fit `scripts/colembed_pca_fit.py` (`--no-center`, `--extra-npz`).
- Reference / tables: `scripts/sujb_matrix_metrics.py`, `scripts/sujb_show.py`.
- Run dirs under `runs/*sujb*` on kajman (`results.json` per run).
