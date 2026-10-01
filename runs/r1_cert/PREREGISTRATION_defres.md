# Pre-registration: the projected checkpoints at their shipped resolution (2026-10-01)

Filed before any embedding or scoring of the `-defres` configurations.

## Why

Audit C (docs/research/benchmark_audit_2026-09-30/README.md) found that ColNomic 7B, ColNomic 3B
and ColQwen2.5 ran with `processor_max_pixels = 1,806,336` (about 3x their processor's default
602,112 px; ~2,216-2,270 patches per page instead of ~740). The paper discloses this. The open
question is whether the head-less/projected split under 8x binarization depends on that raised
resolution.

## What is run

- Configurations `colnomic-multimodal-7b-defres`, `colnomic-multimodal-3b-defres`,
  `colqwen25-3b-defres`: identical to the published ones except `processor_max_pixels` is removed
  (processor default resolution).
- ViDoRe v3, all 19,252 pages, the same 2,419 English queries, int8 cache (same pipeline:
  `r1_embed_corpus.py`, `r1_dump_queries.py`, `r1_grid.py`), recipes `full`, `bin`, `pool50`;
  `eq3` via `r1_spectral.py` if GPU time allows.
- Paired per-query deficits (uncompressed minus compressed, each against its own int8 index);
  one-sided sign-flip non-inferiority test at delta = 0.01, p = (hits+1)/(B+1), B = 1e5, seed 0
  (scripts/r1_cert_tests.py). Reported OUTSIDE the 344-test family (nominal level), plus the
  one-sided test of inferiority (H0: E[d] <= delta) at the same B.

## Prediction

P_defres: each of the three checkpoints still loses MORE than delta = 0.01 nDCG@10 to 8x
binarization at its default resolution (mean paired deficit > 0.01), i.e. none certifies 8x
binarization even nominally.

## Decision rule

- Prediction holds for a checkpoint if its mean `bin` deficit exceeds 0.01 and it is not
  nominally certified (p >= 0.05).
- Falsified for a checkpoint if `bin` certifies nominally (p < 0.05) at default resolution. Any
  falsification is reported in the paper as a resolution dependence of that checkpoint's class.
- Comparison values at the raised resolution (published): ColNomic 7B 0.0113 (ledger aggregate),
  ColNomic 3B 0.0160, ColQwen 0.0194 (ViDoRe 19k, 2,419 queries).
- Native nDCG@10, KB/page and patches/page are reported descriptively for both resolutions.
