# Pre-registration: trained head vs untrained bottleneck at matched width (E1)

Filed 2026-09-30, before any of the cells below marked NEW is scored. Committed to git and
OpenTimestamped (`.ots` beside this file) before the scoring job is launched.

## Question

The paper's claim is that a projection head spends a checkpoint's post-hoc compression budget.
Reviewers (review round 2026-09-30, `docs/research/review_2026-09-30_synthesis.md`) point out
that head presence is confounded with stored width: every head-less representation is >= 768-d
and every projected one <= 320-d. The one comparison that separates "a trained head" from "any
bottleneck of that width" on the SAME backbone family has never been run:

| trained 320-d head (released) | backbone hidden | untrained 320-d bottleneck (this study) |
|---|---|---|
| Tomoro-8B, `embedding_proj_layer` 4096 -> 320 | Qwen3-VL-8B, 4096 | ColEmbed (Qwen3-VL-8B, head-less 4096) -> uncentered PCA-320 |
| Tomoro-4B, `embedding_proj_layer` 2560 -> 320 | Qwen3-VL-4B, 2560 | 4b-v2 (Qwen3-VL-4B, head-less 2560) -> uncentered PCA-320 |

Known confounds, stated now so they are not discovered later: the two members of each pair are
different vendors' fine-tunes of the same backbone family (not the same weights), and Tomoro
stores 1,252 patches per page against 763 for the NVIDIA checkpoints.

## Cells

Corpus: ViDoRe v3, point `all` (19,252 pages), 2,419 English queries, int8 cache, seed s0,
exhaustive scoring. One basis per checkpoint, all cells under `--tag-suffix mwidth`:

| checkpoint | fit tag (basis) | cells | status |
|---|---|---|---|
| ColEmbed `nemotron-colembed-v2-8b` | `vidore19000s0-colembed-k1641` (1,641 comps) | full, pca320, bin-pca320, pca256, bin-pca256, pca128, bin-pca128 | pca320 / bin-pca320 NEW; pca256/128 and bin-pca256/128 were already scored under this basis (`pcacurve`, 2026-09-03: binarization-only deficits 0.0055 and 0.0147) and are re-scored here only so all cells share one run |
| 4b-v2 `nemotron-colembed-v2-4b` | `vidore19000s0-colembed4b` (512 comps) | same seven | all NEW under this suffix; the main grid holds pca320 (vs native 0.0058) and bin-pca256 (vs native 0.0155) from this fit tag, but no bin-pca320 |

Trained-head comparators (already in the battery, per-query exports shipped):
`ts8-19k/bin` (Tomoro-8B, mean deficit 0.0085) and `ts4-19k/bin` (Tomoro-4B, 0.0069).

## Quantity

Binarization-only deficit per query, for the untrained bottleneck:
`d_q(PCA-k) = nDCG@10(pca-k) - nDCG@10(bin-pca-k)` — the PCA-k index is the reference, NOT the
native index (the ledger's `mean_diff` for `bin-pcaK` is against native and includes the PCA
loss; it must not be used). For the trained head: `d_q(head) = nDCG@10(full) - nDCG@10(bin)` from
the Tomoro export.

## Primary test (family of 2, this study only)

For each pair (ColEmbed-PCA320 vs Tomoro-8B; 4b-v2-PCA320 vs Tomoro-4B), paired by query uid:
`Delta = mean_q[d_q(PCA-320) - d_q(head)]`, with a two-sided 95% paired bootstrap CI
(100,000 resamples of queries, seed 0) and Bonferroni over the 2 pairs, i.e. each CI at 97.5%.

Decision rule, applied per pair, in this order:

1. **Equivalent ("untrained ~ trained")**: the 97.5% CI of Delta lies entirely inside
   [-0.005, +0.005] (half the paper's margin).
2. **Head-specific, trained head binarizes better**: CI lower bound > 0.
3. **Trained head binarizes worse**: CI upper bound < 0.
4. Otherwise **inconclusive**.

What each outcome does to the paper's claim:
- (1) on both pairs: the paper may say "at matched width on the same backbone family an
  untrained bottleneck binarizes like the trained head; the budget is spent by the narrowing,
  trained or not".
- (2) on either pair: a head-specific effect exists beyond width; the paper must say so.
- (3): training a head preserves binarization headroom relative to PCA; the paper must say so.
- mixed / inconclusive: reported as such; no sentence about training vs width is licensed.

## Secondary (own family of 6, Bonferroni 0.05/6, reported, not decisive)

Non-inferiority at delta = 0.01 (the paper's test, `r1_cert_tests.noninferiority`, 10^5 flips,
p = (c+1)/(B+1)) of bin-pca-k against pca-k for k in {320, 256, 128} on both checkpoints.
Expected direction from the existing ColEmbed curve: 320 and 256 pass, 128 fails.

## Reporting

Everything here is outside the paper's 344-test battery and is reported as its own family.
Results go to `runs/r1_cert/matched_width_heads.json` with per-cell nDCG, per-query export
paths, Delta, CI, verdict and the secondary p-values. Nothing is dropped: every cell listed is
reported whatever it shows.
