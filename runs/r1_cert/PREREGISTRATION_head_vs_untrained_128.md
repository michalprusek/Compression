# Pre-registration: the published head vs untrained 128-d projections of the SAME state (E2)

Filed 2026-09-30, before any cell below is scored; committed and OpenTimestamped first.
Companion to `PREREGISTRATION_matched_width_heads.md` (E1). E1 compares a trained head with an
untrained bottleneck across two vendors' fine-tunes of one backbone family; E2 removes that
confound entirely: one checkpoint, one forward pass, one set of stored tokens.

## Material

The three head-bypassed caches of the paper's "Removing the head" intervention, already on
disk: ViDoRe v3 `all` (19,252 pages), int8, the L2-normalized hidden states each checkpoint's
head reads (`colpali-v1.3-pre` 2,048-d, `colsmol-500m-pre` 960-d, `colmodernvbert-pre` 768-d),
2,419 English queries. Nothing is re-embedded.

## Arms (each: projected index "full", and the same index binarized, 8x against its int8 cache)

| arm | 128-d projection applied to the cached pre-head state | trained? |
|---|---|---|
| H (shipped) | the checkpoint's own shipped index (parent cache, battery cells `colpali19k/bin`, `cs-19k/bin`, `cmvb-19k/bin`) | yes, with bias and on the un-normalized state |
| W | the published head's effective weight W (LoRA merged, read as head(I) - head(0)), no bias, applied offline to the normalized cached state, re-normalized | yes |
| P | uncentered PCA-128, fitted with `r1_fit.py` on the ladder point 19000/s0 pages (the paper's fit convention), 150k sampled vectors | no |
| R | Haar-random 128-d orthonormal projection (QR of a Gaussian, seed 0) | no |

**Hook validation.** Arm W's full-precision nDCG@10 should reproduce arm H's (the shipped
index) within 0.002. It can fail for three stated reasons: the head's bias (dropped by W), the
normalization before the head (the cache stores h/|h|, the model applies the head to h), and the
int8 cast of the cached state. The size of |b| relative to |W h| is recorded. If W fails
validation it is still reported, as "the trained weight on the stored tokens", but arm H is the
trained comparator for the primary test either way.

## Quantity

Binarization-only deficit per query, each arm against its own full-precision projected index:
`d_q(X) = nDCG@10(X) - nDCG@10(bin X)`.

## Primary test (family of 3, this study only)

Per checkpoint, paired by query uid: `Delta_P = mean_q[d_q(P) - d_q(H)]`, two-sided paired
bootstrap CI (100,000 resamples, seed 0) at 1 - 0.05/3 (Bonferroni over the 3 checkpoints).

1. **Equivalent** ("untrained ~ trained"): CI inside [-0.005, +0.005].
2. **Head-specific, trained head binarizes better**: CI lower bound > 0.
3. **Trained head binarizes worse**: CI upper bound < 0.
4. Otherwise **inconclusive**.

Consequences for the paper exactly as in E1: (1) on all three licenses "the budget is spent by
the narrowing, trained or not"; (2) anywhere means a head-specific effect beyond width must be
reported; mixed or inconclusive licenses no sentence about training vs width.

## Secondary (reported, own family of 6 at Bonferroni 0.05/6, not decisive)

`Delta_R` (Haar vs H) and `Delta_W` (W vs H) per checkpoint, same CI construction; plus the
paper's non-inferiority test (delta = 0.01, 10^5 flips, p = (c+1)/(B+1)) of bin X against X for
X in {W, P, R}, reported as its own family.

## Reporting

`runs/r1_cert/head_vs_untrained_128.json`: per arm and checkpoint the nDCG, per-query export
paths, the hook-validation gap and |b|/|Wh|, Delta with CI and verdict. Every cell reported.
Outside the paper's 344-test battery.
