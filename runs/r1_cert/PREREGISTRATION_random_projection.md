# Pre-registration: random-projection bottleneck on ColEmbed (2026-09-30)

Filed before any random-projection index exists or is scored. Reported OUTSIDE the 344-test
family (its own small family, below); nothing here changes a battery verdict.

## Question

Six of the eight shipped projection heads are near-random (runs/r1_cert/head_training.json:
five are a base layer plus a rank-32 LoRA update of 3-16% of its norm, ColSmol's head IS its
random initialisation). The natural null model of a shipped head is therefore an untrained
random projection. Does an untrained random bottleneck of width k, imposed on the head-less
ColEmbed state, lose to 8x binarization like the shipped 128-d heads, or like PCA-k, which keeps
the leading directions?

## Construction

- Checkpoint: nemotron-colembed-v2-8b (4,096-d), ViDoRe v3, all 19,252 pages, all 2,419
  English queries, int8 cache (the substrate of the pcacurve PCA-k rows and of Table 2).
- Basis: one Haar-random orthonormal matrix Q in R^{4096 x 512} per seed (QR of a standard
  Gaussian matrix, columns sign-fixed by diag(R)), seeds 0, 1, 2 (numpy default_rng(seed)).
  rp{k}s{seed} uses the first k columns, k in {128, 320, 512}. Zero mean (no centring, like the
  uncentered PCA the paper uses).
- Operator: exactly the PCA-k code path (bench.mvcomp.transforms.project_multivectors with
  mean 0, then L2-renormalise), applied to BOTH document tokens and query vectors with the SAME
  matrix; bin-rp{k}s{seed} then binarizes documents (pipeline `bin`, asymmetric scoring against
  the full-precision projected query).
- Deficit reported: binarization-only, per query, rp{k}s{seed} minus bin-rp{k}s{seed} (each
  random-k representation against ITS OWN uncompressed index), NOT against the native index.

## Comparison points (already measured, same substrate unless noted)

| representation | 8x binarization deficit |
|---|---|
| PCA-128 (pcacurve: pca128 - bin-pca128) | 0.0147 |
| PCA-256 | 0.0055 |
| PCA-512 | 0.0031 |
| PCA-320 | not yet measured: scored in THIS run (pca320 / bin-pca320) from the same k1641 basis (fit tag vidore19000s0-colembed, first 320 columns), tag suffix rproj |
| prefix-128 (d128-19k/bin, int8) | 0.047 |
| shipped 128-d heads (Table 2, ViDoRe) | 0.011-0.038 |
| Tomoro 320-d heads (ts4/ts8-19k/bin) | 0.0069 / 0.0085 |

## Predictions

- H_rand (primary, k = 128): the seed-mean deficit of random-128 lies INSIDE the shipped-head
  range 0.011-0.038 and is LARGER than PCA-128's 0.0147.
- Secondary: at k = 320 random-k loses more than PCA-320 and is not below Tomoro's 0.0069;
  deficit falls with k (128 > 320 > 512).

## Decision rule

1. Range: report whether each seed's and the seed-mean deficit at k = 128 is inside, below or
   above 0.011-0.038.
2. Random vs PCA at equal k: per query, the paired difference of binarization deficits
   (random-k deficit minus PCA-k deficit, seed-mean per query), one-sided sign-flip test of
   H0: mean difference <= 0 with p = (hits+1)/(B+1), B = 100,000 (scripts/r1_cert_tests.py
   conventions). This small family (k = 128, 320, 512) is Bonferroni-corrected at 0.05/3.
3. Non-inferiority of each bin-rp{k} at delta = 0.01 against rp{k}, same test as the battery,
   reported for completeness, outside the family.

Outcomes: H_rand holds -> "an untrained random bottleneck reproduces the shipped heads'
tolerance; PCA's leading directions do better" (supports: the heads spend the budget without
learned compensation). Random-128 below 0.011 -> random projection tolerates binarization better
than the shipped heads (width-only reading). Random-128 above 0.038 -> even near-random heads
keep useful directions; training/structure matters. Every outcome is reported.
