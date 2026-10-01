# Pre-registration: paired difference-in-deficit tests (family P) and ColEmbed PCA-k + binarization certificates (family C)

Filed 2026-10-01, before any test below was run. Both families are reported OUTSIDE the
344-test battery (runs/r1_cert/noninferiority.json) and are corrected only within themselves;
neither changes that battery's denominator or any of its verdicts.

**What is and is not new.** Every per-cell mean deficit entering these tests is already public
(noninferiority.json, widening_eval_*.json, runs/r1_frontier.csv tag `pcacurve`). The point
estimates were therefore known at filing. What this file fixes in advance is the paired
procedure, the cell list, the family, the correction and the decision rules -- not the numbers.

## Common conventions
- Per-query nDCG@10 by ranx with ties broken score desc, doc_id asc (bench/eval/ties.py), via
  `r1_cert_tests.per_query`. Per-query values are read from runs/r1_cert/per_query/*.csv.gz
  where an export exists; otherwise recomputed from the run's run.parquet with that function.
- Deficit d(q) = nDCG@10(full) - nDCG@10(compressed) for one query, the full run being the
  SAME checkpoint's uncompressed int8 index on the same corpus.
- B = 100,000 sign flips, flip stream `np.random.default_rng(0)` exactly as in
  `r1_cert_tests.signflip_hits`; p = (hits + 1) / (B + 1).

## Family P -- paired differences in 8x-binarization deficit; two-sided; Holm over 9 tests, alpha 0.05
Side A is always the projected / narrower state, side B the wide / head-less one, so the
paper's claim predicts mean(d_A - d_B) > 0 in every row.
Statistic: over the shared query uids, x(q) = d_A(q) - d_B(q); report mean, normal-approximation
95% CI (mean +- 1.96 SD/sqrt(n)), and the fractions of queries with x > 0, x < 0, x = 0.
Test: H0: the distribution of x is symmetric about 0. hits = number of the B sign patterns f
with |mean(f * |x|)| >= |mean(x)| (minus 1e-12 for float ties). Two-sided p = (hits+1)/(B+1).

| # | A (projected / narrow) | B (wide / head-less) | corpus | A export | B export |
|---|---|---|---|---|---|
| 1 | Tomoro-8B (320-d head) | ColEmbed-8B | ViDoRe 19k | ts8-19k__bin | ce-19k__bin |
| 2 | Tomoro-8B | ColEmbed-8B | slides | slides-ts8__bin | slides-ce__bin |
| 3 | Tomoro-4B (320-d head) | ColEmbed-4b-v2 | ViDoRe 19k | ts4-19k__bin | c4b-19k__bin |
| 4 | Tomoro-4B | ColEmbed-4b-v2 | slides | slides-ts4__bin | slides-4b__bin |
| 5 | ColEmbed-d128 | ColEmbed-8B | ViDoRe 19k | d128-19k__bin | ce-19k__bin |
| 6 | ColEmbed-d128 | ColEmbed-8B | MMDocIR | d128-mmdocir__bin | ce-mmdocir__bin |
| 7 | ColModernVBERT (shipped) | ColModernVBERT head bypassed | ViDoRe 19k | cmvb-19k__bin | runs `*_colmodernvbert-pre_vidore_v3_image_r1_all_s0_{full,bin}` |
| 8 | ColPali v1.3 (shipped) | ColPali head bypassed | ViDoRe 19k | colpali19k__bin | runs `*_colpali-v1.3-pre_..._{full,bin}` |
| 9 | ColSmol-500M (shipped) | ColSmol head bypassed | ViDoRe 19k | cs-19k__bin | runs `*_colsmol-500m-pre_..._{full,bin}` |

Decision: row i "differs" if its Holm-adjusted p < 0.05; it supports the claim if it differs
AND mean > 0. A row that differs with mean < 0 is reported as contradicting the claim.
A row that does not differ is reported as "no detectable difference", never as equivalence.

## Family C -- ColEmbed PCA-k + binarization vs the NATIVE int8 index; one-sided; Bonferroni over 3 tests, alpha 0.05
Reference: the native ColEmbed-8B int8 full index on ViDoRe 19k
(`*_nemotron-colembed-v2-8b_vidore_v3_image_r1_all_s0_full`, = ndcg10_full of ce-19k__bin;
asserted equal before use). Compressed: the `pcacurve` runs, PCA basis
`vidore19000s0-colembed-k1641` (uncentered, fitted on ViDoRe 19k), 2,419 queries:

| cell | run dir (kajman runs/) | ratio vs int8 |
|---|---|---|
| C1 bin-pca1641 | 20260903-122459_..._all_s0_bin-pca1641_pcacurve | ~20x |
| C2 bin-pca1024 | 20260903-122459_..._all_s0_bin-pca1024_pcacurve | 32x |
| C3 bin-pca512  | 20260903-122459_..._all_s0_bin-pca512_pcacurve  | 64x |

No pcacurve runs exist on MMDocIR or slides and none are created, so the family is exactly
these 3 tests. Test: the battery's non-inferiority test at delta = 0.01
(`r1_cert_tests.noninferiority`, margin-shifted one-sided sign flip). Certified if
p < 0.05/3. Also reported per cell: mean nDCG@10, mean deficit, bytes/page from meta.json
(KB = 1,024 B), and ratio to the native index's bytes/page.
Caveat filed in advance: the int8 reference is not re-normalized and favours compression by up
to ~0.002 on ColEmbed (benchmark audit 2026-09-30, B); this is noted, not corrected.
