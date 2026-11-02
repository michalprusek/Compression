# Revision plan on Overleaf `44d0427` (2026-09-30)

Base: Matyáš's rewrite `ae7cf5c` (fixed: abstract bypass referent, 0.047/0.078 reconciled, slides
"as filed" now explains the demotion, Limitations narrowed). Fresh build 12/12. Deadline 2026-10-05.

## Claim
A one-bit code needs dimensions to spend; a projection head spends them before the index is
built. So whether a checkpoint survives 8x binarization is readable from its weights, and moving
the bottleneck (imposing one / removing the head) moves the checkpoint across the divide.

## Still wrong in 44d0427
- Abstract l.160 + intro l.185 "lose one to five points": Tomoro-8B/4B lose 0.008/0.007 on ViDoRe.
- l.479-481 "no trained head was compared with an untrained bottleneck of equal width": PCA-128
  on ColEmbed (0.015, same section) IS an untrained 128-d bottleneck vs trained 128-d heads
  (0.011-0.038); ColEmbed PCA-256 binarization-only ~0.007 vs Tomoro-8B 320-d 0.008.
- l.470-471 "raw width alone does not make a representation wide": non sequitur (threshold account).
- l.630-636 mechanism "sign code loses least where energy concentrates": against HF blog / jina-v5.
- Title vs \titlerunning.
- Contributions (i)-(iii) = three claims (salami), §5 title is contribution (ii).

## Experiments
1. bin-pca320 (+ bin-pca256, bin-pca128 re-read vs own full) on ColEmbed and 4b-v2 vs Tomoro-8B/4B
   320-d heads: same Qwen3-VL family, same width, trained vs untrained. Scoring only. Pre-register.
2. Hooked pre-head states (ColPali/ColSmol/ColModernVBERT): W offline vs PCA-128 vs Haar-128.
3. ColNomic-7B bypass (optional, ~12 GPU-h).
4. p=(c+1)/(B+1): demotes exactly one cell, cp-mmdocir/eq3 (14 flips), not in body tables.

## Notes added after review
- The PCA-256 ~0.007 is DERIVED (ledger bin-pca256 minus pca256, both vs native; 0.0055 on the
  k1641 rows). E1 must pair bin-pca320 against pca320 per query (pca320 dump as the "full"
  argument of `noninferiority`), never read `mean_diff` off the CSV.
- Artifact-side: PREREGISTRATION_colsmol_RULE.md:62 excludes MMDocIR to keep `slides-4b/bin`
  corrected, while main.tex l.383 says every demotion was "declared before the cells that caused
  it existed"; widening RULE amendment skipped ColNomic-7B bypass ("decisive instance");
  widening_colpali/colsmol pre-regs have no .ots.
- Process: Matyáš syncs his paper repo -> Overleaf; agree who edits where before rewriting.
