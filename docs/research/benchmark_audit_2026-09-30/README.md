# Benchmark audit, 2026-09-30

Four independent read-only audits of the benchmark behind the ECIR paper (evaluation, operators,
fairness, statistics). Scripts in this directory; results summarised here. None changes the
head-less vs projected split or a headline number; the paper text was corrected where it
misdescribed what the code does (Overleaf, "audit-fixes").

## A. Evaluation correctness (audit_ndcg*.py)
- nDCG@10 = ranx (Järvelin–Kekäläinen linear gain, ideal DCG from all graded qrels, grades 1/2
  kept); an independent re-implementation matches the per-query exports exactly on 6 cells.
- Query counts 2,419 / 1,658 / 2,406; every pair shares query set, pages and qrels; no silent drops.
- F1: byte-identical duplicate pages are tie-broken arbitrarily (torch.topk + unstable argsort).
  Not biased toward compression, but moves borderline labels: with a doc_id tie-break
  nr-mmdocir/bin and ce-mmdocir/bin would certify under correction; head-less max deficit
  0.0043 (worst case 0.0049) vs projected min 0.0068 — the split holds under every resolution.
- F2: 25 ledger rows (ColNomic wide19k eq3, language x fit-size tags) carry an inverted mean_diff
  (fallback to the English full run in r1_frontier.find_reference_run). No paper number uses them.
- F3: 22 ResQ cells have no per-query export (322/344 rebuilt from exports).

## B. Operators and head bypass (audit1-6.py, remote*.py)
- Binarization, int8, PCA (uncentered), PQ, ResQ, EigQ, bin+h, pooling verified against brute
  force; byte ratios match the paper.
- Prefix ladders are sliced from the int8 cache; ColEmbed int8 has 31% zero codes, which
  binarization maps to +1 (sign lost) -> ladders overstate narrow-width loss (f128 0.078 vs
  native d128 0.047). Paper now says so.
- PCA/PQ are fitted on 150k tokens of the scored corpus (not 200 pages); eigenbasis/ResQ on 200
  pages. Transductive but unsupervised; foreign-corpus fits score the same or higher:
  ColNomic pca64@19k 0.6503 (own) vs 0.6531 (500-page) vs 0.6511 (MMDocIR); ColEmbed pca512@19k
  0.6994 vs 0.7026 (MMDocIR); ColQwen pca64 0.6372 vs 0.6389; ColNomic pca64@all 0.5936 vs 0.5960 (slides).
- The dequantized int8 reference is not re-normalized (norms ColEmbed 1.0043 +- 0.0012, 4b-v2
  1.0021 +- 0.0011) while every compressed arm is: favours compression by up to ~0.002 on the
  head-less Qwen3-VL checkpoints (renormalized f4096 full 0.6368 vs raw 0.6349 -> ColEmbed bin
  deficit +0.0011 instead of -0.0009). fp16 twin confirms the verdict.
- Composition order in code is project -> pool -> quantize (paper said pool -> project).

## C. Fairness of model setups
- ColNomic 7B/3B and ColQwen run at processor_max_pixels 1,806,336 (default 602,112): ~3x
  patches. Paper said "resolution stays as shipped" -> corrected. Split unaffected (five
  projected checkpoints at shipped geometry lose 0.007-0.038).
- All other settings match model cards; native nDCG@10 agrees with published ViDoRe v3 numbers;
  int8 parity fails only on the head-less Qwen3-VL side.

## D. Statistics and the negative deficits (audit*.py)
- Independent re-implementation reproduces p-values and bounds.
- Monte-Carlo resolution at B = 1e5 decides cells near 0.05/344 (SD ~3.7 hits at 13):
  slides-4b/bin p ~1.22e-4 at high resolution (certified), nr-mmdocir/bin 1.435e-4 (on the
  threshold), ce-/c4b-mmdocir/bin refused. Recommendation: pre-specified high-B rerun of cells
  within 3 MC-SE.
- 20 negative deficits: all 95% CIs contain zero, count matches noise (18.9 expected), 15 on
  head-less checkpoints; ColEmbed bin: 23.7% of queries better, 23.2% worse, 53% tied.
- Bypass states: ColModernVBERT-pre -0.0075 (one-sided p ~0.003), ColPali-pre -0.0038 (~0.007),
  nominal, direction not filed. Outlier-dimension energy (top dim vs median): ColEmbed 12,511x,
  cmvb-pre 134x, cp-pre 440x, cs-pre 14x, shipped 128-d heads 1.4-1.7x — consistent with sign
  codes neutralising a few very large dimensions (hypothesis, untested).
