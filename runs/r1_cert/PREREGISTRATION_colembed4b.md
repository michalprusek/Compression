# Pre-registered prediction for `nemotron-colembed-v2-4b` -- filed before any retrieval score exists

Written by `scripts/_c19_file_prediction.py`, which applies
`PREREGISTRATION_colembed4b_RULE.md` mechanically and was itself committed before this checkpoint's index
existed. The measured width below is the only input; the mapping from it to the prediction was
fixed in advance and is not editable here.

Filed 2026-09-03T10:24:16Z.

## The reading

Measured by `scripts/r1_usable_width.py` on 200 int8-cached ViDoRe pages, seed 0 -- the same
script, sample size, seed and substrate as every row of the paper's encoder table.

| quantity | value |
|---|---|
| nominal width `d` | 2560 |
| tokens in the fit sample | 152,627 |
| `k90` (directions holding 90% of energy, top direction dropped) | 860 |
| **usable width** | **33.6%** |
| share of energy in the top eigendirection | 0.868 |

## The regime this licenses

**33.6% falls in the WIDE branch** (u < 59.0%).

8x binarization CERTIFIES on ViDoRe at high power: its deficit against this checkpoint's own uncompressed index stays below the 0.01 nDCG@10 margin and the pre-registered one-sided non-inferiority null is rejected at alpha = 0.05.

## What would falsify it

This checkpoint reads below 59.0% and FAILS to certify 8x binarization. That is the descriptor's primary falsifier and it is recorded as one.

## The two side predictions the rule also makes

* **Ordering.** deficit(EigQ-3) < deficit(EigQ-2) < deficit(EigQ-1), monotone in bits per
  coordinate. It has held on every encoder tested so far.
* **Corpus.** The ViDoRe and MMDocIR verdicts agree on the *regime*. Recipes sitting on the
  margin may flip; under the buffer rule a certificate carried at a deficit above 0.003 is the
  one at risk, and pooling is at risk at any deficit.

## What this file does NOT predict

Which operator wins at a matched byte budget, absolute retrieval quality, and where inside its
bin the checkpoint falls. The rule file states why for each.
