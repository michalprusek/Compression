# Decision rule for llama-nemoretriever-colembed-3b-v1 — written BEFORE the spectrum is read

This file exists so the rule cannot be chosen to fit the number. It is written before this
checkpoint's usable width has been computed, before any of its retrieval is scored, and
before its index has finished being built. `PREREGISTRATION_nemoret.md` will record the
measured width and the prediction the rule below produces; neither file is to be edited
afterwards, and results are appended.

The ColPali pre-registration was written after its spectrum was read, which is the protocol
this study has used so far. That is weaker than it needs to be: knowing the number, one can
still choose the threshold. Splitting the rule from the reading removes that freedom.

## Why this rule can be fixed in advance

The paper already contains the calibration. One checkpoint (ColEmbed) read at six widths
gives usable width against the deficit that 8x binarization costs, on int8 caches, ViDoRe:

| nominal d | usable width | binarization deficit | vs margin 0.01 |
|---|---|---|---|
| 4096 | 40.0% | +0.001 | far below |
| 2048 | 50.1% | +0.004 | below |
| 1024 | 59.0% | +0.010 | **at** |
| 512 | 66.5% | +0.018 | above |
| 256 | 72.9% | +0.035 | far above |
| 128 | 78.7% | +0.078 | far above |

The margin is crossed between 59% and 67%. Every native checkpoint measured so far falls
outside that band on one side or the other: ColEmbed 40.1%, then ColPali 69.3%, ColQwen
75.6%, ColNomic 80.3%.

## The rule

Let `u` be this checkpoint's usable width, measured by `scripts/r1_usable_width.py` on 200
int8-cached ViDoRe pages, seed 0 — the same script, sample size and substrate as every row of
the paper's encoder table, chosen so the reading is comparable rather than favourable.

* **u < 59%** → predict the WIDE regime: 8x binarization CERTIFIES on ViDoRe at high power
  (deficit below the 0.01 margin, one-sided non-inferiority rejected at 0.05).
* **u > 67%** → predict the NARROW regime: 8x binarization DOES NOT certify, and nothing
  beyond roughly 2-4x does either.
* **59% <= u <= 67%** → the band where the calibration curve crosses the margin. Predict a
  deficit within +/-0.005 of the margin and record the verdict as genuinely undetermined;
  neither outcome would falsify the descriptor, and we say so before seeing it rather than
  after.

## What falsifies the descriptor

The prediction is wrong, and the descriptor with it, if the measured width lands outside the
crossing band and the regime comes out the other way — a checkpoint below 59% that cannot
certify 8x, or one above 67% that can. This is the first genuinely out-of-sample test the
descriptor gets: every width reading it has been checked against so far belongs either to a
128-dimensional checkpoint or to ColEmbed itself, whose truncation ladder produced the
calibration above. A second natively wide checkpoint, from a different LLM backbone and a
different way of turning a page into tokens, is a case the curve was not fitted on.

## Predictions the rule does NOT make, and why

* **Which operator wins at a matched byte budget.** ColPali falsified the last attempt to
  predict this (we expected EigQ-1 to beat binarization on a visual encoder; binarization won
  by 0.9 points), and the paper's stated conclusion is that operator ranking is a checkpoint
  property that transfers from nothing — not modality, not document length, not the spectrum.
  Predicting it here would contradict our own published position. This checkpoint is instead
  recorded as a fifth observation of that non-transfer.
* **Absolute retrieval quality.** The descriptor is about tolerance, not about how good the
  encoder is; nothing in the paper licenses a prediction of its nDCG.

## Ordering prediction (separate from the regime rule, and cheap to check)

deficit(EigQ-3) < deficit(EigQ-2) < deficit(EigQ-1). This has held on every encoder tested,
and is a monotonicity in bits per coordinate rather than a claim about this checkpoint.

## Corpus prediction (the paper's central claim, applied out of sample)

The ViDoRe and MMDocIR verdicts agree on the REGIME. Recipes sitting on the margin may flip
between corpora — four already do — so the prediction is about the regime, not about every
cell.
