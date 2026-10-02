# Pre-registered prediction for `colnomic-multimodal-7b-pre` -- filed before any retrieval score exists

Written by `scripts/_c24_file_prediction.py`, which applies `PREREGISTRATION_widening_RULE.md` mechanically and
was committed before this checkpoint's index existed. The measurement below is the only input.
Filed 2026-10-01T15:27:29Z.

## The reading (200 int8 ViDoRe pages, seed 0)

| quantity | value |
|---|---|
| nominal width `d` | 3584 |
| tokens in the fit sample | 451,523 |
| `k90` (top direction dropped) | 1900 |
| **usable width u** | **53.0%** |
| **top-eigendirection share s** | **0.119** |

## R1, usable width: WIDE (u < 59.0%)

8x binarization CERTIFIES on ViDoRe at high power: its deficit against this checkpoint's own uncompressed index stays below the 0.01 nDCG@10 margin and the pre-registered one-sided non-inferiority null is rejected at alpha = 0.05.

## R2, mean-direction share: NARROW (s <= 0.15)

8x binarization DOES NOT certify, nothing beyond roughly 2-4x does, and EigQ-3 at 2.7x certifies.

## The primary prediction

The two descriptors **disagree**. Per the RULE, the paper's claim is tested by R2: **NARROW**.
R1 says otherwise; if the checkpoint follows R2, that is the second native checkpoint on which the usable-width threshold does not transfer.

## What would falsify it

A checkpoint R2 calls WIDE that fails to certify 8x binarization, or one R2 calls NARROW that
certifies it. Recorded as a falsification of the mean-direction ordering on a fourth family.

## Side predictions (from the RULE)

deficit(EigQ-3) < deficit(EigQ-2) < deficit(EigQ-1); the slides regime equals the ViDoRe regime,
pooling and margin-sitting recipes allowed to lapse.
