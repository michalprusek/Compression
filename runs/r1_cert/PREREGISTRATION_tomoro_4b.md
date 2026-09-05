# Pre-registered prediction for `tomoro-colqwen3-4b` -- filed before any retrieval score exists

Written by `scripts/_c24_file_prediction.py`, which applies `PREREGISTRATION_tomoro_RULE.md` mechanically and
was committed before this checkpoint's index existed. The measurement below is the only input.
Filed 2026-09-05T16:33:04Z.

## The reading (200 int8 ViDoRe pages, seed 0)

| quantity | value |
|---|---|
| nominal width `d` | 320 |
| tokens in the fit sample | 249,653 |
| `k90` (top direction dropped) | 206 |
| **usable width u** | **64.6%** |
| **top-eigendirection share s** | **0.100** |

## R1, usable width: BAND (59.0 <= u <= 67.0%)

The crossing band. Predict a deficit within +-0.005 of the 0.01 margin (i.e. 0.005 to 0.015) and record the verdict as genuinely undetermined: neither outcome falsifies the descriptor.

## R2, mean-direction share: NARROW (s <= 0.15)

8x binarization DOES NOT certify, nothing beyond roughly 2-4x does, and EigQ-3 at 2.7x certifies.

## The primary prediction

The two descriptors **cannot be compared**. Per the RULE, the paper's claim is tested by R2: **NARROW**.


## What would falsify it

A checkpoint R2 calls WIDE that fails to certify 8x binarization, or one R2 calls NARROW that
certifies it. Recorded as a falsification of the mean-direction ordering on a fourth family.

## Side predictions (from the RULE)

deficit(EigQ-3) < deficit(EigQ-2) < deficit(EigQ-1); the slides regime equals the ViDoRe regime,
pooling and margin-sitting recipes allowed to lapse.
