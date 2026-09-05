# Pre-registered prediction for `tomoro-colqwen3-8b` -- filed before any retrieval score exists

Written by `scripts/_c24_file_prediction.py`, which applies `PREREGISTRATION_tomoro_RULE.md` mechanically and
was committed before this checkpoint's index existed. The measurement below is the only input.
Filed 2026-09-05T13:22:31Z.

## The reading (200 int8 ViDoRe pages, seed 0)

| quantity | value |
|---|---|
| nominal width `d` | 320 |
| tokens in the fit sample | 249,653 |
| `k90` (top direction dropped) | 214 |
| **usable width u** | **67.1%** |
| **top-eigendirection share s** | **0.121** |

## R1, usable width: NARROW (u > 67.0%)

8x binarization DOES NOT certify, and nothing beyond roughly 2-4x does either.

## R2, mean-direction share: NARROW (s <= 0.15)

8x binarization DOES NOT certify, nothing beyond roughly 2-4x does, and EigQ-3 at 2.7x certifies.

## The primary prediction

The two descriptors **agree**. Per the RULE, the paper's claim is tested by R2: **NARROW**.


## What would falsify it

A checkpoint R2 calls WIDE that fails to certify 8x binarization, or one R2 calls NARROW that
certifies it. Recorded as a falsification of the mean-direction ordering on a fourth family.

## Side predictions (from the RULE)

deficit(EigQ-3) < deficit(EigQ-2) < deficit(EigQ-1); the slides regime equals the ViDoRe regime,
pooling and margin-sitting recipes allowed to lapse.
