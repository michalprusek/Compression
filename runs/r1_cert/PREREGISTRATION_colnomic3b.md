# Pre-registered prediction for `colnomic-multimodal-3b` -- filed before any retrieval score exists

Written by `scripts/_c24_file_prediction.py`, which applies `PREREGISTRATION_colnomic3b_RULE.md` mechanically and
was committed before this checkpoint's index existed. The measurement below is the only input.
Filed 2026-09-06T13:13:56Z.

## The reading (200 int8 ViDoRe pages, seed 0)

| quantity | value |
|---|---|
| nominal width `d` | 128 |
| tokens in the fit sample | 451,523 |
| `k90` (top direction dropped) | 99 |
| **usable width u** | **78.0%** |
| **top-eigendirection share s** | **0.181** |

## R1, usable width: NARROW (u > 67.0%)

8x binarization DOES NOT certify, and nothing beyond roughly 2-4x does either.

## R2, mean-direction share: UNDETERMINED (0.15 < s < 0.5)

No regime verdict from this descriptor.

## The primary prediction

The two descriptors **disagree**. Per the RULE, the paper's claim is tested by R2: **UNDETERMINED**.
R1 says otherwise; if the checkpoint follows R2, that is the second native checkpoint on which the usable-width threshold does not transfer.

## What would falsify it

A checkpoint R2 calls WIDE that fails to certify 8x binarization, or one R2 calls NARROW that
certifies it. Recorded as a falsification of the mean-direction ordering on a fourth family.

## Side predictions (from the RULE)

deficit(EigQ-3) < deficit(EigQ-2) < deficit(EigQ-1); the slides regime equals the ViDoRe regime,
pooling and margin-sitting recipes allowed to lapse.
