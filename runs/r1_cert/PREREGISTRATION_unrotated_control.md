# PRE-REGISTRATION: the unrotated scalar-quantization control (uq-b)

Filed 2026-09-05, before any uq cell was scored. `scripts/_c30_unrotated.sh`.

## What it is

EigQ-b (Sec. 3) rotates each token into the checkpoint's eigenbasis, scales each coordinate by
its spectral scale and stores b Lloyd-Max bits per coordinate. The Haar-random control (rq-b)
replaces the eigenbasis by a random orthogonal one and certifies wherever EigQ-b does, which the
paper reads as "magnitude bits after ANY decorrelating rotation". uq-b removes the rotation
altogether: identity basis, per-coordinate scale from the same 200-page second moment, the same
Lloyd-Max grid and byte budget (bd/8 per token).

## Prediction

Rotation is part of the mechanism: on ColNomic at ViDoRe 19k and MMDocIR, uq-3 (2.7x) and uq-2
(4x) lose MORE than EigQ-3 and EigQ-2 at the same bytes, by more than 0.002, and uq-2 does not
certify under correction where EigQ-2 does. Falsifier: uq-b within 0.002 of EigQ-b and certified
wherever EigQ-b is, on both corpora, which would mean the rotation is decorative and the paper's
mechanism sentence reduces to "magnitude bits".

## Family

Four cells enter the battery as controls: wide19k/uq2, wide19k/uq3, mmdocir/uq2, mmdocir/uq3
(ColNomic, the same cells rq-b occupies). The other narrow encoders get uq-b descriptively on
ViDoRe 19k only. Family growth is priced together with the Tomoro checkpoints in
PREREGISTRATION_tomoro_RULE.md (276 -> 308).
