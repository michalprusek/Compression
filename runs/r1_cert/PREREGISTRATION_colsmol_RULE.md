# PRE-REGISTRATION RULE: colsmol-500m (vidore/colSmol-500M)

Filed 2026-09-04, before this checkpoint's index existed. `scripts/_c24_colsmol.sh` refuses to
score until `scripts/_c24_file_prediction.py` has turned the measured spectrum into
`PREREGISTRATION_colsmol.md` by the rules below, mechanically, with no human between the
measurement and the prediction.

## Why this checkpoint

The narrow bin holds fine-tunes of Qwen2.5-VL (ColNomic, ColQwen), PaliGemma (ColPali) and the
ModernVBERT encoder; the wide bin is NVIDIA's Nemotron family. ColSmol-500M is a LoRA fine-tune of
SmolVLM-500M-Instruct (Idefics3: SigLIP tower, SmolLM2-360M decoder, 128-d head), MIT-licensed,
and the cheapest visual late-interaction checkpoint available. It is a fourth backbone family for
the narrow bin, and the first checkpoint whose regime is predicted from BOTH descriptors the paper
discusses, filed before any retrieval is scored.

## The reading

`scripts/r1_usable_width.py` on 200 int8-cached ViDoRe pages, seed 0 (the paper's Table 1
protocol), recorded under the label `colsmol-500m` in `runs/r1_cert/usable_width.json`. Two numbers
from that one measurement:

* **u**, usable width = k90 / (d - 1) with the top eigendirection dropped;
* **s**, the share of token energy in the top uncentered eigendirection (`lambda_top1_share`),
  the shared-mean direction the paper's Sec. 5 calls the quantity that does the work.

## The rules

* **R1 (usable width, the rule of `PREREGISTRATION_colembed4b_RULE.md`):**
  u < 59% -> WIDE; u > 67% -> NARROW; 59 <= u <= 67 -> BAND (no verdict).
* **R2 (mean-direction share, the paper's cross-checkpoint ordering):**
  s >= 0.50 -> WIDE; s <= 0.15 -> NARROW; 0.15 < s < 0.50 -> UNDETERMINED (no native checkpoint
  has been observed there: the wide ones read 0.52-0.87, the narrow ones 0.06-0.13).
* **Primary prediction = R2.** Sec. 5 of the paper claims the share orders NATIVE checkpoints and
  that usable width's threshold does not transfer off the truncation ladder it was fitted on
  (ColModernVBERT: R1 said wide, R2 said narrow, the checkpoint was narrow). If R1 and R2 disagree
  again, R2 is what the paper's claim stands on and R1's failure is a second instance of the same
  pattern. If R2 is wrong, the ordering claim is falsified on a fourth family and the paper says so.

## What each regime predicts

* WIDE: 8x binarization certifies under Bonferroni correction on ViDoRe at 19,252 pages, all
  2,419 English queries (deficit below 0.01, one-sided non-inferiority null rejected).
* NARROW: 8x binarization does not certify, nothing beyond roughly 2-4x does, and EigQ-3 at 2.7x
  certifies (secondary; it has on every narrow encoder on ViDoRe).
* Both: deficit(EigQ-3) < deficit(EigQ-2) < deficit(EigQ-1), monotone in bits per coordinate.
* Slides (secondary): the same regime as on ViDoRe; pooling certificates and margin-sitting
  recipes may lapse without falsifying anything, as the slides pre-registration allowed.

## Falsifiers

A checkpoint R2 calls WIDE that fails to certify 8x binarization, or one R2 calls NARROW that
certifies it. Either is recorded as a falsification of the mean-direction ordering. R1's verdict
is recorded beside it either way.

## The test family, fixed here

ViDoRe 19k cells: eq1, eq2, eq3, ss8, ss16, ss32, bin, pool50, pcapq64m16 (9, the same nine as
ColPali and ColModernVBERT). Slides cells: bin, eq3, pool50, pool33, pool25 (5). The battery grows
from 262 to 276 tests; the Bonferroni threshold moves from 1.91e-4 to 1.81e-4. Declared
consequence, checked against the committed battery: **no existing corrected certificate demotes**
(the tightest, `slides-4b/bin` at p = 1.80e-4, stays corrected up to N = 277). **MMDocIR is not in
this checkpoint's family**: adding its nine cells would push N to 285 and demote `slides-4b/bin` by
family growth alone. If MMDocIR is scored later it is reported outside the family, as a check and
not a certificate.

## Caveat carried from the ColModernVBERT rule

At 500M parameters the per-query deficit distribution may be degenerate; the minimum detectable
effect is read beside every verdict, and a refusal on power is reported as such, not as an effect.

## What this file does not predict

Absolute retrieval quality, which operator wins at matched bytes, and the position inside a bin.
