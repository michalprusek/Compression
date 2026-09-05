# PRE-REGISTRATION RULE: tomoro-colqwen3-8b and tomoro-colqwen3-4b (TomoroAI ColQwen3-embed)

Filed 2026-09-05, before either checkpoint's index existed. `scripts/_c27_tomoro.sh` refuses to
score until `scripts/_c24_file_prediction.py` has turned each checkpoint's measured spectrum into
`PREREGISTRATION_tomoro_8b.md` / `PREREGISTRATION_tomoro_4b.md` by the rules below.

## Why these two

They are 320-dimensional late-interaction heads trained by a third party (Apache-2.0) on the
SAME backbones as NVIDIA's wide checkpoints: Qwen3-VL-8B (ColEmbed 8B, 4,096-d) and Qwen3-VL-4B
(4b-v2, 2,560-d). The paper's "checkpoint, not backbone" so far rests on prefix truncation inside
ColEmbed; here two natively trained heads of different width sit on one backbone. If their
regimes differ from their NVIDIA siblings', tolerance is a property of the trained head and not of
the backbone; if a 320-d head certified 8x binarization, the width/energy mechanism would be
wrong in a way the split claim would survive but the paper would have to say.

## The reading (as for ColSmol)

`scripts/r1_usable_width.py`, 200 int8 ViDoRe pages, seed 0: usable width **u** and the
top-eigendirection (mean-direction) share **s**.

## The rules, verbatim from PREREGISTRATION_colsmol_RULE.md

* R1: u < 59% -> WIDE; u > 67% -> NARROW; else BAND (a deficit within 0.005 of the margin).
* R2: s >= 0.50 -> WIDE; s <= 0.15 -> NARROW; else UNDETERMINED.
* Primary prediction = R2. Falsifier: R2 WIDE and 8x binarization fails to certify under
  correction on ViDoRe 19k, or R2 NARROW and it certifies.
* Side predictions: deficit(EigQ-3) < deficit(EigQ-2) < deficit(EigQ-1); the slides regime
  equals the ViDoRe regime, pooling and margin-sitters allowed to lapse.

## What "the same backbone" adds

Whatever R2 says, the paper reports the pair on each backbone side by side: ColEmbed 8B against
Tomoro 8B, 4b-v2 against Tomoro 4B. A DIFFERENT regime within a pair is the result the paper
claims (checkpoint, not backbone); the SAME regime within both pairs would mean the 320-d heads
tolerate what the wide heads tolerate, which the descriptor (R2) must have predicted for the
pair to count as evidence either way.

## The test family, fixed here

Per checkpoint, ViDoRe 19k: eq1, eq2, eq3, ss8, ss16, ss32, bin, pool50, pcapq128m32 (9);
slides: bin, eq3, pool50, pool33, pool25 (5). Two checkpoints: +28 tests. Together with the
unrotated control's four cells (PREREGISTRATION_unrotated_control.md) the battery goes from 276
to 308 and the Bonferroni threshold from 1.81e-4 to 1.62e-4. **Declared consequence, checked
against the committed battery: `slides-4b/bin` (p = 1.80e-4) drops from corrected to nominal, and
nothing else moves** (the next cells, `ce-mmdocir/bin` and `nr-mmdocir/bin` at 1.5e-4, stay
corrected). The paper's "tightest certificate in the battery" sentence is rewritten to say so.
MMDocIR is again outside the family for both checkpoints (it may be scored as a check).

## Not predicted

Absolute quality, which operator wins at matched bytes, the position inside a bin.
