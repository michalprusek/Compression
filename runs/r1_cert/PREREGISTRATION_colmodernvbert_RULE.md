# Decision rule for ModernVBERT/colmodernvbert — written BEFORE the spectrum is read

Written while this checkpoint's index is empty: no page embedded, no usable width computed, no
retrieval scored. `PREREGISTRATION_colmodernvbert.md` will record the measured width and the
prediction this rule produces. Neither file is edited afterwards; results are appended.
`scripts/_c19h_colmodernvbert.sh run` refuses to score until the prediction file exists.

## Why this checkpoint, and what it is NOT for

Every 128-dimensional encoder in the study is a LoRA fine-tune of a multi-billion-parameter
decoder LLM: ColNomic and ColQwen on Qwen2.5-VL, ColPali on PaliGemma. So the paper's narrow
bin is confounded — "narrow encoders stop between 2× and 4×" could be a fact about that family
rather than about width. ColModernVBERT emits the same 128 dimensions per token from a **250M
bidirectional encoder with no LLM decoder at all**, and is MIT-licensed, which also makes it the
second permissively licensed visual late-interaction checkpoint in the table.

This is a **confound test, not a boundary test**. Unlike the 4b-v2 run, nobody expects a
surprise about which bin it lands in: three native 128-d checkpoints already read 69–80% usable
width and the descriptor's narrow branch is not in doubt. What is in doubt is whether that
behaviour survives dropping the LLM backbone. A prediction that is expected to succeed is still
worth filing, because the informative outcome here is the failure, and a failure recorded after
the fact reads as a discovery rather than as a refutation.

## The rule

Identical to `PREREGISTRATION_colembed4b_RULE.md`, and deliberately not re-derived: the same
band, the same script, the same sample and substrate. Let `u` be this checkpoint's usable width,
measured by `scripts/r1_usable_width.py` on **200 int8-cached ViDoRe pages, seed 0**.

* **u < 59%** → WIDE regime: 8× binarization certifies on ViDoRe at high power.
* **u > 67%** → NARROW regime: 8× binarization does NOT certify, and nothing beyond roughly
  2–4× does either.
* **59% ≤ u ≤ 67%** → the crossing band: predict a deficit within ±0.005 of the margin and
  record the verdict as genuinely undetermined.

## What falsifies the descriptor, and what falsifies the width story instead

The ordinary falsifier is the same as everywhere: the width lands outside the band and the
regime comes out the other way.

This checkpoint carries a second one that no other checkpoint can. If `u` lands in the narrow
band (as expected) **and 8× binarization certifies anyway**, then the narrow bin's wall was
never about width; it was about the LLM-backbone family that happens to fill the bin, and the
paper's central contrast is confounded. That would be the most damaging single result this
campaign could produce, which is exactly why it is worth spending 4.5 GB and twenty minutes on.

## Predictions this rule does NOT make

* **Absolute quality.** A 250M encoder is expected to retrieve worse than 3–8B ones. The
  descriptor is about tolerance, not about how good the encoder is, and a low nDCG@10 neither
  supports nor undermines anything here. It does bear on one thing, stated in advance: if this
  checkpoint's uncompressed quality is so low that its per-query score distribution is
  degenerate, the certificate's power changes, and that is a reason to read its minimum
  detectable effect beside its verdict rather than to reinterpret the verdict.
* **Which operator wins at a matched byte budget.** Sixth observation of that non-transfer.
* **Where in the narrow band it falls.** The paper claims usable width separates the bins and
  explicitly does not rank within them; three narrow checkpoints already order the wrong way.

## Ordering prediction (cheap to check, same as everywhere)

deficit(EigQ-3) < deficit(EigQ-2) < deficit(EigQ-1). Monotone in bits per coordinate.

## Corpus prediction

ViDoRe and MMDocIR agree on the **regime**. Under the buffer rule now in Section 6, a
certificate carried at a deficit above 0.003 is the one at risk, and pooling is at risk at any
deficit.
