# Decision rule for nemotron-colembed-vl-4b-v2 — written BEFORE the spectrum is read

This file is written before this checkpoint's index exists at all: no page of it has been
embedded, no usable width computed, no retrieval scored. `PREREGISTRATION_colembed4b.md` will
record the measured width and the prediction this rule produces. Neither file is edited
afterwards; results are appended.

The ordering is the evidence, so it is worth stating what makes it checkable here. The kajman
working copy is an rsync target, not a git repository, so the commit that carries this file in
the local repository is the timestamp that matters. It is committed before
`scripts/_c19_colembed4b_prep.sh` is allowed to start, and the scoring chain refuses to run
until the prediction file exists.

## Why this checkpoint, and why it is the sharpest test available

The paper's Figure 1 sweeps ColEmbed prefix-truncated to six widths and finds the 0.01 margin
crossed at **59–67% usable width**. Every native checkpoint measured so far sits outside that
band on one side or the other: ColEmbed 40.1%, NemoRet 38.7%, then ColPali 69.3%, ColQwen
75.6%, ColNomic 80.3%. The band itself has therefore never been tested on anything but
truncations of one checkpoint, which is exactly the objection a reviewer raises: the band could
be an artifact of prefix-truncation rather than a property of encoders.

`nvidia/nemotron-colembed-vl-4b-v2` emits **2,560 dimensions per token**, built on
Qwen3-VL-4B-Instruct. It is the first released checkpoint to sit in the mid-width gap between
our wide bin (3,072–4,096) and our narrow bin (128). Whatever it reads, it is informative:

* a reading **outside** the band tests whether the regime follows the descriptor on a fresh,
  natively mid-width model — the first genuinely out-of-sample test of the band's *sides*;
* a reading **inside** the band fills the boundary region, which currently contains no native
  checkpoint at all, and the paper reports that as an undetermined cell rather than a win.

There is no reading that makes this run uninformative, and no reading that lets us claim a
success by choosing how to describe it afterwards. That is the point of fixing the rule first.

## The rule

Let `u` be this checkpoint's usable width, measured by `scripts/r1_usable_width.py` on **200
int8-cached ViDoRe pages, seed 0** — the same script, sample size, seed and substrate as every
row of the paper's encoder table, chosen so the reading is comparable rather than favourable.
The substrate is named here, before the number is known, because on ColEmbed the two substrates
disagree by 11.5 points (40.1% int8 against 28.6% fp16) and a rule that left the substrate open
would leave the freedom to take whichever reading fell in the friendlier band.

* **u < 59%** → predict the **WIDE** regime: 8× binarization CERTIFIES on ViDoRe at high power,
  its deficit against this checkpoint's own uncompressed index staying below the 0.01 nDCG@10
  margin with the pre-registered one-sided non-inferiority null rejected at α = 0.05.
* **u > 67%** → predict the **NARROW** regime: 8× binarization DOES NOT certify, and nothing
  beyond roughly 2–4× does either.
* **59% ≤ u ≤ 67%** → the crossing band. Predict a deficit within ±0.005 of the margin and
  record the verdict as genuinely undetermined. Neither outcome falsifies the descriptor, and
  we say so before seeing it rather than after.

## What falsifies the descriptor

The measured width lands **outside** the band and the regime comes out the other way: a
checkpoint below 59% that cannot certify 8× binarization, or one above 67% that can.

A second, weaker falsifier applies only to the band case. If `u` lands inside 59–67% and the
deficit comes out far from the margin in either direction — beyond the ±0.005 predicted above,
so below 0.005 or above 0.015 — the band is not where the transition happens for native
checkpoints, and Figure 1's calibration does not transfer off ColEmbed's truncation ladder.
That is a weaker failure than the first, and it is recorded as one.

## Predictions this rule does NOT make, and why

* **Which operator wins at a matched byte budget.** ColPali falsified the last attempt to
  predict this, and the paper's stated conclusion is that operator ranking is a checkpoint
  property transferring from nothing — not modality, not document length, not the spectrum.
  Predicting it here would contradict our own published position. This checkpoint is recorded
  as a sixth observation of that non-transfer.
* **Absolute retrieval quality.** The descriptor is about tolerance, not about how good the
  encoder is. Its published ViDoRe v3 average (61.42 nDCG@10, third on the leaderboard as of
  2026-01-26) is not a prediction of anything we measure, and our numbers are not comparable to
  it: different query set, different pool, different scoring substrate.
* **Where in the wide bin it falls.** The paper claims usable width separates the bins and
  explicitly does not rank within them.

## Ordering prediction (separate from the regime rule, and cheap to check)

deficit(EigQ-3) < deficit(EigQ-2) < deficit(EigQ-1). Monotone in bits per coordinate; it has
held on every encoder tested so far.

## Corpus prediction (the paper's central claim, applied out of sample)

The ViDoRe and MMDocIR verdicts agree on the **regime**. Recipes sitting on the margin may flip
between corpora — five already do — so this is a claim about the regime, not about every cell.
Under the buffer rule now in Section 6, a certificate carried at a deficit **above 0.003** is
the one at risk, and pooling is at risk at any deficit.

## A provenance note, stated before the result

This checkpoint is NVIDIA's, as both current members of the wide bin are. If it reads wide and
certifies, the wide bin becomes three checkpoints from one vendor, and the Limitations sentence
about lineage confounding gets *stronger*, not weaker. It cannot resolve that confound and is
not run in order to. What it tests is the descriptor's band, at a width no released checkpoint
has occupied.
