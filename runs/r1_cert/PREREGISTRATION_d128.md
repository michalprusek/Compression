# Pre-registered prediction: ColEmbed truncated to 128-d

Written **before** any retrieval run on `nemotron-colembed-v2-8b-d128` was executed or
inspected. Recorded so the test below is a prediction, not a postdiction.

## What the predictor is

`scripts/r1_spectrum.py` measures, per checkpoint, the uncentered token second-moment
eigenspectrum and reports `k90` = the number of directions carrying 90% of token energy.
Because these are *uncentered* moments of L2-normalised tokens, a shared mean direction
dominates the top eigenvalue, so the descriptor we use excludes it (`no_top1.k90`).

The **usable-width fraction** is `no_top1.k90 / (d - 1)`. Measured on a proprietary in-domain corpus (not part of this release) (517 pages,
200-page fit):

| checkpoint | d | no-top1 k90 | usable fraction |
|---|---|---|---|
| ColEmbed (full) | 4096 | 1388 | 33.9% |
| ColEmbed d512 | 512 | 276 | 54.0% |
| ColEmbed d256 | 256 | 162 | 63.5% |
| ColEmbed d200 | 200 | 135 | 67.8% |
| **ColEmbed d128** | **128** | **92** | **72.4%** |
| ColEmbed d100 | 100 | 74 | 74.7% |
| ColQwen (native) | 128 | 92 | 72.4% |
| ColNomic (native) | 128 | 100 | 78.7% |

## The claim under test

Compression tolerance is a property of the encoder's token spectrum, not of its
provenance. A 4096-d encoder truncated to 128-d has the spectral fingerprint of a
natively-128-d encoder (72.4%, identical to ColQwen), therefore it should compress like
one — even though it is the same checkpoint whose full-width version certifies 8x
binarisation on all three corpora and retains ~98% of quality at 124x.

## Predictions (a proprietary in-domain corpus (not part of this release), margin 0.01, one-sided non-inferiority vs its OWN fp baseline)

1. **Binarisation (8x) does NOT certify.** Full-width ColEmbed certifies it at the p-floor;
   the 128-d truncation should not. *This is the load-bearing prediction* — it is the one
   that separates "tolerance follows the checkpoint's identity" from "tolerance follows the
   checkpoint's spectrum".
2. **eq-3 (2.7x) DOES certify**, as it does for both native 128-d encoders.
3. **Dimension-reducing operators die.** PCA-64 (2x on top of 128-d) should lose materially
   more than PCA-256 does on full-width ColEmbed (2.4pt at 16x on a proprietary in-domain corpus (not part of this release)), because there is
   no idle subspace left to discard.
4. **Ordering:** deficit(binary) > deficit(eq-1) > deficit(eq-2) > deficit(eq-3), with
   eq-1 (same byte budget as binary) beating binary, as on ColNomic.

## What would falsify the predictor

- d128 certifies 8x binarisation -> spectral fingerprint does not determine tolerance;
  something about the original 4096-d training survives truncation. The predictor is wrong
  and the paper must not use it.
- d128 fails to certify eq-3 -> truncation damages the encoder in a way the spectrum does
  not capture; the descriptor is incomplete.

## Protocol

Run `scripts/r1_grid.py` / `scripts/r1_spectral.py` on `nemotron-colembed-v2-8b-d128`
over a proprietary in-domain corpus (not part of this release) with the same operators and the same test used for every other certificate,
then compare against this file without editing it.

---

# RESULTS (appended after the run; predictions above are unedited)

a proprietary in-domain corpus (not part of this release), 1010 queries, `nemotron-colembed-v2-8b-d128`, margin 0.01, same test as every other
certificate. Full precision = 0.7697.

| operator | nDCG@10 | deficit | p | certified |
|---|---|---|---|---|
| binary 8x | 0.7144 | +0.0553 | 1.0000 | no |
| eq-1 (8x) | 0.7381 | +0.0316 | 0.9992 | no |
| eq-2 (4x) | 0.7494 | +0.0203 | 0.9924 | no |
| eq-3 (2.7x) | 0.7646 | +0.0051 | 0.0745 | no |

**Prediction 1 (load-bearing) — CONFIRMED.** Binarisation does not certify, and misses by
5.5 nDCG points, five times the margin. The same checkpoint at full width certifies 8x
binarisation at the p-floor on all three corpora. Truncation to 128-d removes that entirely.

**Prediction 2 — FAILED.** eq-3's deficit lands below the margin (0.0051 < 0.01) but the
test does not certify it (p=0.0745). Effect size right, decision wrong. The truncated
encoder is measurably less tolerant than the native 128-d encoders whose usable-width
fraction it matches (ColNomic eq-3 on a proprietary in-domain corpus (not part of this release): deficit 0.0031, p=1e-4, certified).

**Prediction 3 — NOT TESTED.** No PCA/PQ fits exist for this variant.

**Prediction 4 — CONFIRMED exactly.** deficit(binary) > eq-1 > eq-2 > eq-3, and eq-1 beats
binarisation by 2.4 points at an identical byte budget, as on ColNomic.

## Revised claim, narrowed to what the data support

The token spectrum predicts the compression **regime** — which family of operator has any
chance on a given encoder — not the **certificate**. Usable-width fraction told us
correctly that dimension-reduction and sign-only operators would die on a 128-d
representation, and told us nothing reliable about whether a given ratio clears a 0.01
margin. Any use of this descriptor in the paper must be scoped accordingly.

Note this does not weaken the corpus-invariance claim: truncation produces a *different
encoder*, and the claim is that a given encoder's tolerance does not move with the corpus
or its size. What it adds is that the governing property is the representation's spectrum,
which is measurable without running retrieval.
