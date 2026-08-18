# Pre-registered prediction: ColPali v1.3 (third model family)

Written **after** computing this checkpoint's token spectrum (an encoder property, measured
from cached embeddings) and **before** running any retrieval or certification on it.
Predictions below are not to be edited; results are appended.

## Why this checkpoint

Every encoder in the study so far is Qwen2.5-VL (ColNomic, ColQwen) or Nemotron (ColEmbed),
so a claim about "encoders" rests on two families. ColPali v1.3 is a PaliGemma-3B backbone —
a third family, and the reference implementation of visual late interaction.

## Measured spectrum (ViDoRe, 200-page fit, top-1 mean direction excluded)

| checkpoint | d | tokens/page | k90 | usable width |
|---|---|---|---|---|
| ColEmbed | 4096 | 762 | 1641 | 40.1% |
| **ColPali v1.3** | **128** | **1031** | **88** | **69.3%** |
| ColBERTv2 (text, nq) | 128 | 99 | 91 | 71.7% |
| ColQwen | 128 | 2258 | 96 | 75.6% |
| ColNomic | 128 | 2258 | 102 | 80.3% |

ColPali sits at the *low* end of the 128-d band, i.e. marginally more headroom than
ColNomic, and its document length (1031 tokens/page) falls between ColBERTv2's 99 and
ColNomic's 2258 — which lets it test the token-count hypothesis below.

## Predictions (ViDoRe wide19k, 2419 queries, margin 0.01, same test as every certificate)

1. **eq-3 (2.7x) certifies.** ColNomic's eq-3 certifies here; ColPali has more spectral
   headroom, so it should too.
2. **eq-2 (4x) certifies.** Same reasoning; ColNomic's eq-2 certifies at every wide size.
3. **Binarisation (8x) does NOT certify**, as on ColNomic at wide power and on ColEmbed-d128.
4. **eq-1 (8x) beats binarisation at an identical byte budget.** This is the load-bearing
   prediction. Every *visual* encoder tested so far shows eq-1 > binary (ColNomic ~1 pt,
   ColEmbed-d128 2.4 pt) while the *text* encoder shows the reverse (ColBERTv2: binary beats
   eq-1 by 4.8 pt at every ladder point). The open question is whether that split is about
   modality or about document length. ColPali is visual but has 2.2x fewer tokens per
   document than ColNomic, so:
   - if the split is **modality-driven**, eq-1 beats binary by roughly ColNomic's margin;
   - if it is **token-count-driven**, eq-1's advantage shrinks materially or reverses.
   We predict a *shrunken but still positive* eq-1 advantage — token count matters, but
   1031 tokens is still far from ColBERTv2's 99.
5. **Ordering:** deficit(eq-3) < deficit(eq-2) < deficit(eq-1), as on every encoder so far.

## What would falsify the descriptor

- ColPali certifies 8x binarisation -> usable-width fraction does not even predict the
  regime, and the descriptor should be dropped from the paper entirely.
- ColPali fails to certify eq-3 -> a checkpoint with *more* spectral headroom than ColNomic
  tolerates *less* compression, i.e. the ordering the descriptor implies is wrong.

## Protocol

Dump queries for this checkpoint, then run `scripts/r1_spectral.py` with
`--with-baselines --eq 1,2,3` on ViDoRe at wide19k and certify against full precision with
`scripts/r1_cert_tests.py`'s non-inferiority test. Compare to this file without editing it.

---

# RESULTS (appended after the run; predictions above are unedited)

ViDoRe wide19k, 19,252 pages, 2,419 queries, margin 0.01. Full precision = 0.4730.

| operator | nDCG@10 | deficit | p | certified |
|---|---|---|---|---|
| binary 8x | 0.4552 | +0.0178 | 0.9993 | no |
| eq-1 (8x) | 0.4460 | +0.0270 | 1.0000 | no |
| eq-2 (4x) | 0.4671 | +0.0059 | 0.0058 | **YES** |
| eq-3 (2.7x) | 0.4745 | -0.0015 | 0.0001 | **YES** |

**Prediction 1 — CONFIRMED.** eq-3 certifies, and its deficit is negative: the compressed
index scores 0.0015 above full precision.

**Prediction 2 — CONFIRMED.** eq-2 (4x) certifies (p=0.0058).

**Prediction 3 — CONFIRMED.** Binarisation does not certify (deficit 1.8x the margin).

**Prediction 4 (load-bearing) — FALSIFIED.** We predicted eq-1 would still beat binarisation
at an identical byte budget, by a smaller margin than on ColNomic. Instead binarisation beat
eq-1 by 0.92 points — the *text* model's ordering, on a visual encoder.

**Prediction 5 — CONFIRMED.** deficit(eq-3) < deficit(eq-2) < deficit(eq-1).

## What the falsification rules out

The eq-1-vs-binary split is explained by neither modality, document length, nor the spectral
descriptor:

| encoder | family | modality | tokens/doc | usable width | eq-1 vs binary |
|---|---|---|---|---|---|
| ColNomic | Qwen2.5-VL | visual | 2258 | 80.3% | eq-1 by ~1 pt |
| ColEmbed d128 | Nemotron | visual | 773 | 72.4% | eq-1 by 2.4 pt |
| ColPali v1.3 | PaliGemma | visual | 1031 | 69.3% | binary by 0.9 pt |
| ColBERTv2 | BERT | text | 99 | 71.7% | binary by 4.8 pt |

ColEmbed-d128 has *fewer* tokens per document than ColPali and still favours eq-1, so the
token-count hypothesis fails. Modality fails (ColPali is visual, orders like the text model).
Usable width fails (ColPali 69.3% and ColBERTv2 71.7% order together, but so do ColNomic
80.3% and ColEmbed-d128 72.4% in the opposite direction).

## Consequence for the paper

Which operator wins is itself a checkpoint property, not derivable from modality, document
length, or the spectrum. This extends rather than weakens the central claim, and it is the
strongest available argument for the instrument: a practitioner cannot pick the operator
from first principles, so the certificate is not optional. A recommendation of the form "use
eq-b on 128-d encoders" would have been falsified by this checkpoint; "certify per
checkpoint, because it does not transfer" survives its fourth test.

Secondary result: a third model family certifies the eq operator (eq-3 and eq-2), widening
the base of that recommendation from two families to three.
