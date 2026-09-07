# Pre-registration: residual quantization as a sixth operator

Filed 2026-09-07, before a single residual-quantization cell is scored. OpenTimestamped
alongside the other pre-registrations in this directory.

## Why, and the retraction that comes with it

Section 3 excluded residual quantization on the grounds that it "is entangled with inverted-list
machinery an exhaustive scan lacks". **That reason is wrong.** The ColBERTv2/PLAID codec is a
centroid id plus a quantized residual; the centroid assignment is a *code*, not a candidate
generator, and an exhaustive scan decodes every page exactly as it already decodes product
quantization. The sentence is retracted in the paper and this experiment replaces it. Residual
quantization is also the canonical multi-vector compression method, so its absence is the first
thing a reviewer from that literature would look for.

## The operator, fixed in advance

`scripts/r1_fit_resq.py` and `residual_quantize_multivectors` in `src/bench/mvcomp/transforms.py`,
following ColBERTv2 exactly:

* **centroids** [K, D], MiniBatchKMeans over sampled token vectors;
* **cutoffs** [2^b - 1], quantiles of the residual distribution at i / 2^b, pooled over all
  coordinates (ColBERTv2 uses one shared grid, not a per-dimension one);
* **weights** [2^b], quantiles at (i + 0.5) / 2^b, the value each bucket decodes to;
* decode = centroid + bucket weight, then L2-renormalize, because MaxSim rewards any
  reconstruction with an inflated norm (the same reason PQ is renormalized here).

**K = 1024**, fixed now. PLAID scales K with corpus size because it uses centroids to PRUNE; an
exhaustive scan does not, so K buys reconstruction quality only and 1024 keeps the identifier at
1.25 bytes. The fit sample is the **same 200 pages and seed 0** the spectral basis uses, so the
paper's "the fit is checkpoint-intrinsic" claim is tested on the same footing.

**Bytes**, verified by a mutation test against a hand computation before this file was written:
`ceil(log2 K)/8 + b*D/8` per token. At D = 128 that is 33.25 B (3.85x) for b = 2 and 17.25 B
(7.42x) for b = 1; at D = 4096, 4.0x and 8.0x. So ResQ-2 lands in EigQ-2's byte class and ResQ-1
in binarization's, which is what makes both comparisons matched-byte rather than matched-ratio.

**Naming.** The operator is `resq<b>`, never `rq<b>`: `rq` is the Haar-random-basis control and
three scripts (`r1_gen_cert_table.py`, `r1_pareto.py`, `r1_paper_assets.py`) filter it out by
prefix, so an `rq`-named recipe would vanish from Table 2 and the frontier without error.

## Predictions (filed before scoring)

**P1 (primary, the regime).** Residual quantization respects the split the paper claims. No
128-dimensional encoder certifies past 4x under Bonferroni correction with it, and no
320-dimensional one past 6.3x. Falsified if any narrow encoder's ResQ-1 (7.4x) certifies under
correction on ViDoRe at 19k.

**P2 (the operator comparison, and the one that can hurt us).** At matched bytes on the narrow
encoders, ResQ-2 does *not* beat EigQ-2 by more than 0.002 nDCG@10, and ResQ-1 does not beat
EigQ-1 by more than 0.002. We file this knowing it could fail: if the ColBERTv2 codec beats our
transplanted transform-coding operator, Section 5's "a stronger operator lifts the narrow
encoders only to 2.7-6.3x" has to name a different strongest operator, and Section 7's
"certify the recipe, not the operator" gains its second worked example.

**P3 (the wide arm).** On the three wide checkpoints ResQ-1, which spends binarization's exact
bytes, has a deficit within 0.002 of binarization's. A sign code and a 1-bit residual code are
the same budget spent differently, and the paper's mechanism says what matters at that budget is
magnitude, which both discard about equally once the centroid carries the mean direction.

## Design, and the cost it imposes on the existing battery

* **Encoders (11).** Every released checkpoint in Table 1. The truncation control is excluded.
* **Corpus.** ViDoRe v3 at 19k (2,419 queries), the tier every regime verdict rests on.
* **Bit widths (2).** ResQ-2 and ResQ-1. **22 new battery cells.**
* **The battery grows 322 -> 344, and the Bonferroni threshold tightens from 1.553e-4 to
  1.453e-4.** `scripts/r1_battery_sensitivity.py --new-n 344`, run BEFORE this file was written,
  names exactly which existing certificates that costs:

  | cell | p | verdict at N=322 | verdict at N=344 |
  |---|---|---|---|
  | `ce-mmdocir/bin` | 1.500e-4 | corrected | **nominal** |
  | `nr-mmdocir/bin` | 1.500e-4 | corrected | **nominal** |

  Nothing else moves; 68 of the 81 corrected certificates sit at the 1e-5 permutation floor and
  are untouchable by a family this size. These two are ColEmbed's and NemoRet's 8x binarization
  on MMDocIR, and they are load-bearing for the wide regime's second-corpus evidence, so the
  cost is stated here rather than discovered in the new table. **Their deficits do not change;
  only the threshold moves.** If they demote, the paper says so in the same sentence that
  reports them, names the family growth as the cause, and gives both p-values.

* **We do not shrink the family to protect them.** Eleven cells instead of twenty-two would keep
  the battery at 333 and demote nothing, and choosing that number for that reason would be
  choosing the family to flatter the result. Section 4 says we report the whole family rather
  than a selection; this is what that costs when it costs something.

## What we report either way

The ResQ column of the certification table, the matched-byte comparison against EigQ and
binarization in the frontier, and, if P2 fails, a corrected sentence in Section 5 naming the
stronger operator. The retraction of the exclusion sentence in Section 3 is unconditional: it
was wrong whatever these cells say.
