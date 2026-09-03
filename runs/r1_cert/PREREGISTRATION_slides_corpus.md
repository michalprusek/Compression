# Pre-registered predictions for the third corpus: REAL-MM-RAG slides

Written 2026-09-03, **before any slide page has been embedded by any encoder.** The corpus was
downloaded and counted (pages, queries, decks) but not scored. This file turns the paper's
"not to the corpus" half from a description of two corpora into a prediction tested on a third,
which is what the review asked for: *freeze the verdicts, predict, then test and report the
confusion matrix*.

The kajman working copy is an rsync target, not a git repository, so the local commit carrying
this file is the timestamp that establishes prediction-before-measurement. The campaign script
`_c20_slides.sh` refuses to score until this file exists.

## The corpus, as measured from the parquets

| | decks | pages | queries |
|---|---|---|---|
| FinSlides (`ibm-research/REAL-MM-RAG_FinSlides`, test) | 65 | 2,280 | 1,052 |
| TechSlides (`ibm-research/REAL-MM-RAG_TechSlides`, test) | 61 | 1,963 | 1,354 |
| **combined, one corpus, two subsets** | **126** | **4,243** | **2,406** |

CDLA-Permissive-2.0, not gated. Queries are VLM-generated, LLM-filtered and LLM-rephrased, not
human-annotated; relevance is binary with one gold page per query, the page the query was
generated from. The `train` split is never downloaded. Both caveats go in the paper.

Why this corpus: it is the first in the study whose **layout** the other two do not share
(slides, against report pages), which is the axis the review said was missing; its query count
is within 13 of the ViDoRe high-power tier, so power is matched; and its pages are not borrowed
into any existing distractor pool, so it is independent of the scale sweep in a way MMDocIR is
not.

## What is being predicted: the regime, per encoder

The paper's claim is that the **regime** transfers -- the band of ratios an encoder certifies --
while individual recipes sitting on the margin may flip. The reference is the ViDoRe 19k
column of Table 2 (corrected certificates, Bonferroni over the current 134-test battery), plus
today's high-power results for the two encoders not yet in the battery.

| encoder | ViDoRe reference (corrected) | reference deficit | **predicted on slides** |
|---|---|---|---|
| ColEmbed 8B (SDPA config) | binary $8\times$ | $-0.0009$ | **binary $8\times$ certifies** |
| NemoRet 3B | binary $8\times$ | $+0.0024$ | **binary $8\times$ certifies** |
| 4b-v2 | binary $8\times$ (today, int8, not yet in battery) | $+0.0024$ | **binary $8\times$ certifies** |
| ColNomic 7B | EigQ-2 $4\times$; EigQ-3 $2.7\times$ | $+0.0032$; $+0.0009$ | **binary $8\times$ does NOT certify; EigQ-3 does** |
| ColQwen 3B | EigQ-3 $2.7\times$ | $+0.0010$ | **binary does not; EigQ-3 does** |
| ColPali 1.3 | EigQ-3 $2.7\times$; pool50 | $-0.0015$; $+0.0022$ | **binary does not; EigQ-3 does** |
| ColModernVBERT | EigQ-3 $2.7\times$ (today, not yet in battery) | $+0.0032$ | **binary does not; EigQ-3 does** |

**The regime prediction, in one line:** the three wide checkpoints certify $8\times$ binarization
on slides under correction; the four narrow ones do not, and each certifies EigQ-3 at $2.7\times$.

## Recipes allowed to flip without falsifying anything

The buffer rule (Sec. 6 of the paper, `scripts/r1_buffer_rule.py`): a certificate carried at a
ViDoRe deficit **above 0.003** may lapse on a new corpus, and **any pooling certificate** may
lapse at any deficit, because how far a page pools is a fact about layout. From the reference
cells that names, in advance:

* ColNomic EigQ-2 ($+0.0032$), NemoRet EigQ-2 ($+0.0038$), ColModernVBERT EigQ-3 ($+0.0032$) --
  the last is the one narrow encoder whose *predicted* certificate is itself at risk; if it
  lapses, ColModernVBERT's corrected certificate on slides is pool50 or nothing, and that is
  recorded as a lapse inside the narrow regime, not a regime change.
* every pooling certificate (ColEmbed pool25/33/50, NemoRet pool50, ColNomic pool50, ColPali
  pool50), and pooling is the operator this layout should stress hardest (below).

## What falsifies the corpus claim

Any encoder changing regime: a wide checkpoint whose $8\times$ binarization fails to certify on
slides, or a narrow checkpoint whose $8\times$ binarization certifies. Either is recorded as a
falsification of "not to the corpus", with the deficit and the MDE beside it.

An effect-size failure (deficit itself above the margin) is a falsification no power argument
rescues. A power failure (deficit inside the margin, bound not below it) at 2,406 queries would
be surprising and is reported as what it is.

## Two priors that pull in opposite directions, stated before the numbers

1. **Smaller corpus, easier retrieval, wider score gaps.** 4,243 pages against 19,252. The
   mechanism the paper cites for scale (Reimers & Gurevych) says compression bites when the
   gaps around rank 10 narrow, and they widen as the pool shrinks. So deficits should be **no
   larger** than on ViDoRe, and a wide checkpoint failing here would be doubly surprising.
2. **Quarterly decks are near-duplicates of each other, and slides pool differently.**
   Sixty-five quarterly financial presentations share templates; a gold page's sibling from the
   previous quarter is an unlabeled near-relevant page, and a compressed index can swap the two.
   And a slide carries far fewer text tokens per page than a report page, so token pooling
   collapses it further. Both push the *pooling* certificates toward lapsing and make
   gold/sibling swaps the likeliest source of any deficit growth.

If (1) dominates, everything carries. If (2) dominates, pooling lapses and magnitude codes
(binary on wide, EigQ on narrow) carry. Neither outcome touches the regime.

## Cross-fit, both directions

The paper claims the fitted basis is checkpoint-intrinsic (Sec. 6, *Nor does the fit*). Tested
here both ways, on the PCA-based recipes:

* ViDoRe-fitted basis (`vidore19000s0-<enc>`) applied to slides, against the slides-fitted basis;
* slides-fitted basis applied to ViDoRe at 19k, against the in-domain fit.

**Predicted:** every cross-fitted deficit lands within $[-0.006, +0.006]$ of its in-domain
counterpart, the band the existing pairs occupy. For ColEmbed this is conditional on
`_c20_env_equivalence.py` reporting the SDPA environment equivalent to the old one; if it does
not, ColEmbed's cross-fit is not run, because it would confound basis transfer with an
environment change.

## The battery family, fixed now

Cells to add to `r1_cert_tests.py`, so the correction denominator is decided before any p-value
exists and cannot shrink in our favour afterwards:

| family | encoder | methods |
|---|---|---|
| `slides-ce` | ColEmbed (SDPA) | bin, pool50, pool33, pool25, pca512, pcapq256m64, stack-pool50-pca256-m64, eq1, eq2, eq3, ss8, ss16, ss32 |
| `slides-nr` | NemoRet | same, with pca384 in place of pca512 |
| `slides-4b` | 4b-v2 | same, with pca320 |
| `slides-cn`, `slides-cq`, `slides-cp`, `slides-cmvb` | the four narrow | eq1, eq2, eq3, ss8, ss16, ss32, bin, pool50, pool33, pool25, pcapq64m16 |

That is 39 + 44 = 83 tests. With the 4b-v2 and ColModernVBERT cells from today (about 51) the
battery grows from 134 to roughly 270. `scripts/r1_battery_sensitivity.py --new-n 260` says
what that costs: **NemoRet EigQ-2 at ViDoRe 19k demotes to nominal** (p = 3.0e-4, already
predicted in Round 5) and the control `mmdocir/rq2` demotes, which is not in Table 2. No other
corrected certificate moves. Any further demotion is a finding.

## What this file does NOT predict

Absolute retrieval quality on slides; which of binarization and EigQ-1 wins at matched bytes
(a checkpoint property the paper says transfers from nothing); the exact deficit of any recipe.
Only the regime, the named at-risk recipes, and the cross-fit band.
