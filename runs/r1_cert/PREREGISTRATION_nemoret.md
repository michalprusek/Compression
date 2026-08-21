# Pre-registered prediction: llama-nemoretriever-colembed-3b-v1 (second wide checkpoint)

Written **after** measuring this checkpoint's usable width and **before** running any retrieval
on either of our corpora. The decision rule that turns that measurement into a prediction was
fixed earlier still, in `PREREGISTRATION_nemoret_RULE.md`, while the index was 0% built — so
the threshold could not be chosen to fit the reading, which is the freedom the ColPali
pre-registration left itself. Predictions below are not to be edited; results are appended.

`scripts/_c18c_nemoret_campaign.sh` refuses to score until this file exists.

## Why this checkpoint

The paper's limitations name the gap this closes: *"ColEmbed is the only 4,096-dimensional
checkpoint released, so the wide regime rests on one public model; Fig. 3 answers that within
one checkpoint, a second would answer it better."* This is that second model — 3,072-d tokens,
taken straight from Llama-3.2-3B's hidden size with no output projection.

It is also the only checkpoint in the study whose LLM backbone is neither Qwen nor Gemma.
ColEmbed's own model card says it is *"built from Qwen3-VL-8B-Instruct"*, so the four encoders
tested so far are three Qwen-lineage models and one PaliGemma. Two caveats stated up front:
the vision towers are NOT diverse (ColEmbed uses SigLIP2-SO-400M, PaliGemma uses SigLIP, this
uses SigLIP2-giant), and what is new besides the backbone is the *composition* — a separate
tower feeding an MLP connector, with pages cut into fixed 512×512 tiles rather than encoded at
native resolution.

## Measured, before any retrieval

| | |
|---|---|
| tokens/page | 1,802 (6 tiles + thumbnail × 256, plus 10 prompt tokens) |
| index at rest | 5.54 MB/page int8 — 1.75× ColEmbed's, the largest in the study |
| usable width (int8, 200 ViDoRe pages, seed 0) | **38.7% (k90 = 1,188 of 3,071)** |
| usable width (fp16, same pages) | **38.7% (k90 = 1,187 of 3,071)** |
| tokens per dimension for that reading | 117 (ColEmbed 37, ColNomic 3,528) |

The two substrates agree to within one eigendirection, which ColEmbed's do not (40.1% int8
against 28.6% fp16). Both of these caches come from one forward pass — the int8 one is derived
from the fp16 one by requantization — so quantization is the only difference between them.

Estimator bias at 117 tokens/dimension is −1.6 points against a flat-spectrum ceiling of 90.0%
(`runs/r1_cert/width_stability.json`); ColEmbed's, at 37 tokens/dimension, is −3.2. So this
reading is biased **less** downward than ColEmbed's, and any comparison between the two should
be read with that in mind rather than as an exact contest.

## The prediction the rule produces

**The rule reads the int8 number.** `PREREGISTRATION_nemoret_RULE.md` pins the measurement to
200 int8-cached ViDoRe pages at seed 0 — the same script, sample and substrate as every row of
the paper's encoder table. The fp16 reading is recorded above for the substrate comparison and
does **not** enter this prediction. Naming the substrate matters even though this
checkpoint's two readings happen to coincide: on ColEmbed they do not (40.1% int8 against
28.6% fp16), so a rule that left the substrate open would leave the freedom to take whichever
reading fell in the friendlier band — and that freedom has to be closed before the number is
known, not after it turns out not to have mattered.

The measured int8 width is **38.7%** (k90 = 1,188 of 3,071). The rule's first branch applies,
and not marginally: the crossing band starts at 59%, so this reading is more than twenty
points clear of it. The band case does not arise and nothing here is a judgement call.

> **PREDICTION. The wide regime. 8× binarization CERTIFIES on ViDoRe at high power** — its
> quality deficit against this checkpoint's own uncompressed index stays below the 0.01 nDCG@10
> margin, and the pre-registered one-sided non-inferiority null is rejected at α = 0.05.

Three things worth writing down before the retrieval decides, because each would be tempting to
narrate afterwards.

**This is a sharp test, not a safe one.** 38.7% sits 20 points below the band, so there is no
room to call a refusal "borderline". If 8× binarization does not certify on this checkpoint,
the descriptor does not merely lose precision — it fails on the first natively wide model it
was not fitted on, and the paper's mechanism section has to be rewritten rather than hedged.

**The two wide checkpoints agree on the REGIME, and only on the regime.** On int8 they read
40.1% and 38.7%, 1.4 points apart, which is close enough to be misread as a precise agreement.
It is not one: on fp16 the same two read 28.6% and 38.7%, ten points apart. The tight int8
agreement is a substrate artefact and is reported as such. What survives both substrates is
that both sit far below the 59–67% band while every narrow checkpoint sits at 69–80%. The
descriptor is claimed to predict a regime, and the regime is what is stable here.

**Why the substrates disagree for one checkpoint and not the other is itself a measurement.**
int8 quantization noise is isotropic, so it fills the near-null directions a wide encoder has
in abundance — the mechanism the paper already gives for ColEmbed's 11.5-point int8-vs-fp16
gap. This checkpoint's gap is 0.03 points (k90 1,188 against 1,187), so its tail eigenvalues
must lie above the int8 noise floor: its energy is genuinely spread over ~1,188 directions
rather than apparently so. Both caches come from ONE forward pass — the int8 one is derived
from the fp16 one by requantization — so quantization is the only difference between them and
this cannot be run-to-run noise.

## Predictions that do not come from the rule

**Ordering.** deficit(EigQ-3) < deficit(EigQ-2) < deficit(EigQ-1). Monotone in bits per
coordinate, and it has held on every encoder so far.

**Corpus.** ViDoRe and MMDocIR agree on the **regime**. Recipes sitting on the margin may flip
between corpora — four already do — so this is a claim about the regime, not about every cell.

**Substrate.** The int8 and fp16 indexes give the **same verdicts**, and fp16 leaves every
deficit **larger** — the direction ColEmbed showed and the paper leans on, namely that caching
in int8 flatters compression rather than manufacturing our refusals. This checkpoint tests it
better than ColEmbed can: both of its indexes come from one forward pass and one query dump, so
quantization is the only difference, where ColEmbed's comparison also carries bf16 run-to-run
noise between two separate embedding runs.

## No prediction is made about which operator wins at a matched byte budget

ColPali falsified the last attempt (we predicted EigQ-1 would beat binarization on a visual
encoder; binarization won by 0.9 points), and the paper's own conclusion is that operator
ranking is a checkpoint property that transfers from nothing — not modality, not document
length, not the spectrum. Predicting it here would contradict our published position. This
checkpoint is recorded as a fifth observation of that non-transfer. It does add one comparison
no other row has: at d=3,072, PCA-384 costs exactly the same bytes as binarization, so the two
operators meet at an identical budget within one encoder.

## What would falsify the descriptor

The measured width lands outside the 59–67% crossing band and the regime comes out the other
way: a checkpoint below 59% that cannot certify 8× binarization, or one above 67% that can.
This is the first genuinely out-of-sample test the descriptor gets — every width it has been
checked against so far is either a 128-dimensional checkpoint or ColEmbed itself, whose
truncation ladder produced the calibration.

## Protocol

`scripts/_c18c_nemoret_campaign.sh A` and `B`: the ViDoRe size sweep at full grid, the
2,419-query high-power point, MMDocIR, the 40k extended point, the EigQ family, and the
substrate pair. Certificates from `scripts/r1_cert_tests.py`'s pre-registered one-sided
non-inferiority test, margin 0.01 nDCG@10, α = 0.05, 10⁵ permutations, Bonferroni over the
whole battery. Compare against this file without editing it.

---

# RESULTS (appended after the run; predictions above are unedited)
