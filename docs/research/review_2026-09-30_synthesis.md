# Review round 2026-09-30 — synthesis (Overleaf `1ec54c7`)

Four independent subagent passes on the fresh build (12/12 body pages): IR/late-interaction
expert (full text: `review_2026-09-30_ir_expert.md`), statistics/causal-design reviewer,
generalist + single-claim editor, literature scout. All three reviewers: Overall **+1**, Clarity 2–2.5.
Acceptance estimates: 30 / 35–45 / 35 % as-is; 40–55 % after a single-claim rewrite.

## The one claim the evidence carries

> A post-hoc 1-bit code needs effective dimensions to spend; a trained projection head is the
> design decision that removes them, readable from the published weights. Moving the bottleneck
> moves tolerance in both directions: narrowing a head-less state removes its 8x headroom,
> bypassing the head of a projected one restores it.

Why not "the head causes low tolerance": at matched width an untrained bottleneck behaves like a
trained head. Binarization-only deficits (vs the reduced representation's own full precision):
ColEmbed PCA-128 0.0145 (`descriptor_vs_d.json`) sits inside the native-128 band 0.011–0.038;
ColEmbed PCA-256 ≈ 0.007 (ledger bin-pca256 0.016 minus pca256 0.0094) vs Tomoro 320-d heads
0.007–0.008. NOTE: ledger `bin-pcaK` rows are deficits vs the NATIVE full index and include the
PCA loss — do not compare them to head deficits directly (an error made and corrected in-session).

Post-hoc check, NOT a finding (forking path after the pre-registered usable-width fraction
thresholds failed): absolute k90 = usable × (d−1) splits every visible row — certify ≥ 236
(ColModernVBERT bypassed) vs fail ≤ 214 (Tomoro-8B). Use only as a pre-registered prediction
for a new run.

## Verified errors to fix regardless of reframe

1. Abstract: "for two of the three **wide-regime** checkpoints, bypassing it" — bypassed ones are
   narrow (ColPali, ColModernVBERT, ColSmol).
2. §6 "every binarization verdict came out as filed" — `PREREGISTRATION_slides_corpus.md:42`
   predicted 4b-v2 certifies under correction; `slides-4b/bin` p = 1.8e-4 > 0.05/344 (nominal).
3. Prefix-128: Tables 1/3 print 0.047 (`-d128` run, full 0.5744); Fig. 2 ladder shows 0.078
   (`-f128`, full 0.5698). The reconciling clause (PAPER_LOG ~l.2269) is gone from the text.
4. Limitations says the paper cannot separate a trained head from an untrained bottleneck of equal
   width; §5 reports exactly that comparison (PCA-128 0.015).
5. Title ≠ `\titlerunning`; intro "one to five nDCG points" vs Tomoro 0.7–0.85; §2 "recipes we
   certify in Section 4" (they are in §5); §7 "both our operator-level predictions failed (§5)".
6. Bypass "added after the 344-test family was fixed": evaluations 2026-09-07 20:20 / 09-08 06:26,
   battery commit 09-08 08:31 (no verdict changes at N = 350).
7. Artifact-side (ships to reviewers): widening RULE amendment skipped the "decisive instance"
   (ColNomic-7B bypassed) with reasoning the width account refutes; ColSmol RULE excluded MMDocIR
   to protect `slides-4b/bin`; ColSmol/ColPali bypass pre-regs lack `.ots`.

## Literature (verified by snippet)

- Nemoretriever ColEmbed (arXiv:2507.05513) and ColEmbed V2 (arXiv:2602.03992): "binary
  quantization performs poorly when the embedding dimensionality is too small, and these
  techniques require further testing with late-interaction embedding size of 128" — the open
  question the paper answers. V2 Table 6: trained 512/128-d heads on the same backbone (quality only).
- Bordes et al. 2023 (arXiv:2304.05369) §"Wider representations are binarizable": SimCLR 2048 vs
  32768 — known for SSL probes, untested in retrieval. SimCLR / Guillotine: pre-projector is richer.
- Unverified by snippet (agent-reported): HF embedding-quantization blog (e5 74.8% binary
  retention, "dimension collapse"), jina-v5 orthogonality regulariser, BGE-M3 1024-d multi-vector,
  HAKARI "training, not dimension", Vespa ColPali −0.8 nDCG@5.

## Experiments ranked (none approved)

1. Hooked pre-head states of ColPali/ColSmol/ColModernVBERT → (a) published head W offline,
   (b) PCA-128, (c) Haar-128; binarize. (a) must reproduce the shipped index (validates the hook).
2. ColNomic-7B bypass (3,584-d), the RULE's own decisive instance (~12 GPU-h).
3. p = (c+1)/(B+1); rerun cells within 3 MC-SE of the threshold at higher B (CPU minutes).
4. Table 3 three-outcome cells (non-inferior / inferior / inconclusive).
