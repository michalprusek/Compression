# ECIR 2027 Full Paper Review — "Already Compressed: How Projection Heads Shape Post-Hoc Compression of Visual Late-Interaction Indexes"

## 1. Summary

The paper studies how much post-hoc compression (token pooling, PCA, PQ, 1-bit binarization, residual/rotated scalar quantization) visual late-interaction checkpoints tolerate. It uses eleven released checkpoints, three corpora (ViDoRe v3, MMDocIR, REAL-MM-RAG slides) and corpus sizes from 500 to 150k pages. Each "harmless" verdict needs a one-sided non-inferiority certificate: a sign-flip test against a margin δ = 0.01 nDCG@10, Bonferroni-corrected over a 344-test family. The empirical finding is a two-group split. The three checkpoints that store raw backbone hidden states (2,560–4,096-d) lose ≤0.004 under 8× binarization everywhere. The eight checkpoints with a trained 128/320-d projection head lose 0.007–0.048 and certify only 2.7–6.3× under the best codecs. The split survives two manipulations: prefix/PCA-truncating a head-less state removes the headroom, and re-embedding three projected checkpoints without their head restores it, in two of three cases giving a smaller and better index than the shipped one.

**The single central claim as I read it:** "Whether a visual late-interaction checkpoint tolerates aggressive (8×, 1-bit) post-hoc compression is determined by whether its stored representation has already passed through a trained projection bottleneck, which is readable from the weights; the corpus and its size do not change this." I can name it, which is good. But the paper keeps stating three or four co-equal contributions around it (see §9), and the claim as worded ("head") is stronger than what the evidence separates ("stored width d").

## 2. Claims inventory

| # | Claim (where) | Verdict | Evidence / comment |
|---|---|---|---|
| C1 | Tolerance falls into two regimes identifiable from the published weights (abstract, intro ¶2, §5) | **Partially** | Tables 1 and 3: clean separation on all three corpora. But n = 3 wide, all NVIDIA and all Llama-3.2/Qwen3-VL. The separation is descriptive and never tested as a classification. "Head" and stored width d are perfectly confounded (every head-less state ≥768-d, every projected one ≤320-d). |
| C2 | Wide checkpoints lose ≤0.004 nDCG@10 under 8× (abstract) | **Supported** | Table 3: max 0.004 (NemoRet MMDocIR, 4b-v2 slides). Note that on MMDocIR none of the three keeps a corrected certificate (§6), so "harmless" is nominal there. |
| C3 | Narrow checkpoints lose up to 5 points and certify only 2.7–6.3× beyond native, "even with more sophisticated methods" (abstract, §5) | **Supported on ViDoRe**, partially overall | Table 2 (ViDoRe only). The "on any corpus" upper limits (≤4× at 128-d, ≤6.3× at 320) are asserted in §5 but only the ViDoRe column is tabulated. |
| C4 | The head is a learned compression bottleneck; imposing one removes headroom, removing it restores headroom (intro, §5) | **Partially** | Prefix-128 (0.047) and the ladders (Fig. 2) show that narrowing removes headroom. The three bypass runs show that widening restores it. Neither shows that the *trained head* matters beyond the width it sets. The paper's own matched-width comparison concludes "a state a head was trained to read binarizes about as well as a head-less state of its width" (p. 9). That is a width effect, and the Limitations concede it. |
| C5 | For 2 of 3 bypassed checkpoints the head-less binarized index is smaller *and* more accurate than the shipped one (abstract, intro, §5, §7) | **Partially** | ColModernVBERT: −25% bytes, +0.036. Convincing. ColSmol: −6% bytes, +0.015, labelled "outside the battery" with no test printed in the PDF. The certificate marked * is non-inferiority against the *bypassed* uncompressed index, not superiority against the shipped index. Also, the "shipped" comparator is the int8 native index; the projected index's own certified EigQ-3 (47–48 KB) is 2–2.5× smaller than either bypassed index. |
| C6 | Non-inferiority certification is the right safety criterion; significance testing at 92 queries approves losses 5× the margin (abstract, §4) | **Supported** | §4: 1053/1249 "no significant difference" vs 895 refused; worst waved-through 5.0 pts. This is methodologically sound but not new to IR (Sakai 2025 [46], Schlatt et al. 2026 [49]). The contribution is applying it, not inventing it. |
| C7 | Regime membership stable across 3 corpora and up to 150k pages (abstract, §6) | **Supported for the probe loss; weak at 150k** | Table 3 separates in every column. Table 4 at 150k has only ColEmbed (wide), ColQwen (narrow) and ColNomic (†, no test). One wide checkpoint at 150k is thin support for "regime membership stable up to 150k". |
| C8 | Exact safe compression level does not transfer across corpora (abstract, §6) | **Supported** | §6 "What does not transfer": MMDocIR loses corrected certificates for all three head-less checkpoints, and ten recipes lose even nominal ones. An honest and useful negative result. |
| C9 | Deficit is flat in corpus size (<0.003 movement 19k→150k; drift bound ≤0.32 pts) (§6) | **Supported for the visual checkpoints tested** | Table 4, plus the slope bound (supplement). The ColBERTv2 aside (0.003→0.007, only the 19k cell clears correction) is a counter-signal that the text leaves un-discussed. |
| C10 | A fitted rotation transfers across corpora, a codebook does not (§6, §7) | **Partially** | Rests entirely on "(artifact)". No number is in the PDF. |
| C11 | Spectrum ("usable width") orders tolerance within one construction but no threshold separates the groups (§5) | **Supported as a negative** | The authors report their own failed pre-registered predictions. That is to their credit, but it means the paper has no *mechanism* that predicts the verdict beyond the head/width label. |
| C12 | Prescriptive guidance for practitioners and providers (§7) | **Partially** | "Read the head off the weights" is supported only to the extent of C1/C4. "Publish the fan-in" and "ship the fitted basis" are reasonable but rest on C10 (artifact-only). |

## 3. Strengths

- **Statistical hygiene well above the venue norm.** It uses a fixed non-inferiority margin, per-query paired sign-flip tests at 10⁵ flips, Bonferroni over an explicit family, and disclosed registration status (192 pre-filed, 152 post). Four alternative tests are shown to move only margin-adjacent certificates. The worked demonstration that a Holm-corrected two-sided test waves through a 5-point loss (§4) is a useful message for the compression-for-IR community on its own.
- **The authors report their own failed predictions.** The spectral threshold, the crossing band, strict monotonicity and the EigQ-3 slide predictions are all reported as failures. That is rare and valuable.
- **Interventions, not only correlations.** The prefix-truncation and head-bypass experiments are the right kind of evidence. Filing the bypass prediction before running it is good practice.
- **The practical result is actionable.** Bypassing the head of ColModernVBERT and binarizing gives an index 25% smaller and 3.6 points better than the shipped int8 index. Practitioners can use that immediately.
- **Breadth.** Eleven checkpoints from six backbone families, three corpora, a 300× corpus-size range, exhaustive exact scoring (no ANN confound), and an artifact with per-query scores.
- **Storage is treated alongside ratio.** Table 2 and Fig. 1 separate residual compressibility from bytes per page, and the paper does not hide that the dense bi-encoder (8 KB, 0.590) matches half of the certified projected indexes.

## 4. Major weaknesses

**W1. The causal variable is stored width d, not "the projection head", and the title and abstract claim the head.**
*What.* On released checkpoints, head-less ⇔ d ≥ 2,560 and projected ⇔ d ≤ 320. The bypassed states are 768–2,048. So every "wide" representation in the paper is at least 2.4× wider than every "narrow" one. The paper's own evidence at matched width favours width:
- ColEmbed PCA-128 loses 0.015, which sits inside the narrow band (0.011–0.038).
- All four truncation ladders cross δ as d falls.
- The bypassed-768/960 vs PCA-1024/512 comparison shows no head effect at equal d. The text says so explicitly on p. 9.

The ≈1/√d error of sign-quantized inner products is standard (RaBitQ [17], which the paper cites). Read that way, "wide checkpoints survive 1-bit" is close to expected, because a binarized 4,096-d token still has 4× the bytes of an uncompressed 128-d int8 token (the paper itself notes this in §5). The disclaimer that wide and narrow "are not width labels" (intro, §5) reads as definitional rather than empirical. Nothing in the paper shows the head predicting something that d, read from the same config, does not.

*Why it matters.* This is the title claim. A PC member who knows the binary-embedding literature will reach this objection in the first five minutes. Unanswered, it moves the paper from "new finding" to "known effect, carefully measured".

*Fix.* Either:
- **(a) Reframe (recommended; no compute).** "Stored width, which the projection head sets, determines 1-bit tolerance", with the head as the reason the width is small. Move the p. 9 concession and the Limitations sentence into the claim.
- **(b) Produce the one comparison where a head effect could show: Tomoro-8B/4B at 320-d (0.008/0.007) against ColEmbed/4b-v2 PCA-reduced to 256 and 320-d and then binarized, on the same 2,419 queries.** The diamonds in Fig. 2 appear to include PCA-256, so this may already be in the artifact. If PCA-320 binarizes at ≤0.003 while the trained 320-d head gives 0.008, that is a genuine head effect worth a sentence. If not, adopt (a).

*Cost.* (a) ~0 pages, a rewording. (b) One table row or one sentence, plus possibly a few GPU-hours if the PCA-320 rung was not run.

**W2. The bypass result is surprising and under-explained.**
*What.* Pre-head hidden states retrieve *better* than the head output the model was trained to score with: 103–107% of the parent (ColModernVBERT 0.455 vs 0.426, ColPali 0.487 vs 0.473). That is counter-intuitive for a contrastively trained head, and the paper offers only "so no reading is taken on a broken retriever." A reviewer will ask:
- which layer is used, and is it the exact tensor the head reads (after the final norm)?
- are query-side special or instruction tokens handled identically?
- does the gain hold on MMDocIR and slides?
- is the effect partly the int8 native reference penalising the 128-d head output more than the wide state (the Spearman parity check shows int8 is not neutral)?

*Why it matters.* This result carries C4, C5 and the provider recommendation, and it is outside the corrected family.

*Fix.* Add one sentence on layer and normalization, report the bypassed vs native fp16 nDCG on at least one second corpus, and print the superiority test the authors apparently have (a p-value exists in the source comments; the PDF says only "outside the battery").

*Cost.* ≈3 lines; the compute is likely already done.

**W3. "Smaller and more accurate than the shipped index" is a superiority claim that the PDF does not test, and the comparator is chosen favourably.**
- The * certificates are non-inferiority against the *uncompressed bypassed* index, not superiority against the shipped index.
- ColSmol's "win" is a 6% byte saving and +0.015 with no reported test.
- The fair comparison for a deployer is against the projected checkpoint's *best certified* index (47–48 KB at EigQ-3), which is 2–2.5× smaller than either bypassed binary index. The paper does say the two "take different points on the frontier", but the abstract and §7 sell it as a dominance result.

*Fix.* Report a paired superiority test (or at least a CI) for the quality gain. In the abstract and §7, say "smaller than the shipped int8 index and more accurate", not simply "smaller and more accurate". For ColSmol, either show the test or downgrade "two of three" to "one of three clearly, one marginally".

*Cost.* A few words plus one number.

**W4. The regime generalization rests on three head-less checkpoints from a single vendor.**
*What.* Every native wide checkpoint is NVIDIA's (disclosed), so "wide regime" means "NVIDIA ColEmbed family" in the released-model population. The three bypass runs broaden this, but they sit outside the family, and ColSmol's bypass deficit (0.004) is only marginally below δ. The two-group separation is never tested as such. For example, there is no bound on the smallest wide-vs-narrow gap per corpus, and no leave-one-checkpoint-out check.

*Fix.* Report the per-corpus minimum between-group gap with a CI (paired, the same queries). Say explicitly that the regime label is validated on 3 native + 3 manipulated representations. Soften "identified directly from the published weights" to "predicted from the weights on the eleven checkpoints tested".

*Cost.* ≈2 lines.

**W5. Load-bearing numbers live in "(artifact)" or "(supplement)" or are un-tested (†).**
- ColNomic, the checkpoint featured at 150k and in the storage paragraph, has no certificate on the fixed probe (†) on ViDoRe, MMDocIR or at any size in Table 4.
- ColSmol on MMDocIR is †.
- The rotation-transfer claim (C10), the recall/MRR agreement, the drift bound, the four alternative tests, and the "margin choice doesn't change the ordering" claim are all off-paper.

ECIR reviewers are not obliged to open supplements. The abstract says "each claim of harmlessness rests on a non-inferiority certificate", but several tabulated cells are exceptions.

*Fix.* Put the ColNomic probe certificate into the battery, or say plainly why it is missing. Also move one sentence with numbers for C10 into the paper, or drop C10 from §7.

*Cost.* Near zero in pages; the ColNomic test is a CPU permutation run on cached scores.

**W6. The multiple-testing family was assembled in stages.**
152 of 344 tests were filed after scoring, yet they share one Bonferroni denominator. That is conservative for the pre-filed tests but gives no protection against the choice of which post-hoc tests to add. It is disclosed, but a statistically minded reviewer will ask for the headline verdicts under the 192-test pre-filed family alone.

*Fix.* One sentence: "all C1–C3 headline verdicts are unchanged when the family is restricted to the 192 pre-filed tests" (if true).

*Cost.* 1 line.

**W7. Clarity: the paper is extremely dense and idiosyncratic.**
- **Coined vocabulary.** Ladders, battery, ledger, filed, crossing band, permutation floor, usable width, bin+h, xb2, rq-b, uq-b, EigQ-b, ResQ-b, residual compressibility vs storage efficiency. A lot of it appears before definition.
- **Hedging inside sentences.** Many sentences carry three or four hedges or cross-references.
- **Structure.** The MaxSim definition, which is needed to read §3, appears at the *end* of Related Work under a duplicate heading ("Late interaction and its index" after "Visual late interaction and its indexes").
- **Off-thesis material in §2.** The first §2 paragraph is on reranker latency and GPU/CPU binarization speed.
- **Figures.** Fig. 2 is illegible at print size, and it mixes fp16 ladder deficits with int8 diamonds, stars and usable widths.

For ECIR, clarity is a scored axis and this paper will lose on it.

*Fix.* See §9 for cuts. Define every coined term once, in one place (a small glossary box or the start of §3). Merge the two late-interaction paragraphs.

*Cost.* The cuts free up more space than the fix needs.

**W8. Novelty relative to concurrent visual-index compression work is argued thinly.**
[64,42,1,35,27] report near-lossless compression at high ratios, and Qin et al. SIGIR 2026 [42] is in the same space. The paper says only that they "do not sweep corpus size or test non-inferiority; our head-less binarization result confirms them". Which checkpoints did they use? If they report near-lossless binarization on ColPali (a narrow checkpoint), the present paper *contradicts* them (ColPali 8× binarization = 0.018 here) and should say why: a different criterion, metric or corpus. This reconciliation strengthens the certificate story and costs 2–3 lines. The same applies to publicly reported vector-DB results on binarized ColPali.

## 5. Minor issues (text vs tables, notation, readability)

1. **Title mismatch.** The p. 1 title is "Already Compressed: How Projection Heads Shape Post-Hoc Compression…" but the running head is "Projection Heads Shape Compression Tolerance". Unify them.
2. **p. 9: "ColSmol's is 94% of the bytes at 0.014 higher".** Table 2 gives 0.479 − 0.464 = 0.015. This is rounding from unrounded values, but a reader checking the table will flag it. Say 0.015, or give three decimals consistently.
3. **p. 9: "the projected index compresses further in turn, to 40–50% of the bypassed index's bytes".** This holds for ColModernVBERT (48/96 = 50%) and ColSmol (47/119 = 40%) but not ColPali (48/258 = 19%). Say "on the two where the bypass wins" or "19–50%".
4. **p. 10: the 124× composition certifies "on the slide corpus only" but no encoder is named.** By arithmetic (PCA-256 from 4,096-d) it must be ColEmbed. Name it. Also give its ViDoRe point (≈25 KB/page, 0.623): it would sit far left on Fig. 1's frontier and is arguably the paper's most striking storage number, even though it misses δ by 0.002.
5. **§5 p. 8: "ColSmol … sits inside the crossing band yet certifies narrow".** "Certifies narrow" is not a verdict the certificate can issue; say "behaves narrow" or "fails the 8× certificate".
6. **"Wide" and "narrow" as regime names that are explicitly "not width labels" is an avoidable source of confusion.** Given W1, either embrace width or rename (e.g. "head-less" / "projected", which the paper already uses in Table 2).
7. **Abstract: "Each claim of harmlessness rests on a non-inferiority certificate".** This is false for the † cells and the "outside the battery" rows (bypass, ColBERTv2). Qualify it.
8. **Abstract: "certify only 2.7–6.3× additional compression … even with more sophisticated compression methods".** The 2.7–6.3× range is *only* reached with the sophisticated methods (EigQ/ResQ). Under the standard operators it is 2× (§5). The sentence reads backwards.
9. **§6: ColBERTv2's deficit grows 0.003→0.007 with size and only the 19k cell clears correction.** This sits awkwardly next to "Retrieval gets harder … the gap … does not". Add one clause on why text ColBERTv2 differs, or drop the aside.
10. **§2, p. 2–3: the latency paragraph** (357 ms cross-encoder, GPU vs CPU binarization speed, reranker reaching 0.650) is off-thesis. It invites "why not a dense retriever + reranker?" and then leaves it unanswered.
11. **Table 1 caption.** "Deficit … bounds in Table 3" and "Patches = mean patch vectors per page there" ("there" is ambiguous). Column header "B/token (d)" packs two concepts into one label.
12. **Table 3.** "n" superscripts and † in the same cells are hard to parse. The ColNomic row has an orphaned † on its own line (p. 10, line 481 of the text layer): a layout bug.
13. **Fig. 1.** Legibility is acceptable, but the frontier line and the hollow/filled distinction are hard to see in print. The caption promises that "Table 2 names every point", yet some points (unlabelled squares near ColNomic) cannot be matched without zooming.
14. **Fig. 2.** Too small. The "↑0.18" annotation, the shaded bands and the dotted guides overlap. It mixes an fp16 y-axis (ladders) with int8 (diamonds, stars) on one axis. At minimum, use separate markers and note that the substrates differ in the legend, not only in the caption.
15. **§3.** "at least 37 [token vectors] per dimension even at d = 4,096". 0.15M/4,096 = 37 is correct, but the PCA-fit adequacy argument would be better stated in terms of the 200-page basis stability that the authors apparently checked.
16. **§3.** EigQ's √λᵢ scaling is garbled in the text layer (p. 4, lines 187–188: "√ each token … divides coordinate i operator rotates"). Check that the PDF renders it correctly; in the extracted text the sentence order is broken.
17. **§3.** The MaxSim equation text layer shows "dj P" and a stray Σ, again possibly an extraction artefact. Verify rendering.
18. **Margin in relative terms.** δ = 0.01 is absolute. For ColModernVBERT (0.426) that is 2.3% relative; for ColEmbed (0.635) 1.6%. One sentence on why absolute and not relative would pre-empt a reviewer question.
19. **Sign-flip validity.** The sign-flip test for H₀: E[d] ≥ δ assumes the shifted per-query distribution is symmetric under the null. nDCG deltas are bounded, zero-inflated and skewed. The "four alternatives" defence is in the supplement; a single clause in the text would help.
20. **Reference hygiene.** Several 2026 arXiv-only citations ([4], [25], [52], [61], [63]) carry heavy weight (e.g. [4] cited for the random-rotation finding). Fine for ECIR, but check that each is the version of record.

## 6. Questions to authors

1. At d = 256 and d = 320, what are the 8× binarization deficits of ColEmbed and 4b-v2 reduced by PCA (not prefix)? How do they compare to Tomoro-8B/4B's trained 320-d heads (0.008/0.007)? This is the one comparison that separates "head" from "width".
2. In the bypass experiment, exactly which tensor is stored: the last hidden state after the final RMSNorm/LayerNorm? Is it ℓ₂-normalized? Why does it retrieve 3–7% *better* than the trained head output? Does that hold on MMDocIR?
3. Is the ColSmol bypass quality gain (+0.015) significant under a paired superiority test? What is the gain against the fp16 native index rather than int8?
4. Why does ColNomic, your featured checkpoint for scale, have no probe certificate (†) in Tables 3 and 4?
5. Do the headline C1–C3 verdicts hold when the Bonferroni family is restricted to the 192 pre-filed tests?
6. [42], [64] and [1] report near-lossless compression at high ratios. On which checkpoints? If on ColPali-family (narrow) models, how do you reconcile that with ColPali's 0.018 binarization deficit here? Is it only the criterion (failure to reject) or also metric/corpus?
7. ColBERTv2's binarization deficit grows with corpus size while the visual checkpoints' does not. Do you have an explanation (e.g. passage vs page token counts, 128-d text head)?
8. The pool50→PCA-256→PQ-64 composition on ColEmbed reaches ~25 KB/page at 0.623 on ViDoRe (deficit 0.012). Why is this point not in Fig. 1? It would be the frontier's leftmost multi-vector point.
9. Does "usable width" computed on fp16 differ materially from int8 for the two Qwen3-VL wide checkpoints that fail the int8 parity check (Spearman 0.955)?

## 7. Scores (ECIR scale)

- **Overall:** **+1 (weak accept)**, conditional on W1 being addressed by reframing. As submitted I would be between 0 and +1; a harsher reviewer who reads W1 as "known 1/√d effect relabelled" will give −1.
- **Originality:** 3/5. The certificate-based evaluation and the head-bypass recipe are new in this context. The regime split is largely predictable from width.
- **Soundness:** 3.5/5. Statistics are excellent. The causal framing is confounded, which is disclosed but not resolved. Some load-bearing cells are untested (†) or off-paper.
- **Significance/impact:** 3.5/5. Directly useful to anyone deploying ColPali-family indexes. The bypass result could change practice if it holds up.
- **Clarity:** 2/5. It is correct but very hard to read: coined terms, heavy cross-referencing, an illegible Fig. 2, and structure problems in §2.
- **Reviewer confidence:** 4/5.

## 8. Acceptance probability

**≈30% as is; ≈40–45% if W1 is reframed and the clarity cuts in §9 are made.**

- *For acceptance.* Rigorous, broad, reproducible, honest about failures. ECIR values efficiency and reproducibility, and the certificate message is timely given the flood of "near-lossless" compression claims in this space ([64,42,1,35,27] are all 2025–26).
- *Against acceptance, in two parts.*
  - First, a knowledgeable reviewer will say that "wide vectors survive binarization, narrow ones don't" follows from dimensionality. The paper's own matched-width result agrees, so the title claim looks like a relabelling.
  - Second, the density makes the paper hard to review in one sitting, and reviewers who struggle to extract the claim score clarity and significance down together. Papers with a statistically careful but "unsurprising" central finding typically land in the 0/+1 band, where the discussion phase decides. Clarity is what tips that discussion.

## 9. If I were the authors

### The one central claim

> **"How far a visual late-interaction index can be post-hoc compressed is set by what it stores, not by the corpus: checkpoints that store the backbone state keep 1-bit headroom, and projected ones have spent it in the head. That is readable from the weights, reversible by removing the head, and it is robust to corpus and scale only when verified by a non-inferiority certificate rather than a failed significance test."**

Put more plainly for the abstract: *the stored representation (whether a trained head has already narrowed it) fixes the compression regime; the corpus does not; and only a non-inferiority certificate can tell you so.* Make "width set by the head" explicit rather than denying width. The bypass experiment then becomes the causal proof of the one claim (change what is stored → change the regime), and the certificate becomes the *method* that makes the claim trustworthy, not a second contribution.

### Salami assessment

Yes, the paper currently reads as five or six claims stitched together:
- (i) the regime split;
- (ii) the non-inferiority certificate as methodology;
- (iii) the head-bypass deployment recipe;
- (iv) new codecs (EigQ, ResQ, controls xb2/rq/uq);
- (v) corpus and scale transfer (plus the fitted-basis vs codebook transfer);
- (vi) practitioner and provider guidance.

The intro literally enumerates "First… Second… Third… The certificate is the other contribution". (iv) and the basis-transfer part of (v) are the most separable and the least connected to the head claim. The paper itself shows the EigQ eigenbasis adds nothing over a Haar-random rotation, so EigQ is a codec paper's result sitting in a regime paper.

**Unify** by making every section answer the one question "does what is stored decide the regime?":
- §4 is *how we know* (certificate);
- §5 is *the evidence* (observational split + two interventions);
- §6 is *what it does not depend on* (corpus, size);
- §7 is *what to do*.

Codecs appear only as "stronger codecs don't erase the difference" (one paragraph, with no named operator family).

### Five highest-impact changes for 5 days (ranked)

1. **Reframe around the stored width set by the head (W1).** Change the abstract, the intro "Second…", the §5 title paragraph and the conclusion. Move the p. 9 matched-width concession into the claim, delete the "not width labels" disclaimers, and consider "head-less / projected" as the regime names. If the PCA-256/320 numbers exist in the artifact, add one sentence comparing them with Tomoro's 320-d heads (Q1). This is the single change that most moves the score. *Pages: net ≈0.*
2. **Harden the bypass result (W2, W3).**
   - One sentence on which tensor is stored and why it may retrieve better.
   - Print the superiority p-values that exist, or a CI.
   - Qualify "smaller and more accurate" as "smaller than the shipped int8 index and more accurate".
   - Add bypass quality on a second corpus if already run.

   *Pages: +4–5 lines.*
3. **Close the † holes on headline rows (W5).** Run the ColNomic 8× probe certificate on ViDoRe 19k/40k/150k and on MMDocIR from cached per-query scores, and ColSmol on MMDocIR. That is a CPU-only permutation test. Add the 192-pre-filed-only robustness sentence (W6). *Pages: +1 line.*
4. **Clarity pass (W7).** Define all coined terms once at the start of §3 and drop the ones that aren't needed ("battery" → "test family"; "filed" → "pre-registered"; "ladder" → "truncation series"; "permutation floor" → "p = 10⁻⁵"). Merge the two late-interaction paragraphs of §2 and put MaxSim first. Enlarge Fig. 2 to full text width, or split it: ladders in one panel, PCA/bypass in another. *Pages: needs ≈0.3 page for Fig. 2, covered by the cuts below.*
5. **Reconcile with prior near-lossless claims (W8) and surface the 25 KB ColEmbed composition point (minor 4, Q8).** Two to three lines saying which checkpoints [42,64,1] used and why your verdicts differ. Add the composition point to Fig. 1 as a hollow "not certified" marker. *Pages: +3 lines.*

### What to cut to pay for it (≈0.6–0.8 page available)

- **EigQ naming and the three controls (xb2, rq-b, uq-b) in §3.** Replace them with "a rotated scalar quantizer (random orthogonal rotation + per-coordinate Lloyd–Max, as in [17,66])". The paper's own result is that the eigenbasis adds nothing over a random rotation. Rename EigQ-b in Table 2 to RSQ-b. *Saves ≈0.35 page.*
- **§2 latency/throughput paragraph** (cross-encoder 357 ms, CPU vs GPU binarization speed, reranker 0.650). Keep one sentence on the storage GB at 150k. *Saves ≈0.2 page.*
- **§7 "What a provider can do" paragraph.** Fold its one novel point ("publish the fan-in / the pre-head state") into the practitioner paragraph. *Saves ≈0.1 page.*
- **The ColBERTv2 aside in §6** (or move it to the artifact). As written it raises a question it does not answer. *Saves ≈4 lines.*
- **The rotation-vs-codebook transfer sentence at the end of §6** (it is artifact-only anyway). *Saves ≈4 lines.*

Net: the paper ends up tighter, makes one claim, uses every experiment as evidence for it, and gets back the clarity points it currently loses.
