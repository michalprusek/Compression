# Meta-review: "Already Compressed: Projection Heads Spend the Post-Hoc Compression Budget of Visual Late-Interaction Indexes"

## 1. Meta-review

**Consensus.** All five reviewers give overall +1 (weak accept), with confidence 4. Their acceptance estimates fall between 0.30 and 0.38. Every reviewer names the same strength and the same three weaknesses.

**Strengths everyone agrees on**
- **The statistics are well above the ECIR efficiency-track norm.** The paper uses one-sided non-inferiority with a margin fixed before the test family was run, Bonferroni over an explicit 344-test family, Phipson-Smyth p-values, and a pre-registered rule for Monte-Carlo resolution. Late additions to the family are dated. The worked example (a conventional test passes 1,053 of 1,249 sweep evaluations; the certificate refuses 895 of those; the worst conventional pass loses 5 points) is a methodological contribution in its own right.
- **Interventions run in both directions.** Truncating ColEmbed to 128 coordinates raises its loss from −0.001 to 0.047. Bypassing three heads drops their losses to −0.008, −0.004 and 0.004. This lifts the paper above a correlational survey of released checkpoints.
- **One new result is directly usable.** For ColModernVBERT and ColSmol, re-embedding without the head and binarizing gives an index that is both smaller and better than the shipped uncompressed one.
- **Coverage is broad and the reporting is candid.** The paper covers 11 checkpoints, 6 backbone families, 3 corpora and up to 150k pages. Its failed predictions are reported. It admits that projected checkpoints end smaller and that an 8-KB dense index matches four certified projected indexes.

**Decisive weaknesses**
1. **The headline overclaims the mechanism.** The title, abstract and conclusion say "a projection head spends the budget by narrowing". The paper's own Section 4 contradicts this:
   - At d = 128, the loss varies about 17-fold with which directions are kept: PCA 0.015, prefix 0.047, Haar 0.26.
   - PCA-128 of ColPali's pre-head state loses 0.004, inside the margin.
   - Section 4 itself concludes that "which directions survive decides".
   
   The Section 7 mechanism still leads with 1/√d vote counting.
2. **The causal evidence covers barely trained heads only.** All three bypassed heads are a random base plus a rank-32 update, or are untrained outright (ColSmol). The only fully trained heads, Tomoro's, are the inconclusive cases and were never bypassed.
3. **Novelty and payoff are modest.** The 1/√d dependence is conceded as expected. After compression the head-less indexes still end larger. Only one vendor ships head-less checkpoints, and all three carry non-commercial licences (this last point is not stated in the paper).

**Credibility risks that a careful reviewer will find**
- **Section 5's storage-efficiency conclusion is wrong as written.** ColEmbed bin-PCA1024 (32×, ~98 KB, 0.634) is in the ledger and is effectively lossless. Its quality beats every certified projected index.
- **A certificate that Section 7 states without caveat does not survive document-clustered flips.** ColEmbed's corrected MMDocIR certificate (p = 1.32e-4 against a 1.45e-4 cutoff) lapses under them (verifier re-run: p ≈ 1.7e-4).
- **The certification-level qualifier is dropped.** The 2.7–6.3× "ceiling" appears without "under correction", while Tomoro-4B and ColNomic EigQ-1 hold nominal 8× certificates.
- **About 15 smaller factual slips** (Section 3). Four reviewers independently caught the same 0.062 vs 0.063 mismatch, which points to stale hand-typed numbers in the prose.

**Readability.** Every reviewer rated clarity 2–2.5. Problems:
- Five near-synonyms for the central quantity (budget, headroom, tolerance, residual compressibility, room).
- About 22 pointers that send load-bearing controls to the artifact.
- Lab-notebook sentences such as "unreleasable corpus", "ColQwen's 0.010 is rounding" and "Being NVIDIA's alone…".

## 2. Acceptance probability

| State | P(accept) | Reasoning |
|---|---|---|
| **As submitted** | **~0.28** | The five estimates average 0.33. I discount that because the reviewers are friendly to the method and one of the three actual referees is likely a novelty-minded generalist. Rigour carries a champion. Any referee who checks Table 3 against Section 4 will find the frontier contradiction, and the overstated mechanism invites a "wider binarizes better, already known" weak reject. Expected scores: +2 / +1 / −1. |
| **After all text fixes (Sections 3 and 4 below)** | **~0.35** | Removing the factual slips and the overclaims takes away the easy rejection arguments ("internally inconsistent", "overclaims"). Novelty, the one-vendor head-less class and the modest payoff remain, so it stays borderline. |
| **Text fixes plus four cheap runs feasible before 10-05** | **~0.40–0.45** | The four runs, in priority order: (a) certify ColEmbed bin-PCA1024/512 with the family test; (b) paired difference-in-deficit tests for both matched-backbone pairs, the d128 intervention and the three bypasses (per-query files exist; verifiers already get 8e-5 for the 8B pair and 0.017, nominal only, for the 4B pair); (c) mean-removal-then-binarize on ColEmbed Haar-128, ColEmbed-d128 and ColPali's head; (d) the clustered re-run on the rebuilt family. Runs (a) and (c) turn the mechanism weakness into a finding: head-less headroom of at least 32×, and directions/anisotropy rather than width. A Tomoro-4B bypass (one 19k re-embed) would close weakness 2 and is worth +0.03–0.05 if a GPU-day is free. |

Honest ceiling: even with everything done this is a solid but incremental efficiency paper. It is unlikely to rise above about 0.45 at ECIR full-paper selectivity.

## 3. Verified factual errors and inconsistencies (must-fix)

Ordered by severity. "→" gives the exact replacement.

**A. Errors that change a stated conclusion**

1. **Section 5, storage frontier.** "The head-less ones shrink the full 8× and still end larger, at 238–676 KB. So having a head or not does not pick a checkpoint." The ledger contradicts this: ColEmbed bin-PCA1024 is 97.6 KB at 0.634 (deficit 0.0006), smaller than ColQwen EigQ-3 (106 KB) and better than every projected certified index. Preferred fix: certify bin-PCA1024 (and bin-PCA512) with the family test and add a `*` row to Table 3. Text-only fallback:
   → "The head-less ones certify the full 8× we tested on them and end at 238–676 KB; composed with PCA they go further (ColEmbed PCA-1024 + binarization: 98 KB/page, 0.634 nDCG@10, 32×, outside the family). Having a head or not therefore does not by itself pick a checkpoint."
   
   Also in Table 3's caption: "smallest tested index" → "smallest index among the recipes tested on that checkpoint".

2. **ColEmbed's MMDocIR certificate lapses under document-clustered flips.** The verifier's clustered p of about 1.7e-4 exceeds the 1.45e-4 cutoff. NemoRet survives narrowly. Section 3 says clustered flips change "only verdicts at the margin", and Section 7 states the certificate without a caveat. Re-run the clustered bounds on the rebuilt family, then:
   - **Section 7:** → "This is certified under correction on every corpus for NemoRet, and for ColEmbed on ViDoRe and slides (on MMDocIR only with queries treated as independent; with signs flipped per document it is nominal), and for 4b-v2 on ViDoRe."
   - **Section 3:** → "…changes only verdicts at the margin, among them ColEmbed's MMDocIR binarization (supplement)".

3. **The 2.7–6.3× "ceiling" lacks "under correction".** Tomoro-4B bin (p = 0.043) and ColNomic EigQ-1 at 19k and 40k (p = 0.035 and 0.018) are nominal 8× certificates. Changes:
   - **Abstract:** "We call a compression harmless only if a one-sided non-inferiority test shows its mean loss is below 0.01 nDCG@10, a margin fixed in advance." → "We call a compression *certified* only if a one-sided non-inferiority test, corrected for all 344 tests we run, shows its mean loss is below 0.01 nDCG@10, a margin fixed before any certification run."
   - **Abstract:** "certifies them beyond" → "certifies them under correction beyond".
   - **Section 5:** "the largest certified reduction is 4×" → "the largest reduction certified under correction is 4×". Add one clause: "(8× only nominally: ColNomic's EigQ-1 and Tomoro-4B's binarization)".
   - **Section 7:** "certified at most" → "certified under correction at most".
   - **Conclusion:** "certify at most" → "certify under correction at most".

4. **"Needs no margin" and "never overlap" describe point estimates.** The 95% intervals of Tomoro-4B on ViDoRe [0.0035, 0.0104] and 4b-v2 on slides [0.0011, 0.0075] overlap. The 0.002 int8 bias also favours the head-less side.
   - **Section 3:** "…not the head-less/projected split, which needs no margin: head-less checkpoints lose at most 0.004, projected ones at least 0.007" → "…not the head-less/projected ordering of point estimates (head-less at most 0.004, projected at least 0.007; the closest same-corpus pair, Tomoro-4B vs 4b-v2 on ViDoRe, differs by 0.005, nominally)".
   - **Section 6:** "the two never overlap" → "the point estimates never overlap".

5. **The "held out on the other eight" claim for EigQ-3 conflates two sets of eight.** The held-out eight include head-less 4b-v2, where EigQ-3 fails (0.029, p = 1). ColNomic and ColQwen were in the selection set.
   → "EigQ-3 (2.7×), chosen on ColEmbed, ColNomic and ColQwen, certifies under correction on ViDoRe at 19k on all eight projected checkpoints (six of them held out); on held-out head-less 4b-v2 it fails (0.029)."
   
   Make the same naming change in Section 3 at l.423.

6. **"A fit on another corpus scores no worse" is contradicted by crossfit_slides.json.** 62 of 84 swapped fits are worse; the maximum is +0.027.
   → "a PCA basis fitted on another corpus moves deficits by at most 0.006; codebooks and EigQ scales can lose up to 0.027 (artifact)".

7. **The 0.2 s ColEmbed extrapolation is infeasible on the stated GPU.** It assumes a 59-GB index resident on a 48-GB L40S, and "within 1.5 points … at a thirtieth" merges two checkpoints.
   → "ColNomic scores all 19k pages in 48 ms (0.611 nDCG@10); ColEmbed (0.635, within 1.5 points of the reranker) takes 5.4 ms per 500 pages, though its 19k int8 index (59 GB) exceeds one L40S and would need sharding."
   
   Delete "That is within 1.5 points of the reranker at a thirtieth of its latency or less".

**B. Factual slips**

8. **Section 4, l.484:** "(0.062 against 0.002)" → "(0.063 against 0.002)". This is the stale pre-tie-break value; drive it from a macro.
9. **Table 4:** `\textbf{$-0.001$}` and `\textbf{$-0.002$}` render unbolded, so ColEmbed looks uncertified at 19k and 40k. Change to `\textbf{$-$0.001}` and `\textbf{$-$0.002}`, and fix `scripts/r1_gen_scale_deficit_table.py` so regeneration keeps it.
10. **Section 4, "Head or width?":** ColPali's head is given as 0.019 against 0.018 in Tables 1–2. These are different pipelines, and the E2 numbers are binarization-only relative to each projection's own int8 index, whereas Section 3 defines every deficit against the native index.
    → "on the very states each head reads, binarization costs PCA-128 less than the shipped head (each against its own uncompressed projection, recomputed on cached states): ColPali 0.004 vs 0.019, ColModernVBERT 0.023 vs 0.038, and indistinguishably on ColSmol (0.022 vs 0.025)".
11. **Section 2:** "as the ColQwen2.5 card recommends, raising their patches per page 1.8- to 3-fold" → "matching ColEmbed's resolution instead of the shipped 0.6 Mpx cap (the ColQwen2.5 card reports gains from more patches), raising their patches per page up to threefold". The card does not recommend 1.8 Mpx, and no source supports the 1.8× lower bound.
12. **Introduction:** "but did not test the 128 dimensions that six of our heads store" → "but left binarization untested at the 128 dimensions that six of our heads store, though its own ablation trains 128-dimensional heads". [39] §5.4 tests trained 128-d heads.
13. **Section 3, sweep:** "a conventional two-sided test finds" → "a conventional two-sided test, Holm-corrected within each sweep point as is customary, finds". This is the `sig_below_full` column, which is Holm-corrected.
14. **Section 3:** "eigenvectors of $\sum_j\mathbf{d}_j\mathbf{d}_j^{\top}$" → "eigenvectors of $\frac1N\sum_j\mathbf{d}_j\mathbf{d}_j^{\top}$". The code divides by N, and EigQ-2/3 depend on the scale.
15. **Section 3:** "exact only for losses symmetric about zero" → "exact only for shifted losses $d_q-\delta$ symmetric about zero".
16. **Section 5:** "(7.4×)" → "(7.4× at width 128, 7.8× at 320)".
17. **Sections 6 and 7, the 0.003 transfer rule:** ColNomic EigQ-2 prints as 0.003 in Table 3 but its true value is 0.0033, and it fails on MMDocIR.
    - **Section 6:** "with a deficit of at most 0.003" → "with a deficit below 0.003 (ColNomic's EigQ-2, at 0.0033, already lapses)".
    - **Section 7:** "lost more than 0.003" → "lost 0.003 or more".
    
    Re-run `r1_buffer_rule.py` on the rebuilt battery.
18. **Section 6:** "Every slide verdict was pre-registered before any slide was embedded" → "Every slide verdict was pre-registered before that checkpoint's slides were embedded (for seven of the eleven, before any slide was)". Tomoro, ColSmol and ColNomic-3B were filed on 09-04 to 09-06.
19. **Section 6:** "and all came out as predicted except 4b-v2's" → "all regime verdicts came out as predicted except 4b-v2's … ; of the pre-registered EigQ-3 slide certificates, only ColNomic's held under correction".
20. **Section 7, descriptor:** "the share of eigendirections holding 90% of token energy" → "the share of eigendirections, after the dominant mean direction, that hold 90% of the remaining token energy". For 4b-v2 the two definitions give 19 vs 860 directions.
21. **Section 4 and Limitations:** "three vendors" → "two vendor groups (NVIDIA and the ColPali/ILLUIN line)", in both places. Section 7: "six checkpoints" → "six representations".
22. **Abstract, Introduction and Section 3:** "a margin fixed in advance" / "We fixed the margin in advance" → "a margin fixed before any certification run". Section 3 itself says the margin was fixed after the sweep was first scored.
23. **Introduction:** "Two interventions whose outcomes we pre-registered" → "Two interventions whose direction we pre-registered". Two of the three bypasses entered by a later amendment.
24. **Section 3:** "three losses logged without a test († in Table 2)" → "five losses logged without a test († in Tables 2 and 4)".
25. **ColNomic's 0.011 is untested.**
    - **Table 1:** add "$^\dagger$" to ColNomic's 0.011 and "†: logged, not tested" to the caption.
    - **Section 4:** "none is certified after correction" → "none of the seven tested is certified after correction (ColNomic's 0.011 was logged without a test)".
26. **Section 3:** "of the 19 such cells (at most 0.0035)" → "of the 19 such cells in the family (at most 0.0035; the bypassed states, down to −0.008, lie outside it)".
27. **Section 3, MMDocIR exclusion:** restore the disclosure → "ColSmol's MMDocIR cells were kept out of the family by a rule filed in advance, so as not to demote slides-4b/bin, which has since become nominal anyway; adding them changes no verdict." Explain the "unreleasable corpus" clause as well (→ "seven tests on a non-public corpus were removed before correction"), or delete it. The clause is also an anonymity hint.
28. **Section 5:** "ResQ beats EigQ at equal bytes" → "ResQ beats EigQ at nearly equal bytes (ResQ 4–8% larger)".
29. **Section 5:** "A random rotation certifies wherever EigQ-b does" → "On ColNomic, where we ran it, a random rotation certifies wherever EigQ-b does".
30. **Table 3, ColModernVBERT EigQ-3:** add "†" and "†: lapses under per-document clustered flips (supplement)".
31. **Table 3 caption:** "Deficit: native minus certified nDCG@10" → "Deficit: paired mean per-query loss, computed before rounding". Four of 15 rows fail the subtraction after rounding. With this change the ColSmol 0.014 vs 0.015 discrepancy resolves too.
32. **Byte accounting.** Table 1 and Section 2 state "d bytes per vector", but the code stores a 2-byte fp16 scale per token (symmetric per-token absmax int8). The PQ norm (2 B) and the bin+h scales are also unstated. Add to Section 3:
    → "int8 is symmetric per-token absmax (scale max|x|/127, stored in fp16, 2 B per token); PQ adds a 2-byte norm and bin+h two fp16 scales per vector."
    
    Then reconcile Table 3 and the 6.3× figure. Also state once that all binarized indexes are built from the int8 cache.
33. **Section 7:** "only with EigQ, ResQ or bin+h, not with pooling, PCA or PQ" → "beyond 2× only with multi-bit scalar codes (EigQ, ResQ) or bin+h; pooling stops at 2×, PCA and PQ certify nowhere".
34. **Section 7:** "growing tenfold" → "growing more than eightfold (the largest growth we tested)".
35. **Section 2:** "$10^2$ to $10^5$ pages" → "500 to 150,000 pages".
36. **Section 2:** "and its binarized one 58 GB" → "59 GB". 469/8 = 58.6; alternatively take both figures from the same ledger row.
37. **Units:** add "KB = 1,024 bytes" to the captions of Tables 1 and 3, and write "436 GiB (469 GB)", or switch everything to decimal.
38. **Abstract and Introduction:** "a page costs 127 KB to 5.3 MB" → "a ViDoRe page costs 127 KB to 5.3 MB".
39. **Introduction:** "shrinks roughly as $1/\sqrt d$~[20,8]" → "shrinks roughly as $1/\sqrt d$~[20], and wider learned representations binarize with less loss~[8]".
40. **Section 2:** "but neither vary corpus size nor test" → "but none varies corpus size or tests".
41. **Section 6:** "and ColQwen's 0.010 in Table 4 is rounding" → delete, and write "falls by 0.007–0.010".
42. **Section 4:** "The two negative deficits are nominal" → "The two negative deficits were not tested for superiority". No such test exists in the artifact.
43. **Section 4:** "comparable to the released head-less checkpoints" → "two inside the head-less range and ColSmol at its edge".
44. **Section 4:** "on the Qwen3-VL backbones PCA-320 loses" → "on the Qwen3-VL backbones, PCA-320 fitted on ColEmbed's and 4b-v2's states loses". Write "n.s." out as "not significantly different".
45. **Section 2:** "each after a query encoding of about 33 ms" → "after a query encoding of 26–33 ms (measured for ColQwen and ColEmbed)". Ship the reranker timing JSON with batch size, or say "measured unbatched".
46. **Section 4, l.469:** restore `\textbf{Backbone does not explain the gap.}`
47. **Table 3 dense row:** "one 4,096-d fp16 vector" → append "(fp16; 4 KB at int8, which would only widen its byte advantage)".
48. **Artifact.** Before submission, ship `bounds_clustered.json`, `decision_ledger.*`, `cluster_maps/`, the E1/E2 results and their pre-registrations (merge exp-matched-width), the Table 3 generator, and a `pareto.json` regenerated from the rebuilt battery. The source TODO says these are not shipped yet. Every "(artifact)" pointer is a promise to the reviewers.

## 4. Further text improvements (ranked, page-neutral)

| # | Change (exact wording) | What it cuts to stay page-neutral |
|---|---|---|
| 1 | **Rescope the claim to narrowing plus directions, and to shipped heads.**<br>Title: "Already Compressed: The Projection Heads of Released Checkpoints Spend the Post-Hoc Compression Budget of Visual Late-Interaction Indexes".<br>Abstract: "We show that this narrowing uses up, before any index is built, compression headroom the stored vectors would otherwise have, through the width the head leaves and the directions it keeps."<br>Abstract: "Cutting a head-less checkpoint to 128 dimensions removes its headroom." → "Truncating a head-less checkpoint to its first 128 coordinates removes its headroom."<br>Conclusion: "narrows the stored vector and so spends" → "narrows the stored vector and chooses its directions, and so spends". | The abstract's rhetorical question ("does it store a head's output, and how wide is it?"). Abstract only; no body cost. |
| 2 | **State the bypass scope where the claim is made.**<br>Abstract: "Bypassing the heads of three projected checkpoints, all near their random initialization, restores it on ViDoRe".<br>Section 7: "Re-embedding without the head is worth a trial when the head is near-random (check the published weights); no fully trained head was bypassed." | Section 7: "(Section 5)" cross-reference and "Then" chains. |
| 3 | **Section 7 mechanism.** Replace the first half with: "Width alone cannot be the mechanism: at d = 128 binarization loses 0.26 after a random projection of ColEmbed, 0.047 after truncation and 0.015 after PCA, and only 0.004 for PCA of ColPali's pre-head state. Which directions survive matters more than how many. A candidate is the large shared mean component of patch vectors (Section 3): a random or near-random head spreads it over every coordinate, so most sign bits become nearly constant; uncentered PCA confines it to one. We have not tested this." | The 1/√d vote-count exposition (about 4 lines) and the descriptor sentence (moved to the artifact). |
| 4 | **Backbone paragraph: add paired tests** (re-run before quoting): "On the shared queries, Tomoro-8B loses 0.009 more than ColEmbed (paired sign-flip p < 10⁻⁴; 0.013 on slides) and Tomoro-4B 0.005 more than 4b-v2 (p = 0.02, nominal; 0.008 on slides); these four tests are post hoc and outside the family." Heading: "Backbone does not explain the gap" → "Backbone does not explain all of the gap." | The 1/165 argument becomes one clause: "(chance alone would rank the head-less label first with probability 1/165, but label, width and vendor coincide)". |
| 5 | **Section 2, rescoring.** "We score the compressed vectors directly: rescoring with full-precision vectors would mean keeping them, which saves none of these bytes." → "We score the compressed vectors directly, modelling a deployment that keeps only the compressed index in memory; tiered setups that rescore candidates from full-precision vectors on slower storage trade memory for I/O and are out of scope." | The dense-plus-reranker latency sentence, shortened as in Section 3 #7. |
| 6 | **Section 7 limitations, codec scope.** "Our codec ceiling is over the codecs tested: ResQ at K = 1,024 (PLAID-scale codebooks of 2¹⁶ centroids are untested), and neither RaBitQ's estimator nor OPQ was run; at d = 128 RaBitQ's correction scalars would cap it near 5–6×." | "We stop at 150,000 pages…" merged into one clause with the ANN sentence. |
| 7 | **Section 7, licences.** "All three released head-less checkpoints are non-commercial (CC-BY-NC / NVIDIA NC); under a permissive licence, bypassing the head of an Apache/MIT checkpoint is the available route." | "Then compare candidates…" shortened to "Compare candidates at their final bytes per page (Table 3) against the 8-KB dense baseline." |
| 8 | **Section 2 or 7, latency of compressed scoring.** "Binarization saves memory, not GPU time: with full-precision queries our GPU MaxSim over sign codes is 3–12× slower than over int8, while on CPU it is 17–22× faster (artifact); only sign binarization is natively supported by vector databases." | Same as #5. |
| 9 | **Introduction, novelty.** After "That is expected: …" add: "What prior work does not show is how large the effect is for released visual retrievers, that at fixed width the shipped heads keep worse directions than PCA, and that bypassing them restores headroom." | "Width cannot be separated from the head, because…" (now false given Section 4) → "Section 4 separates width from the head where it can." |
| 10 | **Terminology.** In the Section 1 definition: "We call this residual compressibility a checkpoint's *headroom*; the head *spends* it (the budget of the title)." Then use "headroom" throughout, and change "tolerance" at l.409 to "threshold". | No net cost: a word-for-word substitution. |
| 11 | **Bring three artifact controls into the body as one number each.** "(random rotation: certifies on ColNomic wherever EigQ does)"; "(calibration: false-certification rate X at the corrected threshold)"; "(foreign-corpus PCA: within 0.006)". | The sweep description in Section 3 cut to two sentences, keeping the 1,053/895 contrast and dropping the 39k/40k detail. |
| 12 | **Section 4:** "Being NVIDIA's alone, the released head-less checkpoints make this ranking non-causal" → "Because all released head-less checkpoints come from NVIDIA, this ranking alone cannot establish cause; the two interventions below address that." | None (same length). |
| 13 | **Abstract and Section 1:** name the classes on first use: "The eight *projected* checkpoints, whose head …"; "a *recipe*, one method applied to one checkpoint". | None. |
| 14 | **Section 7:** "Always certify the choice on the target corpus, because our predictions of where tolerance ends failed." → "Always certify on the target corpus: both of our pre-registered predictions of where headroom ends (the truncation crossing and the spectral descriptor) failed." | "The rest are heuristics from our settings:" → "Heuristically:". |
| 15 | **Fig. 1 (page-neutral, same box).** Add hollow markers for ColEmbed-d128 (128, 0.047) and the three bypassed states (768/960/2,048), with arrows from each shipped checkpoint. Change the δ label to "margin δ = 0.01" and move the Tomoro labels below their points. Caption: "Hollow: interventions (Sec. 4)." | None. |

## 5. What text cannot fix (the ceiling)

- **Novelty.** "Narrow vectors binarize worse" is anticipated by the 1/√d argument, by Bordes et al., and by NVIDIA's own remark and ablation. Rewording can sharpen what is new (the directions finding, the certification, the bypass), but cannot make the core effect surprising.
- **Head-less evidence comes from one vendor.** All three released head-less checkpoints are NVIDIA's and non-commercial. The other three head-less representations are bypassed small models (≤3B, ViDoRe 19k only) with near-random heads.
- **No trained head was bypassed.** Only a Tomoro-4B bypass run fixes this.
- **The practical payoff is bounded.** Projected checkpoints end smaller, and an 8-KB dense vector matches four certified projected indexes. "The head predicts headroom" mainly informs providers and fixed-checkpoint deployments.
- **The mechanism is unidentified until the mean-removal control is run.** Without it, "shipped heads keep binarization-unfriendly directions" stays a hypothesis.
- **The codec ceiling is an upper bound over the codecs tried.** It holds only with K = 1,024 ResQ and without RaBitQ or OPQ.
- **The regime split is narrow at the 320-d end.** Tomoro sits within half a point of the head-less side, the int8 reference bias is up to 0.002, and one headline MMDocIR certificate lapses under clustering. Re-normalizing the int8 reference for ColEmbed and 4b-v2 and re-scoring is the only real fix.
- **Density.** With the body exactly full, the paper will still read as dense to a generalist after every swap in Section 4. Clarity will move from about 2 to about 3, not higher.

Source files (read-only):
- `/private/tmp/claude-501/-Users-michalprusek-PycharmProjects-SUJBOT-benchmarks/81658746-fb18-46e0-96f4-1125fe8c3bba/scratchpad/review3/main.tex`
- `/private/tmp/claude-501/-Users-michalprusek-PycharmProjects-SUJBOT-benchmarks/81658746-fb18-46e0-96f4-1125fe8c3bba/scratchpad/review3/tables/scale_deficit.tex`
- `/private/tmp/claude-501/-Users-michalprusek-PycharmProjects-SUJBOT-benchmarks/81658746-fb18-46e0-96f4-1125fe8c3bba/scratchpad/review3/tables/numbers.tex`