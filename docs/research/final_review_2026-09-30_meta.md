**(1) Meta-review**

*Consensus.* All five reviewers read the same claim: a checkpoint that stores its backbone's hidden state tolerates 8× binarization, a checkpoint whose projection head narrows that state does not, and moving the bottleneck moves the tolerance. Soundness is scored 3–4. The experiments are careful: 11 checkpoints from 6 backbone families, 3 corpora, a sweep to 150k pages, non-inferiority tests at a fixed margin with Bonferroni correction over 344 tests, and within-checkpoint interventions filed as predictions. Clarity is scored 2 by all five. Overall scores are 0/+1/+1/+1/−1 (p 0.27–0.35). The paper is a borderline reject, pulled down by one conceptual issue and one presentation issue.

*Key strengths.*
- Honest and unusually rigorous inference. Losses come with upper bounds, and the paper states its limits itself.
- The interventions are the paper's best evidence:
  - Cutting ColEmbed to a 128-d prefix loses 0.047 where the parent loses −0.001.
  - Bypassing the head restores tolerance on three non-NVIDIA lineages (−0.008 / −0.004 / 0.004).
- It gives a practical answer to "can I binarize my ColPali/ColQwen index?": a 128-d index loses 0.016–0.038 on ViDoRe in every tested cell and certifies in none under correction.
- The bypass beats the shipped index on bytes and quality for two small checkpoints.
- The loss is stable across corpora and sizes.

*Decisive weaknesses.*
- **W1: head and width cannot be told apart. Raised by 5 of 5 reviewers; this sets the novelty ceiling.**
  - Among released checkpoints, having a head and having d ≤ 320 coincide exactly.
  - Every intervention changes d.
  - The paper's own matched-width control (PCA to 1,024/512 at 0.002/0.003 vs bypassed 768/960 at −0.008/0.004) supports width. The text says it "bounds the width confound", which gets it backwards.
  - The head audit makes it worse: 6 of 8 heads carry at most a small trained update, 5 of them are documented random initializations, and ColSmol's head is pure random init.
  - "Narrow sign codes lose more" is expected a priori (RaBitQ [20], Bordes [8], NVIDIA [63,39]).
  - The title, the abstract's "read off the published weights" and the conclusion's "the head predicts the class" claim more than this evidence supports.
  - What survives beyond width: at d = 128, which directions are kept moves the loss threefold (PCA 0.015 vs prefix 0.047); the shipped 128-d heads spread 3.5× (0.011–0.038); the bypass result; and certification in a setting that was untested at d = 128. The paper never states these as its answer to W1.
- **W2: bookkeeping crowds out the argument. Raised by 5 of 5 reviewers.**
  - Sec. 3 "Family, registration, robustness" runs about 27 lines.
  - One sentence says MMDocIR was kept out of the family "to spare a certificate". It alarms readers and appears to contradict Table 2's adjusted MMDocIR bounds.
  - Sec. 6 narrates family sizes 262, 276 and 308 that nothing reconciles with 344.
  - The same split goes by five names (head-less/projected, wide/narrow, regime, class, group), and "probe", "wide" and "battery" are used before they are defined.
- **W3: the unit of analysis is wrong for the class claim.** Every inference is per cell over queries. The class claim is about 11 checkpoints (3 vs 8, all 3 from NVIDIA), and no checkpoint-level statement is given.
- **W4: moderate issues.**
  - The bypass is ViDoRe-only and three small checkpoints, yet the intro calls it the "sharpest consequence".
  - Three places say "trained head", which the head audit contradicts.
  - The paper never says who needs residual compressibility, given that the dense index is the floor.

**(2) Acceptance probability (ECIR 2027 full paper, base rate about 20–25%)**

- **As is: 0.25 (plausible range 0.18–0.32).**
  - The reviewers' p estimates (mean about 0.31) already price in their objections. But the one −1 comes from the generalist AC and is about novelty, and that is the view a PC discussion tends to adopt.
  - W1 is visible from Fig. 1 alone: the x-axis is width.
- **After the text changes below: 0.32 (plausible range 0.25–0.40).**
  - Clarity (2 across the board) is what text fixes. Cutting about 25 lines of bookkeeping and conceding W1 up front changes the reviewers' finding from "hidden flaw" to "stated scope".
  - That plausibly lifts one or two +1s toward +2, most likely the stats and vdr-practitioner reviewers, whose objections are fully text-addressable.
  - Originality (2–3) does not change, because the direction of the effect is still expected. The generalist and ir-efficiency reviewers are unlikely to flip on wording alone.
  - This is below the plans' 0.38–0.45, because I can't name a reviewer who moves from 0/−1 on text alone.
- **With E1 or a random-projection-128 control landing before 2026-10-05: about 0.38.**

**(3) Merged ranked text changes (★ = must-do)**

Rules for all edits:
- Edit the words around the numeric macros (`\probe*`, `\stor*`, `\battN`, `tables/numbers.tex`); do not retype numbers.
- Run `paper/check_pages.sh` after each batch.
- Caption lines and abstract reflow are the least certain line estimates.

1. ★ **Abstract** (main.tex:171). Line cost: +1.
   - "We show that a projection head spends this compression budget before the index is built, so whether a checkpoint has headroom can be read off the published weights." becomes: "We show that a projection head spends this budget before the index is built, by narrowing the stored vector, so headroom can be read off the checkpoint: whether it stores a head's output, and at what width."
   - "restores it, in two cases past the shipped index" becomes "restores it on ViDoRe, in two cases past the shipped uncompressed index".
   - Split the last sentence: "…up to 150k pages. The head predicts the class; only a certificate on the target corpus fixes the recipe."
2. ★ **Intro: what is known and what is new.** Insert after "…still to be tested at 128 [63,39]." Line cost: +3.
   - Proposed: "That a sign code loses more on fewer dimensions is expected, its similarity error shrinking roughly as 1/√d [20,8]. Untested is where shipped visual late-interaction heads leave their checkpoints, and whether it can be undone. Six of the eight heads carry at most a small trained update on a base layer, five of them documented as random initializations (Section 3); at equal width the directions kept still move the loss threefold; and bypassing three heads restores the headroom."
   - Keep [20,8] as the citations. The literature audit (literature_I.md row 13) rejected Charikar/SimHash as redundant with RaBitQ. The authors may add it anyway, since the references do not count toward the 12 pages.
   - Paid by shortening the intro certificate sentence to: "Every test is a non-inferiority certificate at δ = 0.01 nDCG@10 fixed in advance [47,51] (Section 3)." (−2)
3. ★ **Sec. 4 "Trained or not?": concede width, then give the rebuttal** (main.tex:~495–506). Line cost: 0.
   - Replace "which bounds the width confound. What a bottleneck keeps matters as much: … which is pending." with: "At matched width a head-less and a bypassed state behave alike, so width, not the head as such, is the proximate variable; the head matters because it is where released checkpoints lose width. Width is not sufficient: at d = 128 a prefix loses 0.047, three times an untrained PCA (0.015), and the six shipped 128-d heads span 0.011–0.038, ColSmol's random projection among them at 0.025. We do not separate a trained head from an untrained bottleneck of equal width on one backbone."
   - Intro "One claim": change "and bound the width" to "; width they cannot separate from the head, since the head is where released checkpoints lose it".
   - Paid by deleting the duplicate PCA/prefix sentence in "Imposing a bottleneck" (−2).
4. ★ **Sec. 3 "Family, registration, robustness": cut to about 8 lines** (main.tex:~398–423). Line cost: −14.
   - Keep:
     - 344 tests, Bonferroni, and the definitions of "certified under correction" and "nominal".
     - The margin and test were fixed after the sweep was first scored but before any family run.
     - 192 tests filed before scoring and 152 after; 50 of the pre-filed 192 certify.
     - The recipes of the first four checkpoints and of the controls were committed post hoc.
     - EigQ was chosen from 17 candidates on three checkpoints (name them) and held out on eight.
     - "Adding tests only demotes; every filing and demotion is dated in the artifact; Table 2 shows the final family."
     - What stands outside the family (bypass tests, sweep, † aggregates).
     - One sentence: "t-test, bootstrap and clustered flips change only verdicts at the margin, which also depend on query count and Monte-Carlo resolution (supplement), so Table 2 prints bounds."
   - Delete: the five-demotion story, the (hits+1)/(B+1) episode, the MMDocIR "spare a certificate" sentence, the 13.5-flip arithmetic, and the 5-of-78 count.
5. ★ **Sec. 6 bookkeeping** (main.tex:~584–594). Line cost: −3.
   - Change to: "Every slide binarization verdict came out as filed; 4b-v2's has since become nominal-only as the family grew (Table 2)."
   - Change "(Table 2; ColEmbed's and NemoRet's sit at 15 flips against the 13.5-flip threshold)" to "(Table 2)".
6. ★ **Sec. 4 "The fixed probe": checkpoint-level test** (main.tex:~454–455). Line cost: +2.
   - Replace "certificates stand beside them, not in the definition" with: "The claim's unit is the checkpoint: under exchangeable labels, the head-less checkpoints hold the three smallest losses with probability 1/165 on ViDoRe and on slides (1/56 on MMDocIR). This is descriptive: all three are NVIDIA's and the corpora share checkpoints, so the causal weight rests on the within-checkpoint interventions below."
   - Do not give a 6-vs-8 p-value; the bypassed states share their parents.
7. ★ **One vocabulary.** Line cost: −1.
   - Delete "A regime is … not bytes (Section 5)."
   - Replace wide/narrow with head-less/projected, regime with class, and battery with family (body and Table 3 subheader).
   - Intro, first use: "the same probe, 8× binarization (one bit per stored dimension), on three corpora".
   - Change the † in the Table 2 and Table 4 captions from "ledger aggregate, not tested" to "aggregate over recipes outside the family, not tested".
8. ★ **"Trained head" contradictions and the "post hoc" contradiction.** Line cost: 0.
   - Table 3 header (tables/storage.tex:18): "a trained head narrows it" becomes "a head narrows it".
   - Sec. 5: "compressed by training" becomes "compressed by their head".
   - App. A1 caption: "a trained head maps them" becomes "a head maps them".
   - Sec. 4: "as post-hoc tests outside the family" becomes "as filed predictions certified outside the family".
9. ★ **Scope the bypass.** Line cost: +1.
   - Intro: "The claim's sharpest consequence is practical" becomes "A practical consequence, so far on ViDoRe only:", and "for two of three checkpoints" becomes "for two of three small checkpoints".
   - Limitations: "The head bypasses ran on ViDoRe at 19k only, on checkpoints of at most 3B parameters; why their uncompressed quality rises is reported, not explained."
10. ★ **Conclusion** (main.tex:~671–674). Line cost: +1.
    - Replace "The head predicts the class, a certificate the recipe." with: "The width a head leaves, and the directions it keeps, predict how far a checkpoint can be compressed; only a certificate on the target corpus selects the recipe."
    - "between regimes" becomes "between classes".
11. **Sec. 5: deployed practice and GB move.** Line cost: −1.
    - After the dense-index clause, add: "Binarizing a 128-dimensional index, as deployed for ColPali [6], loses 0.016–0.038 on ViDoRe in every tested cell and certifies under correction in none (Table 2)."
    - Delete the "At 150,000 pages … 11 and 58 GB" sentence; its 469→58 GB figure moves to change 12.
    - "A regime is no buying guide" becomes "The class is no buying guide".
12. **Sec. 2 "The deployment setting": argue the setting positively.** Line cost: +1.5.
    - Replace "compression here reduces storage, not latency (timings…)" with: "compression here reduces storage, which already binds at 150k pages, where ColEmbed's int8 index takes 469 GB and its certified binary one 58 GB. Scoring the codes directly is the stricter test: a full-precision rescoring stage must keep the full-precision vectors and so saves none of these bytes (timings, reranking baseline: artifact)."
13. **Intro: who needs residual compressibility.** After "(Section 5).", add: "It is the question of a deployment already committed to a checkpoint (by quality, licence or an embedded collection) and of a provider deciding whether to ship a head; storage efficiency is the question of choosing one." Line cost: +2.
14. **Sec. 7 mechanism: tighten.** Line cost: −1.
    - Replace "Dense text embedders qualify this: … points the same way." with "Width alone does not explain the spread at d = 128 (Section 4), so the dimensions actually used count, as for dense embedders [52,1]."
    - [54] stays cited in Sec. 2.
15. **Sec. 3 margin clause and the fp16 parenthetical.** Line cost: net −0.5.
    - Change "not which group tolerates more (supplement)" to "not the split, which needs no margin: head-less losses ≤ 0.004, projected ≥ 0.007 (Table 2)" (+0.5).
    - Delete "(0.078 on an fp16 ladder, a substrate difference, both several times the margin)" (−1).

**Line ledger.**
- Added: +11.5 (changes 1, 2, 6, 9, 10, 12, 13, and the margin clause in 15).
- Cut: −21.5 (changes 4, 5, 7, 11, 14, and the fp16 parenthetical in 15).
- Changes 3 and 8 are net 0.
- Net about −10 lines. That is the buffer for reflow.
- Reserve cuts, if still over: the ResQ byte-formula sentence (−1.5); the "seven cells removed" clause (−1).
- Retitle: no. With the abstract fixed, "spend" is defensible, the title was changed once already, and the deadline is 5 days out.

**(4) What text cannot fix (the ceiling)**

Cheap, from the existing int8 cache, feasible before the deadline:
- **E1:** ColEmbed PCA-320 vs Tomoro-8B/4B (trained 320-d heads), binarized. This is the only same-backbone, equal-width test of head vs width.
- **Random-projection-128 on ColEmbed.** Tests directly whether the shipped heads act like a random (JL) projection to 128-d.
- **Haar-rotated vs unrotated plain sign binarization** on the 3 head-less, 3 projected and 3 bypassed states. The ledger already shows EigQ-1 losing more than plain binarization (e.g. 4b-v2 0.014 vs 0.002; ColModernVBERT-pre 0.033 vs −0.008). That cuts against the 1/√d story and suggests alignment with the native coordinates matters. At minimum it should be reported descriptively.

Needs new embeddings:
- Bypass on MMDocIR and slides. The three models are small (250M–3B), so this is plausibly about a day of compute.
- Bypass on Tomoro-8B, the only fully trained 128/320 head.

Inherent:
- The native head-less class is one vendor, n = 3.
- Head and width are collinear across released checkpoints.
- Scope is exhaustive scoring at ≤150k pages; nothing is claimed for 10⁶+ pages or two-stage pipelines.
- The practical payoff is bounded by the 8-KB dense floor, which matches or beats four of eight projected certified indexes.
- The direction of the effect is expected a priori, which caps originality at about 3 whatever the wording.

Files: /private/tmp/claude-501/-Users-michalprusek-PycharmProjects-SUJBOT-benchmarks/81658746-fb18-46e0-96f4-1125fe8c3bba/scratchpad/final_review/main.txt, main.tex, tables/storage.tex; /Users/michalprusek/PycharmProjects/SUJBOT_benchmarks/paper-proposals/literature_I.md (row 13, Charikar rejected).