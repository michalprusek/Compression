# R1 — Quantization–Quality–Latency Pareto Frontier for Late-Interaction Retrieval, Swept Over Corpus Scale

**Date:** 2026-07-15 · **Target:** ECIR 2027 full paper · **Models:** ColEmbed v2 8B
(`nemotron-colembed-vl-8b-v2`, 4096-d/token, CC-BY-NC), ColNomic-7b
(`colnomic-embed-multimodal-7b`, native 128-d/token, Apache-2.0), ColQwen2.5-3B (native
128-d/token, non-commercial). **Corpora:** SÚJB Czech legal (517 pages, 1010 synthetic
queries, anchor); ViDoRe v3 pooled EN ladder 500→150k (deep 92-query set for paired
trajectory; wide 2419-query tier at 19k/40k/150k for power); MMDocIR (20,395 pages, 1658
queries, third full-eval corpus — **ColNomic + ColEmbed only; no ColQwen MMDocIR run**).
**Metric:** nDCG@10 primary. All compression is
**offline post-processing of cached int8 multi-vector embeddings**; the offline engine is
parity-gated against published online numbers (§8). Runs on kajman (2× L40S);
`runs/r1_frontier.csv` (1389 rows) is the master ledger.

**Pre-registration.** The knee criterion (paired one-sided non-inferiority permutation
test, margin 0.01 nDCG@10, 10k permutations, α=0.05) and the scale×compression interaction
contrast were fixed *before* the ladder data existed (`bench.mvcomp.knee`). We report both
the legacy "significantly-below-full" framing and the pre-registered non-inferiority knee,
and flag where they disagree.

---

## 1. Production summary — the money table

Per model: the recommended production recipe (chosen to jointly optimise nDCG × query
latency × index bytes — the paper's three axes), with the full-precision baseline for
reference. Latency is median ms/query for an exact full scan of the 517-page SÚJB index,
batch=1, index resident on device (§9 caveat: implementation-bound, relative ordering is
the claim). vid19k = deep 92-query ladder at 19k pages.

| Model (license) | Full nDCG SÚJB / vid19k | **Recommended recipe** (ratio) | Recipe nDCG SÚJB / vid19k | KB/page | Index / 10k pages | ms GPU / CPU |
|---|---|---|---|---|---|---|
| **ColNomic-7b ⭐** (Apache-2.0) | 0.866 / 0.662 | **token-pool-50%** (2×) · binary (8×) | 0.860 / 0.663 · 0.844 / 0.649 | 142 · 36 | 1.46 GB · 364 MB | 0.65 / 93 · 11 / 37 |
| ColEmbed v2 8B (CC-BY-NC) | 0.848 / 0.703 | **binary** (8×) · PCA-256→PQ-64 (62×) | 0.844 / 0.698 · 0.839 / 0.680 | 386 · 50 | 3.96 GB · 510 MB | 29 / 224 · 61 / 2416 |
| ColQwen2.5-3B (non-comm) | 0.769 / 0.653 | **token-pool-50%** (2×) | 0.759 / 0.656 | 142 | 1.46 GB | 0.66 / 84 |
| Qwen3-VL-Embedding-8B dense (Apache-2.0) | 0.749 / 0.645 | — (single 4096-d fp16 vector) | 0.749 / 0.645 | 8 | 80 MB | 0.27 / 3.4 |
| + Qwen3-VL-Reranker-8B d20 (Apache-2.0) | 0.824 / 0.705 | — (quality ceiling reference) | 0.824 / 0.705 | 8 (+~350 imgs)¹ | 80 MB¹ | ~7 100–7 300 / —² |

¹ Reranking needs the page renders available at query time (+~350 KB/page for PNGs, or
re-render from source PDFs on demand); the vector index itself stays 8 KB/page.
² ≈7.1–7.3 s/query = dense scan + 20 pairs through the 8B cross-encoder reranker on an L40S,
at the **measured 356 ms/pair (ViDoRe image-arm, 7.13 s/q) / 367 ms/pair (SÚJB, 7.34 s/q)**;
no CPU path (8B cross-encoder per pair is impractical on CPU). These per-pair costs come from
the **rerank-pipeline runs** (over 200 ViDoRe / 1010 SÚJB queries), **not** the R1
index-resident latency harness — dense/rerank rows are absent from `runs/r1_latency/`, which
only timed the compression scorers. (The earlier "234 ms/pair → 4.7 s" was an estimate not
traceable to any measurement and understated the real cost ~1.5×.) dense nDCG at vid19k uses
the identical 92-query ladder set. The SÚJB money-table row pairs SÚJB quality (0.824) with
the SÚJB-measured 7.34 s/q.

**Production pick: ColNomic-7b.** It is the only **Apache-2.0** late-interaction model, and
at full precision it is the **strongest retriever on the in-domain SÚJB corpus** — 0.866
nDCG@10, beating ColEmbed (0.848, CC-BY-NC) *and* the dense+reranker pipeline (0.824) on the
domain corpus. That lead is domain-specific: on generic ViDoRe the ordering flips and
ColEmbed leads at *every* ladder point (19k: 0.703 vs 0.662, §2/§5), so "strongest" is a
SÚJB claim, not a global one. Its native-128-d tokens make it ~11× smaller per page than
4096-d ColEmbed before any compression.

**Cross-model latency in the table is not apples-to-apples** (per §9): ColNomic's recommended
row is shown at its **pool50** path (0.65 ms GPU) and ColEmbed's at its **binary** path, and
ColEmbed's packed-Hamming GPU kernel is un-optimized — 29 ms is actually *slower* than
ColEmbed full MaxSim (10.6 ms GPU). The clean model-vs-model comparison is **MaxSim-to-MaxSim:
ColNomic full 1.47 ms vs ColEmbed full 10.6 ms = 7×**, not the ~45× a naïve 0.65-vs-29 read
suggests. The within-model recipe latencies (each recipe measured on its own native scorer)
are valid as shown. The catch (RQ5b, §5): native-128-d models have **little compression
headroom** — token-pooling is free (2×, lossless) but bytes below that cost quality
(binary 8× = −2.2pt). If you need aggressive storage reduction and CC-BY-NC is acceptable,
**ColEmbed → binary (8×, certified non-inferior) or PCA-256→PQ-64 (62×, near-lossless)** is
the compression champion. ColQwen2.5 is dominated (lowest full score, least compressible)
and non-commercial — no production role.

Recipe glossary: **pool50** = agglomerative token pooling to 50% of patches (doc-side);
**binary** = 1-bit sign of each raw dimension, asymmetric scoring (fp16 query × binary doc);
**PCA-256→PQ-64** = uncentered-PCA to 256 dims then product-quantise to 64 bytes/patch with
decode+renorm ADC; **stack** = pool × PCA × PQ composed. All fits are unsupervised,
doc-side, no query leakage.

**Secondary metrics (recall@10 / MRR@10) and confidence.** nDCG@10 is the headline; the
secondary metrics show *where* compression's small nDCG cost lands. Compression is
**recall-neutral** — recall@10 stays within ≤1 pt of full — so the nDCG give-up is almost
entirely **rank precision (MRR@10)**, not missed golds; binary costs slightly more MRR than
the free pool50 (SÚJB / vid19k):

| recipe | recall@10 | MRR@10 |
|---|---|---|
| ColNomic full | 0.969 / 0.698 | 0.832 / 0.751 |
| ColNomic pool50 (2×) | 0.969 / 0.716 | 0.825 / 0.745 |
| ColNomic binary (8×) | 0.963 / 0.702 | 0.805 / 0.746 |
| ColEmbed full | 0.970 / 0.728 | 0.808 / 0.817 |
| ColEmbed binary (8×) | 0.965 / 0.725 | 0.804 / 0.798 |
| ColEmbed PCA-256→PQ-64 (62×, native fit) | 0.959 / 0.714 | 0.799 / 0.787 |
| ColQwen2.5 full | 0.935 / 0.728 | 0.716 / 0.730 |
| ColQwen2.5 pool50 (2×) | 0.932 / 0.730 | 0.703 / 0.732 |

**Bootstrap 95% CIs (per-query, 2000 resamples)** confirm the power split of §9: the SÚJB
anchor (1010 q) is tight — ColNomic full 0.866 [0.850, 0.882], ColEmbed full 0.848 [0.833,
0.864], binary 0.844 [0.829, 0.861] — so the SÚJB domain-flip ordering (CN > CE > rerank) has
non-overlapping headroom, whereas the 92-query vid19k trajectory is wide — ColNomic full
0.662 [0.592, 0.728], ColEmbed full 0.703 [0.638, 0.765] — i.e. ±0.07, which is why per-point
vid19k differences below ~2–3 pt are ties, not gaps (§5, §9).

---

## 2. Scale trajectory 500 → 150k (headline): conventional compression is scale-invariant

The pre-registered worry (RQ2) was that high compressibility is a *small-corpus* artifact
that evaporates as distractor density grows — the regime MS-MARCO-calibrated text-LI
literature lives in but ColPali-family compression work never tests. **It does not
evaporate.** Across a 300× corpus sweep, no conventional compression family drifts
measurably away from full precision.

**Deep 92-query ladder, ColNomic full precision (nested distractor pools on a fixed 19k
ViDoRe base):**

| pages | 500 | 2 000 | 8 000 | 19 000 | 39 600 | 75 000 | 150 000 |
|---|---|---|---|---|---|---|---|
| **CN full** | 0.8914 | 0.8325 | 0.7408 | 0.6619 | 0.6605 | 0.6538 | 0.6476 |
| **CN binary** (8×) | 0.8814 | 0.8254 | 0.7321 | 0.6491 | 0.6485 | 0.6452 | 0.6381 |
| gap (full − bin) | 0.010 | 0.007 | 0.009 | 0.013 | 0.012 | 0.009 | 0.010 |

Seeds: 500/2k/8k/19k are 3-seed means (s0–s2); ≥39.6k are single-seed (s0). Full/binary
seed ranges run 0.001–0.022 nDCG@10, so the per-point gap wobble (0.007→0.013) sits **within
seed noise** — read it as **~0.01 ± noise**, a flat one-point binary cost, not a resolved
per-scale signal. The full-precision curve falls with corpus size (more distractors —
expected), but the binary gap is flat at every scale. ColEmbed shows the same pattern to its
40k ceiling (mmdocir-distractor cache): CE full 0.9011 / 0.8435 / 0.7618 / 0.7034 / 0.6999
at 500/2k/8k/19k/40k; **CE binary is ≥ full through 8k** (0.9027 / 0.8495 / 0.7636 vs
0.9011 / 0.8435 / 0.7618) and only ≤0.6 pt behind at 19–40k — effectively lossless. The 2×
**pool50 is ≥ full at every point for ColEmbed** (0.9047 / 0.8514 / 0.7692 / 0.7078 / 0.7028);
for **ColNomic it crosses from slightly below full at the small points (500 0.8901<0.8914,
2k 0.8311<0.8325, 8k 0.7343<0.7408, ≤0.7 pt) to above full at ≥19k** (pool50 0.6658 > full
0.6619) — consistent with its (weak, n.s.) negative scale slope below, not "≥ full everywhere".

**Wide 2419-query tier** (5× statistical power; the **representative** query set — its
absolute levels are lower than the deep ladder not because the corpus is harder but because
the deep 92-query ladder is a **significantly *easier* subset**: within the same wide-19k run
the 92 ladder queries score above the other 2327, MWU one-sided p=0.038 (CN) / 0.011 (CE),
and score identically whether measured deep or wide — so the level gap is pure query
selection, not corpus hardness; §9):

| | ViDoRe 19k | 40k | 150k |
|---|---|---|---|
| CN full | 0.611 | 0.608 | 0.602 |
| CN binary (8×) | 0.599 | 0.597 | 0.590 |
| CN pool50 (2×) | 0.607 | 0.604 | 0.598 |
| CE full | 0.635 | 0.629 | — |
| CE binary (8×) | 0.636 | 0.631 | — |

On the high-power wide set the full curve is even flatter (CN −0.9pt over an 8× corpus
growth) and CE binary is *lossless* (≥ full). The 92-query ladder overstates the absolute
level (0.66 vs 0.61 at 19k — query selection, see above) but agrees on every compression
delta; the wide tier is the representative absolute trajectory and, being high-powered, is
also what certifies compression (§3).

**Pre-registered scale × compression interaction test** (`scale_interaction`: OLS slope of
the paired per-query full−method degradation on log₂(corpus size), pooled over all
(query, size) cells; size labels permuted within-query, 10k permutations; the same 92
queries at every deep-ladder point). Slope = **extra nDCG@10 points of degradation per
doubling of the corpus**; slope ≈ 0 is the scale-invariance claim.

| model | method | ratio | slope / doubling | p (within-query perm) | verdict |
|---|---|---|---|---|---|
| ColNomic | binary | 8× | **+0.0001** | 0.91 | flat |
| ColNomic | pca64 | 2× | −0.0001 | 0.96 | flat |
| ColNomic | PCA-64→PQ-32 (pcapq64m32) | 4× | −0.0014 | 0.12 | flat |
| ColNomic | pool50 | 2× | **−0.0016** | 0.003† | **flat (n.s. at query level)**† |
| ColNomic | stack pool50-PCA64-PQ16 | 14× | +0.0019 | 0.079 | flat (n.s.) |
| ColEmbed | binary | 8× | +0.0012 | 0.15 | flat |
| ColEmbed | PCA-256→PQ-64 | 62× | +0.0023 | 0.091 | flat (n.s.) |
| ColEmbed | pool50 | 2× | +0.0006 | 0.29 | flat |
| ColQwen | binary | 8× | +0.0018 | 0.38 | flat (500→19k only)‡ |

† **The one "significant" permutation p does not survive a dependence-robust reanalysis.**
The within-query permutation conditions out between-query variance and treats the 92×7 nested
cells as the resolution, but the nested pools violate size-exchangeability (the pool at size
*s*+1 ⊃ the pool at *s*, so a query's 7 degradations are strongly dependent, not
exchangeable). Making the **query the unit of inference** — one OLS slope per query (mean =
the pooled slope, −0.00161, exactly), then testing the 92 slopes — gives **t-test p=0.13,
Wilcoxon p=0.37, sign test 19 pos / 22 neg / 51 flat, p=0.76**. 51/92 queries have identically
flat degradation (the low-gold "easy" queries of §9); the permutation p rides on a handful of
high-magnitude queries and a coin-flip sign split, and overstates significance ~40×. The
query-level test is the **primary** criterion: ColNomic pool50 is **flat/n.s.**, not
"improves with scale." (Reported both, with the dependence caveat.)
‡ The ColQwen ladder **stops at 19k** (no 40k–150k points), so its slope spans 500→19k (~5
doublings), not the full 500→150k the other rows cover.

**No conventional method has a robust positive scale slope** at any ratio, on either 4096-d
or native-128-d models (ColNomic over 500→150k ≈ 8 doublings; ColEmbed/ColQwen ceiling at
40k/19k respectively). At the query level of inference (the primary test, see †) **none of
the nine slopes is significant** — including ColNomic pool50, whose lone permutation p=0.003
is a nested-dependence artifact (t-test p=0.13). The most aggressive stack (14×,
pool50-PCA64-PQ16) has the largest positive slope (+0.0019) but does not clear α=0.05
(p=0.079); its worst-case implied cost is ~1.6 pt of extra degradation across the full 300×
sweep (a ColNomic-only span — 300× / 150k claims apply to ColNomic, which is the only model
run past 40k). The nine interaction tests are not Holm-corrected in this table (they would
survive Bonferroni/9 = 0.0056 anyway); the point is moot since the one nominally significant
result fails the correct unit-of-analysis test regardless.

**Gold-density robustness.** Gold density is high at the small ladder points (400 golds is
80% of 500 pages, 20% of 2000), so the slope could be a gold-dilution artifact. Re-running
the interaction on the low-gold **≥8k sub-ladder** does *not* rescue a clean null: ColNomic
pool50 goes *more* negative (−0.0035, p=0.0001) while **ColEmbed pool50 flips to a
significant *positive* slope (+0.0028, p=0.017)** and ColEmbed binary's triples (+0.0040,
p=0.12, n.s.); ColNomic binary stays flat (+0.0005, p=0.71). The direction of sensitivity
**differs by model** (ColNomic pool50 more negative, ColEmbed pool50 more positive), so the
clean "compression tolerance is scale-invariant regardless of encoder" framing is softened:
on the non-degenerate ≥8k range ColEmbed pool50 has a small positive slope. The headline
survives on the load-bearing recipe — **binary is flat on both models on both the full and
the ≥8k ladder** — but "no positive slope anywhere" is too strong.

**Compression tolerance is primarily a property of the encoder+recipe, not of corpus size**
— the headline negative-of-a-worry result, now stated as scale-*invariance* (flat slopes)
rather than the fragile "pool50 improves with scale."

---

## 3. Non-inferiority knees (pre-registered, margin 0.01)

The legacy knee ("largest compression not significantly *below* full") rewards noise: a
weak, underpowered experiment fails to reject and calls more compression "safe". We
pre-registered the inverse — a one-sided **non-inferiority** test that must *positively*
certify "no worse than full by more than 0.01 nDCG@10" — and report the largest certified
ratio per model×corpus.

| model | corpus (power) | largest **certified** non-inferior | point-estimate retention |
|---|---|---|---|
| ColEmbed | SÚJB (1010 q) | **binary 8×** (also pca512, pool50-50 @8×) | ~99% to 124× (stack 0.838 = 98.8% of full) |
| ColEmbed | MMDocIR (1658 q) | **binary 8×** (also pca512 @8×) | pca256 −1.5pt @16× |
| ColEmbed | **ViDoRe-wide (2419 q)** | **binary 8× + pool50 2×** (both @19k **and** 40k) | binary −0.1/−0.2 pt, pool50 +0.3/+0.2 pt (both ≥ full) |
| ColNomic | SÚJB (1010 q) | **none** (even pool50 −0.6pt not certified) | pool50 99.4%, binary 97.4% |
| ColNomic | MMDocIR (1658 q) | **none** | pca64 97.6%, binary 96.9% |
| ColNomic | **ViDoRe-wide (2419 q)** | **pool50 2×** (@19k, 40k **and** 150k) | binary +1.1 pt (NOT certified, p=0.74) |
| ColQwen | SÚJB (1010 q) | **none** | pool50 98.6% |

Three things fall out. **(i) The 4096-d ColEmbed certifies 8× (binary) losslessly on
*three* independent high-power corpora** (SÚJB + MMDocIR + ViDoRe-wide, all p=0.0001) — the
free-binarization result is not a single-corpus fluke. **(ii) At wide (2419-q) power the 2×
pool50 certifies on *both* encoders** — ColNomic pool50 certifies at 19k, 40k *and* 150k
(mean_diff +0.0037 to +0.0042, p=0.0001), which **neither SÚJB (1010 q, md +0.0056) nor
MMDocIR could do**; ColEmbed pool50 certifies at 19k/40k too. So the earlier "native-128-d
models certify nothing" was an artifact of the SÚJB/MMDocIR power ceiling, not a property of
128-d tokens: give the test 2419 queries and the free 2× pool50 certifies. **(iii) Below
pool50 there is still no free lunch on native-128-d models** — ColNomic binary (8×) is *not*
certified even at wide power (mean_diff +0.011, p=0.74); its point estimate is close (~97%)
but the paired variance rules out certification. That sub-pool50 wall is the statistical face
of RQ5b (§5): the 4096-d encoder certifies 8× binary, the 128-d encoders certify only the
2× pool50.

**Statistical vs practical knee.** On the low-power 92-query *deep* ladder only **pool50**
(and, for ColNomic, dense+reranker and the high-budget FDE+rescore) certifies non-inferior at
any scale — not because compression suddenly hurts, but because MDE ≈ 2–3pt there (§9); the
high-power ViDoRe certifications above come from the **wide 2419-q tier**, not the deep
ladder. The
point estimates tell the deployable story the certification can't: ColEmbed's stacked
**pool50-PCA256-PQ64 retains 98.8% of full at 124× (25 KB/page)**, entirely consistent with
the SÚJB anchor. Report both; deploy on the point estimate, cite the certification.

---

## 4. FDE / MUVERA: model-dependent collapse under exact scan at scale

MUVERA's Fixed Dimensional Encoding (FDE) reduces each multi-vector document to a single
long vector scored by one dot product — its selling point is ANN over *millions* of docs.
We test what remains in the small-corpus exact-scan regime (storage + single-dot-product
simplicity, pgvector deployability), and it **collapses — but how badly depends on the
model.**

**FDE-only and FDE→exact-rescore-top-k, nDCG@10 across the deep ladder:**

| model | config | 500 | 2 000 | 8 000 | 19 000 | 150 000 |
|---|---|---|---|---|---|---|
| ColEmbed | FDE-only (r16k5p64, 64 KB) | 0.637 | 0.078 | 0.071 | 0.071 | — |
| ColEmbed | FDE→rescore-20 | 0.822 | 0.257 | 0.075 | 0.071 | — |
| ColEmbed | FDE→rescore-100 | 0.896 | 0.821 | 0.156 | 0.083 | — |
| ColNomic | FDE-only (r8k4p0, 32 KB) | 0.783 | 0.690 | 0.563 | 0.485 | 0.450 |
| ColNomic | FDE→rescore-20 | 0.857 | 0.788 | 0.688 | 0.614 | 0.599 |
| ColNomic | FDE→rescore-100 | 0.889 | 0.822 | 0.730 | 0.663 | 0.645 |

These are 3-seed means; the **FDE mid-trajectory is seed-bimodal and must be read with
error bars**. The ColEmbed 2000-page rescore-20 cell "0.257" is the mean of three seeds
{0.083, 0.108, 0.579} (range **0.496**); ColEmbed FDE-only at 500 has range 0.19, and
rescore-100 at 8000 (0.156) has range 0.126 — these intermediate levels are averages of a
bimodal recover-or-collapse outcome, not meaningful plateaus. By contrast, at 8k/19k **all
three seeds agree to <0.001** (ColEmbed ≈0.071, range 0.00), so the *collapse verdict is
rock-solid* even though the mid-trajectory is noisy; ColNomic's seed ranges are modest
throughout (≤0.02). The conclusion below is stated on the seed-stable endpoints.

**ColEmbed FDE collapses** (0.82 → 0.07 from 500 to 19k even with rescore-20, seed-stable
from 8k); **ColNomic FDE degrades gracefully.** Crucially, **deep rescore rescues the
native-128-d model across the whole ladder**: ColNomic FDE→rescore-100 is near-lossless at
*every* scale — 0.663 vs 0.662 at 19k (100%), 0.822 vs 0.833 at 2k (98.7%), and **0.6447 vs
0.6476 at 150k (99.6%)** — so FDE is usable *as a candidate generator* for 128-d models even
at 150k, at the cost of 100 exact rescores per query. ColEmbed gets no such rescue: its
FDE-only candidate set is already poisoned by 2k pages, so rescore has nothing to recover
(rescore-100 0.156 at 8k → 0.083 at 19k). The interaction is huge — this is the study's
clearest RQ2×method effect and a genuine negative result for MUVERA on **high-token-dim**
visual encoders, while the low-token-dim path (FDE→deep-rescore) survives.

**Budget-scaling control — did bigger FDE budgets rescue it? No.** We swept the FDE
capacity up to reps=32, ksim=6, dproj=64 (r32k6p64, **256 KB**; = 32·2⁶·64 = 131072 dims ×
2 B) and full-native-dim projection (r16k6p0):

| model | budget (fde_dim = reps·2^ksim·dproj) | rescore-100 @ 2k | rescore-100 @ 19k |
|---|---|---|---|
| ColEmbed | r16k5p32 (32 KB) | 0.668 | 0.156 |
| ColEmbed | r16k5p64 (64 KB) | 0.821 | 0.083 |
| ColEmbed | r32k6p64 (256 KB, largest) | 0.828 | 0.104 |
| ColNomic | r8k4p0 (32 KB) | 0.822 | 0.663 |
| ColNomic | r16k6p0 (256 KB, full-dim) | 0.828 | 0.653 |

At 19k pages, ColEmbed's largest FDE budget — 256 KB/page (131072-dim FDE, >10× MUVERA's
recommended ~1k–10k for 128-d ColBERT), 8× the 32 KB config and larger than the binary/PCA
recipes it is meant to replace — still returns 0.10: bigger budgets buy a little at 2k and
nothing at 19k. **Scope of this control:** it proves no rescue along the **reps/ksim**
capacity axis. It does *not* test the **dproj** axis that mechanism (ii) below identifies as
ColEmbed's actual killer — ColEmbed's per-token projection was capped at dproj=64; native
4096-d FDE (dproj=0) is ~8 MB/page and impractical, so was not run. The honest claim is: FDE
collapse for high-token-dim encoders is **structural** (no reps/ksim budget rescues it, and
the dproj that would preserve the signal is unaffordable within a deployable byte budget),
**not** merely under-provisioned reps/ksim.

**Mechanism (two compounding causes).** (i) *Fixed-capacity candidate saturation*: FDE bins
every token into one of 2^ksim buckets; as the corpus grows, more distractors accumulate in
the same buckets, the FDE-only ranking degrades, and once the gold page falls outside the
rescore window (top-k) exact rescore cannot recover it — visible as the rescore ceiling
collapsing with scale. (ii) *Token-dimension dependence*: FDE random-projects each token to
`dproj` dims per bucket; ColEmbed discards 4096→32/64 (massive per-token loss), ColNomic's
`dproj=0` keeps all native 128 dims. The high-dim encoder loses far more signal per bucket,
so its FDE-only candidate set is already poisoned at 2k pages (0.078) while ColNomic's
survives to 19k (0.485). **Fair framing:** none of this indicts MUVERA in its ANN-at-scale
regime. The verdict splits by encoder: **FDE-only and shallow-rescore collapse** for both,
but **FDE→deep-rescore (rs100) rescues native-128-d ColNomic to 99.6% of full even at 150k**
— so on 128-d tokens FDE is a viable candidate generator at the cost of 100 exact rescores,
whereas for 4096-d ColEmbed the per-token projection loss poisons candidates beyond rescue's
reach. FDE-only exact scan is the wrong tool on ≤150k visual pages; FDE-as-candidate-plus-
deep-rescore is not, for low-token-dim encoders.

---

## 5. RQ4 — the 3-D production picture and the domain flip

At the production scale (ViDoRe 19k, deep ladder), the three deployment archetypes:

| pipeline | nDCG@10 | latency profile |
|---|---|---|
| dense single-vector (Qwen3-VL image) | 0.6451 | 1 dot/pair, ms |
| **dense + Qwen3-VL-Reranker (d20)** | **0.7045** | ~7.1 s/query (356 ms/pair × 20, measured) |
| ColEmbed full MaxSim | 0.7034 | ms (10.6 ms GPU / 2.8 s CPU) |
| ColEmbed binary (8×) | 0.6975 | ms (29 ms GPU) |
| ColNomic full MaxSim | 0.6619 | ms (1.5 ms GPU) |

**When is late interaction still worth it?** On generic ViDoRe, a **dense bi-encoder +
cross-encoder reranker (0.7045) matches full ColEmbed (0.7034)** — the 0.0011 gap is a
statistical **tie** on the 92-query ladder (≈20–30× below the MDE ≈ 2–3 pt there, §9), not an
"edge" — and **clearly beats ColNomic** (0.7045 vs 0.6619, 0.043 > MDE). But it pays ~7.1
s/query (a measured 356-ms cross-encoder forward per candidate × depth 20). Single-stage late
interaction reaches the same quality band in **milliseconds** and, once compressed, at a
fraction of the memory. Compressed late interaction stays above dense single-vector down to
deep ratios: ColEmbed binary (0.6975 @8×) and even its 62× PCA→PQ (0.680) sit well above
dense-alone (0.6451). **The break-even against dense-alone is past 60×; the break-even
against dense+reranker is a latency/quality trade, not a quality ceiling** — single-stage LI
reaches the reranker's quality band with a full scan in milliseconds (the reranker pays a
fixed ~7.1 s of cross-encoder forwards per query), i.e. **two-to-three orders of magnitude
faster** at 19k pages — ~670× for ColEmbed's 10.6 ms full scan, ~4700× for ColNomic's 1.5 ms.

**Domain flip.** On the SÚJB legal corpus the ordering inverts: **ColNomic single-stage
(0.866) > ColEmbed (0.848) > dense+reranker (0.824)**. The reranker's generic +7.5pt lift
(§ SÚJB report) cannot overtake a strong in-domain late-interaction base. The production
lesson: on a specialised monolingual corpus, a single-stage Apache late-interaction model in
milliseconds beats a two-stage reranked pipeline in seconds — the opposite of the ViDoRe
verdict. Retrieval-stack choice is domain-dependent; benchmark on your corpus.

---

## 6. The compression basis is encoder-intrinsic and corpus-invariant (novel)

RQ5a asked whether the unsupervised fit (PCA basis, PQ codebooks) transfers across scale
and domain. It does, completely: **the compression basis is an intrinsic, corpus-invariant
property of a given encoder checkpoint — fit-free per checkpoint, so ship it with the
checkpoint.** We further find *preliminary* evidence (line c) that the basis transfers
between **sibling fine-tunes of a shared backbone** — but that leg is **n=2 models, both
Qwen2.5-VL LoRA fine-tunes, one basis type**, so "compression basis is a *backbone-family*
property" remains a **hypothesis**, not an established result (ColEmbed, a different 4096-d
backbone, cannot be cross-model tested against them and was not). Three lines of evidence,
with decreasing scope of generality.

**(a) Cross-fit matrix (3 corpora × 2 models).** Fit the PCA/PQ basis on corpus X, evaluate
on corpus Y. Foreign fits cost essentially nothing:

Δ nDCG@10 of a **foreign-corpus basis vs the in-domain (native) fit**, representative PCA
method per model:

| eval corpus → | SÚJB (1010 q) | ViDoRe-19k (92 q) | MMDocIR (1658 q) |
|---|---|---|---|
| **ColEmbed PCA-256** native fit | **0.839** | **0.685** | **0.702** |
| — basis fit on SÚJB | — | −0.0 | −0.7 |
| — basis fit on ViDoRe-19k | −0.7 | — | −0.4 |
| — basis fit on MMDocIR | −0.2 | **+0.7** | — |
| **ColNomic PCA-64** native fit | **0.854** | **0.651** | **0.661** |
| — basis fit on SÚJB | — | −0.4 | −0.4 |
| — basis fit on ViDoRe-19k | −0.4 | — | −0.0 |
| — basis fit on MMDocIR | −0.3 | −0.1 | — |

(Fit-free methods — full and binary — score *identically* across all three fit origins, a
sanity check that the harness applies the right basis and that only PCA/PQ carry a fit.)
Across every off-diagonal cell the foreign-fit penalty is **−0.2 to −0.7 pt** — within
seed noise of the native fit, for both the 4096-d and native-128-d encoders, across a Czech
legal / English multi-domain / document-IR spread. A SÚJB-fit basis deployed on ViDoRe, or
a 500-page-fit basis deployed at 19k, is indistinguishable from fitting in-domain. (Scope:
all three are **page-render document corpora**; a non-document domain — where the encoder's
output subspace could differ more — is untested, so "corpus-invariant" is established within
the document-render regime the models are used in.)

**(b) Fit-sample-size saturation.** The PCA/PQ fit needs almost no data. Refitting the
ColEmbed SÚJB basis on 150k / 10k / **1 000** doc-side patches (ColEmbed emits 773
tokens/page, so 1000 patches ≈ **1.3 pages**):

| fit sample (doc-side patches) | 150 000 (default) | 10 000 | **1 000 (≈ 1.3 pages)** |
|---|---|---|---|
| ColEmbed PCA-256, SÚJB nDCG@10 | 0.8387 | 0.8386 | 0.8386 |

**~1.3–2 pages is enough** — the basis is nailed down by a page or two of the encoder's
output distribution, because it is the *encoder's* output subspace being estimated, not the
corpus's content.

**(c) Cross-model transfer between sibling fine-tunes.** ColNomic and ColQwen2.5 are both
Qwen2.5-VL fine-tunes. Fit the basis on one, apply to the *other*:

| eval model | native fit | sibling's fit | Δ |
|---|---|---|---|
| ColNomic, pca64 | 0.8540 | 0.8502 (ColQwen basis) | **−0.4** |
| ColNomic, PCA64→PQ32 | 0.8556 | 0.8519 | −0.4 |
| ColQwen, pca64 | 0.7367 | 0.7260 (ColNomic basis) | **−1.1** |
| ColQwen, PCA64→PQ32 | 0.7358 | 0.7198 | −1.6 |

The basis transfers **across these two models** with only −0.4/−1.1 pt loss. Strikingly,
the ColNomic sibling-basis loss (−0.4 pt) is **as clean as, or cleaner than, several of the
foreign-*corpus* fits in (a)** (which reach −0.7 pt) — cross-model transfer is no worse than
cross-corpus transfer here. The natural reading is that the PCA subspace and PQ codebook
geometry are inherited from the shared Qwen2.5-VL backbone rather than learned per-fine-tune.
**Scope caveat:** this is **n=2 sibling fine-tunes of one backbone family and one basis type**
— suggestive, not conclusive; a third Qwen2.5-VL fine-tune, or a genuinely different backbone
(e.g. a PaliGemma ColPali), is needed to promote "sibling transfer" to a *backbone-family*
law. What falsifies it: sibling-basis transfer costing >2 pt, or a foreign-corpus fit costing
>1 pt. **Recommendation:** publish the compression basis as a **per-checkpoint** artifact —
justified outright by the corpus-invariance (a) and ~1.3–2-page fit (b), which already make
it fit-free and calibration-free for any new corpus/domain/scale of *that* checkpoint;
cross-checkpoint reuse within a backbone family is a bonus that the n=2 evidence supports but
does not yet prove.

---

## 7. Micro-findings (foregrounded — each a deployable rule)

- **Uncentered PCA; centering is the trap.** Patch vectors are highly anisotropic — a shared
  mean direction carries signal. Centered PCA subtracts it (−0.06 to −0.10 nDCG@10);
  uncentered PCA-128 retains 97.9% at 32×. Query∪doc union-fit ≈ centered → modality
  mismatch is *not* the cause; keeping the mean subspace is.
- **PQ decode+renormalize is mandatory.** Raw ADC on PQ reconstructions collapses (pq256
  0.341); one L2-renorm on decode restores 0.841. MaxSim punishes the norm bias of raw PQ
  centroids; reconstruct-then-dot is exact ADC.
- **PQ *on PCA-reduced* dims beats raw PQ; OPQ then adds nothing.** Quantising 256
  decorrelated PCA dims beats quantising 4096 correlated ones by +0.02 to +0.05 (gap grows
  as bytes shrink). Uncentered PCA already decorrelates optimally, so OPQ's learned rotation
  is redundant — skip its cost. (The OPQ-adds-nothing result is carried from the prior SÚJB
  dim-reduction study, the earlier dimension-reduction study (not part of this release); R1's grid has **no OPQ rows**, so this
  bullet is a cited prior finding, not re-measured here.)
- **Token pooling is free and scale-stable.** pool-33% *matches* full at 3× fewer patches;
  pool50 tracks full within noise at every ladder point — ColEmbed ≥ full at all 5 points,
  ColNomic within ≤0.7 pt (slightly below at ≤8k, above at ≥19k). Its scale trend is **not
  robust**: the pooled interaction slope is negative (−0.0016/doubling) but goes n.s. once
  the *query* is the unit of inference (t-test p=0.13, Wilcoxon p=0.36, sign test p=0.76;
  §2). The deployable claim is scale-**invariance**, not "improves with scale."
- **Flat pooling ≥ 2-level hierarchical pooling at equal bytes — use single-shot.** Pooling
  to 25% of patches in one agglomerative pass (flat `pool25`) beats the 2-level `pool50-50`
  (pool to 50%, then 50% again) at the *same* byte budget: ColNomic 0.8457 vs 0.8376 (−0.8 pt
  for hierarchical), ColEmbed 0.8461 vs 0.8449; at 12.5% patches ColEmbed flat `pool12` 0.8368
  > hierarchical `pool50-25` 0.8287 (−0.8 pt). The second pass re-pools an already-pooled set
  and compounds its error, so the promised hierarchical variant **adds nothing** — flat
  single-shot pooling is the rule.
- **Symmetric (Hamming) binary costs −1.3 pt (ColEmbed) / −2.0 pt (ColNomic) vs asymmetric.**
  Keep the query side fp16 (fp16-query × binary-doc); pack only the doc side. (The −1.3 pt is
  the ColEmbed `binsym` figure from an earlier grid; in the delivered CSV ColNomic `binsym`
  0.8243 vs `bin` 0.8438 = −2.0 pt.)
- **PQ ADC needs a per-token renorm scale (M+2 bytes/token).** The latency ADC path is
  rank-identical to the quality path once the per-token scale is carried — accounted in all
  byte budgets.

---

## 8. Validity

- **LoRA silently inert under transformers 5.x (incidental but material).** transformers
  5.x renamed the Qwen2.5-VL decoder submodule `model`→`language_model`; ColNomic/ColQwen
  LoRA checkpoints (4.49-era key naming) are then silently discarded and PEFT re-initialises
  `lora_B=0` → a **no-op adapter running the un-adapted base**. Symptom: ColNomic scored
  0.31 on SÚJB and 0.19 on ViDoRe (below the base model). Fixed in commit **1acca07**
  (key-remap re-injection + a liveness assertion that makes the zero-`lora_B` failure
  impossible to ship). Post-fix ColNomic full = 0.866 (SÚJB), gold at rank 1 on probes.
  **Upstream is unfixed** (colpali-engine's 0.3.14 patch touches only `custom_text_proj`,
  not the `language_model.layers` LoRA) → **all community ColNomic/ColQwen numbers produced
  on a transformers-5.x stack are suspect**; we file the finding as a validity subsection,
  not a headline. All pre-fix runs were marked `.INVALID` and re-run.
- **int8 substrate check.** All compression is evaluated on int8-cached embeddings. Against
  fp16, on a **120-page subset**, the int8 substrate's MaxSim ranking has Spearman ρ mean
  0.990 (top-10 overlap 0.962, max relevant-rank flip 11) and FDE ρ 0.984 — both **below the
  strict 0.999/0.99 bars**. The common-mode argument makes this benign for the study: *every*
  method (full and compressed) is scored on the same int8 substrate, so the int8 noise is
  common to the minuend and subtrahend of every reported delta and cancels. Quantitatively,
  **seed variance (~0.005–0.01 nDCG@10) dominates int8's ~0.001 absolute shift** (the
  full-vs-PQ parity delta is 0.0008), so the sub-1pt method-vs-method deltas are driven by
  seed noise and common-mode cancellation, **not** by int8. A PCA-substrate follow-up
  (re-fitting on int8 vs fp16) leaves conclusions unchanged. Caveats: the check is on 120
  pages, not the 19k–150k ladder, and binary = sign(int8) is not perfectly common-mode near
  zero-crossings; denser near-ties at scale could lower ρ below the 120-page value. The
  absolute anchor is independently validated by the parity gate below.
- **Parity gate (offline engine vs published online numbers).** SÚJB, 1010 queries: offline
  full MaxSim **0.8482** vs online 0.849±0.002 (Δ 0.0008); offline PCA-256→PQ-64 **0.8393**
  vs the 0.840±0.003 expectation (Δ 0.0007). Both inside the pre-registered ±0.005 band →
  the offline rescoring engine and the int8 substrate are validated. 76 unit tests; MaxSim
  hand-verified vs naïve reference (0.0 diff); FDE validated vs exact Chamfer (ρ=0.92 on
  clustered data); PQ ADC latency path rank-identical to the quality path.

---

## 9. Limitations

- **Ladder power asymmetry.** The deep 92-query ladder (fixed golds, growing distractors)
  gives paired 500→150k trajectories but only ~92 pairs → MDE ≈ 2–3 pt at the large points;
  non-inferiority certification there is weak by construction. The SÚJB anchor (1010 q),
  MMDocIR (1658 q), and the wide tier (2419 q) carry the high-power claims; the ladder
  carries the *trajectory* (via the pooled interaction contrast, which aggregates all 92×7
  cells and is adequately powered).
- **The 92-query ladder is a significantly *easier* subset — level differences vs the wide
  tier are query selection, not corpus hardness.** The ladder builder's gold-budget greedy
  shuffle skips high-gold-count queries, biasing toward low-gold (easier) queries. Within the
  *same* wide-19k run, the 92 ladder queries score higher than the other 2327 (CN 0.662 vs
  0.609, Mann–Whitney one-sided p=0.038; CE 0.702 vs 0.632, p=0.011), and the 92 score
  identically whether measured in the deep-19000 run or the wide-`all` run (CN 0.6616 vs
  0.6615; CE 0.7034 vs 0.7024). So the ~0.66-vs-0.61 deep-vs-wide gap at 19k is **pure query
  selection**, not a "harder/higher-gold-density corpus"; the wide tier is the representative
  absolute trajectory, and the easy selection also produces the 51/92 flat-degradation
  queries behind the pool50 scale-slope fragility (§2). Absolute deep-ladder levels should be
  read as an easy-subset upper bound; all compression *deltas* are unaffected (they agree
  point-for-point with the wide tier).
- **Gold-density dilution.** The fixed-query design pins golds while distractors grow, so
  "corpus scale" and "gold density" co-vary — standard for paired scale designs. Cross-query
  golds act as additional distractors; nested distractor pools on a fixed 19k base isolate
  the scale axis cleanly (a nested pool at 40k contains the 19k pool).
- **Extension-point domain mix.** Beyond 40k the distractors are MMDocIR / govdocs pages, a
  different domain mix than the ViDoRe base; nested pools mitigate but do not eliminate this.
  150k is the max scale (no 1M+ point where MUVERA's ANN regime begins).
- **Latency is implementation-bound.** Single-node torch scorers (fp16 MaxSim / ADC LUT /
  packed-binary Hamming / FDE matvec). The ADC and packed-binary GPU paths are not
  GPU-optimal (PQ ADC 61 ms GPU, binary 29 ms GPU — *slower* than full MaxSim's 10 ms on
  GPU, though binary is 12× *faster* than full on CPU — CE 2819 vs 224 ms, verified). The
  claim is the **relative ordering within a device**. The CPU "binary 12× faster than full"
  result is architecturally robust, but the numbers come from a single torch-CPU-scorer
  config whose **thread count is not recorded in the latency JSONs**, and a pgvector/no-GPU
  deployment runs its own C scan — so the torch-CPU ordering is indicative, not guaranteed to
  transfer verbatim. Absolute ms are not portable.
- **Latency vs corpus scale (second-axis validation).** The §1/§5 timings are for the
  517-page SÚJB index; to check the frontier's second axis actually scales as claimed we
  re-timed the ColNomic key recipes at the **19 000-page** ViDoRe point (same warm,
  index-resident protocol; GPU n_measure=100). Median (p95) ms/query:

  | ColNomic recipe | GPU 517 | **GPU 19k** | CPU 517 | CPU 19k (proj.) |
  |---|---|---|---|---|
  | full MaxSim | 1.47 (2.03) | **47.6 (56.9)** | 187 (224) | ~6 900 |
  | pool50 (2×) | 0.65 (0.89) | **22.7 (27.2)** | 93 (104) | ~3 400 |
  | binary (8×) | 11.3 (11.5) | **588 (591)** | 37 (46) | ~1 400 |

  Exact scan is ~linear in pages, but the per-method constants — the paper's point — do not
  extrapolate for free. **full and pool50 scale ~linearly on GPU** (32× and 35× more latency
  for 37× more pages; pool50 stays ~2× faster than full at both scales, scoring half the
  tokens). **Binary's un-optimized packed-Hamming GPU kernel scales *super*-linearly** (52×
  for 37× pages): its GPU penalty *widens* with corpus size — ~8× slower than full at 517
  pages, **~12× slower (588 vs 48 ms) at 19k** — so the binary-GPU disadvantage is a *growing*
  implementation artifact, not a fixed offset (a concrete reason to fix the kernel or deploy
  binary on CPU). p95 tracks the median tightly (GPU p95/median ≈ 1.0–1.2), so medians are not
  masking a tail. The CPU 19k column is a **linear projection** from the measured 517-page CPU
  times (direct CPU timing over 19k pages was not completed — the naive single-node CPU scan
  is itself seconds/query, which *is* the CPU-at-scale limitation): full ≈ 6.9 s, pool50 ≈ 3.4
  s, binary ≈ 1.4 s — so on CPU the ordering **inverts** (binary the packed-Hamming winner,
  full the slowest), the crossover that makes binary/PCA the no-GPU deployment choice. This is
  one validation point plus a linear model, not a full latency-vs-N curve.
- **SÚJB queries are synthetic** (single-gold, LLM-generated); the ViDoRe ladder is EN-only.

---

## 10. Artifacts & reproduction

Code: `src/bench/mvcomp/` — `transforms.py` (PCA / PQ / pooling / binary reducers),
`fde.py` (MUVERA FDE + rescore), `offline.py` (offline rescoring engine), `latency.py`
(method-native scorers), `knee.py` (`noninferiority`, `scale_interaction`, `mde_paired`,
`per_query_ndcg`, `fisher_knee`, `kneedle`). Adapters: `src/bench/adapters/colnomic.py`
(LoRA re-injection + liveness guard, §8), `nemotron_colembed.py`, `colqwen.py`.

Pipeline scripts (`scripts/`): `r1_build_ladder.py` (nested seeded distractor pools),
`r1_distractors.py` (govdocs1 fetch/render), `r1_embed_corpus.py` (model embedding passes +
distractors), `r1_fit.py` (PCA/PQ codebook fits), `r1_grid.py` (per-model×point compression
grid), `r1_ext_point.py` (40k/75k/150k extension points), `r1_dense_ladder.py` +
`r1_rerank_ladder.py` (RQ4 baselines), `r1_latency.py` (GPU+CPU harness), `r1_int8_check.py`
(§8 substrate check), `r1_parity_check.py` (§8 gate), `r1_crossfit.sh` (§6 cross-fit matrix
+ sample-size ablation), `r1_frontier.py` (collect → `runs/r1_frontier.csv` + significance
columns + frontier/knee PDFs).

Data on kajman (`/data/prusek/compression-bench`): master ledger `runs/r1_frontier.csv`
(1389 rows; carries `fit_tag` + `tag_suffix` columns so every cross-fit / sample-size /
cross-model variant is machine-selectable and the report's "native fit" cells — `tag_suffix`
empty — never collapse to a mean); `runs/r1_latency/*.json` (GPU/CPU latency records at
517-page SÚJB **and** the 19k ViDoRe ladder point, §9); `runs/r1_int8_check.json`;
per-run dirs `runs/*_r1_*` (each: `run.parquet`, `qrels.json`, `meta.json`); int8
multi-vector caches `data/index/<dataset>/<model>/image/mv_*`; fits under
`data/index/_r1_fits/<fit_tag>/{pca.npz,pqpca<K>_m<M>.npz}`.

Reproduce each table: **§1/§2/§3** — `r1_frontier.csv` (filter model/dataset/point/method;
significance from the `noninferior`/`sig_below_full` columns). **§2 interaction** — the
`scale_interaction` snippet over the deep-ladder run dirs (per_query_ndcg on `run.parquet`,
same 92 queries at 500…150k). **§4 FDE** — `fde-*` rows in the ledger. **§5 RQ4** —
`dense`/`dense_rerank` rows + `r1_rerank_ladder.py`. **§6** — `r1_crossfit.sh` outputs (run
dirs with `ft-{vid19k,mmdocir,vid500}` / `fs{1000,10000}` / `xfit-{cn,cq}`
tag-suffixes, selectable in the CSV via the `tag_suffix` column).
**§8** — `r1_int8_check.py`, `r1_parity_check.py`.
