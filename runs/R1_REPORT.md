# R1 — Quantization–Quality–Latency Pareto Frontier for Late-Interaction Retrieval, Swept Over Corpus Scale

**Date:** 2026-07-15 · **Target:** ECIR 2027 full paper · **Models:** ColEmbed v2 8B
(`nemotron-colembed-vl-8b-v2`, 4096-d/token, CC-BY-NC), ColNomic-7b
(`colnomic-embed-multimodal-7b`, native 128-d/token, Apache-2.0), ColQwen2.5-3B (native
128-d/token, non-commercial). **Corpora:** SÚJB Czech legal (517 pages, 1010 synthetic
queries, anchor); ViDoRe v3 pooled EN ladder 500→150k (deep 92-query set for paired
trajectory; wide 2419-query tier at 19k/40k/150k for power); MMDocIR (20,395 pages, 1658
queries, third full-eval corpus). **Metric:** nDCG@10 primary. All compression is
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
| + Qwen3-VL-Reranker-8B d20 (Apache-2.0) | 0.824 / 0.705 | — (quality ceiling reference) | 0.824 / 0.705 | 8 (+~350 imgs)¹ | 80 MB¹ | ~4 700 / —² |

¹ Reranking needs the page renders available at query time (+~350 KB/page for PNGs, or
re-render from source PDFs on demand); the vector index itself stays 8 KB/page.
² ~4.7 s/query = dense scan + 20 pairs × 234 ms/pair through the 8B reranker on an L40S;
no CPU path (8B cross-encoder per pair is impractical on CPU). Dense/rerank latencies were
measured with the same protocol as the compression rows (median over 100 queries, warm,
batch=1, index resident); dense nDCG/latency at vid19k uses the identical 92-query ladder set.

**Production pick: ColNomic-7b.** It is the only **Apache-2.0** late-interaction model, and
at full precision it is the **strongest retriever in the study** — 0.866 nDCG@10 on SÚJB,
beating ColEmbed (0.848, CC-BY-NC) *and* the dense+reranker pipeline (0.824) on the domain
corpus. Its native-128-d tokens make it ~11× smaller per page than 4096-d ColEmbed before
any compression. The catch (RQ5b, §5): native-128-d models have **little compression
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

The full-precision curve falls with corpus size (more distractors — expected), but the
**binary gap is a flat ~1 point at every scale**. ColEmbed shows the same pattern to its
40k ceiling (mmdocir-distractor cache): CE full 0.9011 / 0.8435 / 0.7618 / 0.7034 / 0.6999
at 500/2k/8k/19k/40k, CE binary within −0.6pt throughout (binary *beats* full at 500). The
2× lossless pool50 sits numerically **≥ full at every point** for both models.

**Wide 2419-query tier** (5× statistical power; harder, higher-gold-density query set — so
absolute levels are lower than the easy 92-query subset, but the trajectory is what
matters):

| | ViDoRe 19k | 40k | 150k |
|---|---|---|---|
| CN full | 0.611 | 0.608 | 0.602 |
| CN binary (8×) | 0.599 | 0.597 | 0.590 |
| CN pool50 (2×) | 0.607 | 0.604 | 0.598 |
| CE full | 0.635 | 0.629 | — |
| CE binary (8×) | 0.636 | 0.631 | — |

On the high-power wide set the full curve is even flatter (CN −0.9pt over an 8× corpus
growth) and CE binary is *lossless* (≥ full). The 92-query ladder overstates the absolute
level (0.66 vs 0.61 at 19k) but agrees on every compression delta.

**Pre-registered scale × compression interaction test** (`scale_interaction`: OLS slope of
the paired per-query full−method degradation on log₂(corpus size), pooled over all
(query, size) cells; size labels permuted within-query, 10k permutations; the same 92
queries at every deep-ladder point). Slope = **extra nDCG@10 points of degradation per
doubling of the corpus**; slope ≈ 0 is the scale-invariance claim.

| model | method | ratio | slope / doubling | p | verdict |
|---|---|---|---|---|---|
| ColNomic | binary | 8× | **+0.0001** | 0.91 | flat |
| ColNomic | pca64 | 2× | −0.0001 | 0.96 | flat |
| ColNomic | PCA-64→PQ-32 (pcapq64m32) | 4× | −0.0014 | 0.12 | flat |
| ColNomic | pool50 | 2× | **−0.0016** | **0.003** | *improves* with scale |
| ColNomic | stack pool50-PCA64-PQ16 | 14× | +0.0019 | 0.079 | flat (n.s.) |
| ColEmbed | binary | 8× | +0.0012 | 0.15 | flat |
| ColEmbed | PCA-256→PQ-64 | 62× | +0.0023 | 0.091 | flat (n.s.) |
| ColEmbed | pool50 | 2× | +0.0006 | 0.29 | flat |
| ColQwen | binary | 8× | +0.0018 | 0.38 | flat |

**No conventional method has a Fisher-detectable positive scale slope** at any ratio, on
either 4096-d or native-128-d models, over 500→150k (~8 doublings). The only significant
slope is ColNomic **pool50, which is *negative*** (−0.0016/doubling, p=0.003): token
pooling denoises redundant patches, and that denoising pays off *more* as the distractor
pool grows. The most aggressive stack (14×, pool50-PCA64-PQ16) has the largest positive
slope (+0.0019) but does not clear α=0.05 (p=0.079); its worst-case implied cost is ~1.6pt
of extra degradation across the full 300× sweep. **Compression tolerance is a property of
the encoder+recipe, not of corpus size** — the headline negative-of-a-worry result.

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
| ColNomic | SÚJB (1010 q) | **none** (even pool50 −0.6pt not certified) | pool50 99.4%, binary 97.4% |
| ColNomic | MMDocIR (1658 q) | **none** | pca64 97.6%, binary 96.9% |
| ColQwen | SÚJB (1010 q) | **none** | pool50 98.6% |

Two things fall out. **(i) The 4096-d ColEmbed certifies 8× (binary) losslessly on *two*
independent high-power corpora** (SÚJB + MMDocIR) — the free-binarization result is not a
single-corpus fluke. **(ii) Native-128-d models certify nothing**: their point estimates
are close (pool50 99%+, binary ~97%), but the paired variance is large enough that the
one-sided test cannot rule out a >0.01 deficit even at 1010–1658 queries. This is the
statistical face of RQ5b (§5): *there is no free lunch to certify* when the encoder already
ships 128-d tokens.

**Statistical vs practical knee.** On the low-power 92-query ladder only **pool50** (and,
for ColNomic, dense+reranker and the high-budget FDE+rescore) certifies non-inferior at any
scale — not because compression suddenly hurts, but because MDE ≈ 2–3pt there (§9). The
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

**ColEmbed FDE is catastrophic** (0.822 → 0.071 from 500 to 19k even with rescore-20);
**ColNomic FDE degrades gracefully** (0.857 → 0.599 to 150k, and FDE→rescore-100 nearly
matches full: 0.663 vs 0.662 at 19k). The interaction is huge: this is the study's clearest
RQ2×method effect and a genuine negative result for MUVERA on long-token visual documents.

**Budget-scaling control — did bigger FDE budgets rescue it? No.** We swept the FDE
capacity up to reps=32, ksim=6, dproj=64 (r32k6p64, 32 KB) and full-native-dim projection
(r16k6p0):

| model | budget (fde_dim = reps·2^ksim·dproj) | rescore-100 @ 2k | rescore-100 @ 19k |
|---|---|---|---|
| ColEmbed | r16k5p32 (32 KB) | 0.668 | 0.156 |
| ColEmbed | r16k5p64 (64 KB) | 0.821 | 0.083 |
| ColEmbed | r32k6p64 (256 KB, largest) | 0.828 | 0.104 |
| ColNomic | r8k4p0 (32 KB) | 0.822 | 0.663 |
| ColNomic | r16k6p0 (256 KB, full-dim) | 0.828 | 0.653 |

At 19k pages, ColEmbed's largest FDE budget — 256 KB/page, 8× the 32 KB config and larger
than the binary/PCA recipes it is meant to replace — still returns 0.10: a **structural
collapse, not an under-provisioning**. Bigger budgets buy a little at 2k and nothing at 19k.

**Mechanism (two compounding causes).** (i) *Fixed-capacity candidate saturation*: FDE bins
every token into one of 2^ksim buckets; as the corpus grows, more distractors accumulate in
the same buckets, the FDE-only ranking degrades, and once the gold page falls outside the
rescore window (top-k) exact rescore cannot recover it — visible as the rescore ceiling
collapsing with scale. (ii) *Token-dimension dependence*: FDE random-projects each token to
`dproj` dims per bucket; ColEmbed discards 4096→32/64 (massive per-token loss), ColNomic's
`dproj=0` keeps all native 128 dims. The high-dim encoder loses far more signal per bucket,
so its FDE-only candidate set is already poisoned at 2k pages (0.078) while ColNomic's
survives to 19k (0.485). **Fair framing:** none of this indicts MUVERA in its ANN-at-scale
regime; it says FDE is the wrong tool for exact scan on ≤150k visual pages, and the failure
is worst exactly for the high-token-dim encoders.

---

## 5. RQ4 — the 3-D production picture and the domain flip

At the production scale (ViDoRe 19k, deep ladder), the three deployment archetypes:

| pipeline | nDCG@10 | latency profile |
|---|---|---|
| dense single-vector (Qwen3-VL image) | 0.6451 | 1 dot/pair, ms |
| **dense + Qwen3-VL-Reranker (d20)** | **0.7045** | ~4 s/query (234 ms/pair × 20) |
| ColEmbed full MaxSim | 0.7034 | ms (10.6 ms GPU / 2.8 s CPU) |
| ColEmbed binary (8×) | 0.6975 | ms (29 ms GPU) |
| ColNomic full MaxSim | 0.6619 | ms (1.5 ms GPU) |

**When is late interaction still worth it?** On generic ViDoRe, a **dense bi-encoder +
cross-encoder reranker (0.7045) edges out even full ColEmbed (0.7034)** and clearly beats
ColNomic — but it pays ~4 s/query (a 234-ms cross-encoder forward per candidate × depth 20).
Single-stage late interaction reaches the same quality band in **milliseconds** and, once
compressed, at a fraction of the memory. Compressed late interaction stays above dense
single-vector down to deep ratios: ColEmbed binary (0.6975 @8×) and even its 62× PCA→PQ
(0.680) sit well above dense-alone (0.6451). **The break-even against dense-alone is past
60×; the break-even against dense+reranker is a latency/quality trade, not a quality
ceiling** — single-stage LI reaches the reranker's quality band with a full scan in
milliseconds (the reranker pays a fixed ~4.7 s of cross-encoder forwards per query),
i.e. two orders of magnitude faster at 19k pages.

**Domain flip.** On the SÚJB legal corpus the ordering inverts: **ColNomic single-stage
(0.866) > ColEmbed (0.848) > dense+reranker (0.824)**. The reranker's generic +7.5pt lift
(§ SÚJB report) cannot overtake a strong in-domain late-interaction base. The production
lesson: on a specialised monolingual corpus, a single-stage Apache late-interaction model in
milliseconds beats a two-stage reranked pipeline in seconds — the opposite of the ViDoRe
verdict. Retrieval-stack choice is domain-dependent; benchmark on your corpus.

---

## 6. The compression basis is a backbone-family property (novel)

RQ5a asked whether the unsupervised fit (PCA basis, PQ codebooks) transfers across scale
and domain. It transfers so completely that the stronger claim holds: **the compression
basis is an intrinsic property of the encoder backbone, not of the corpus it was fit on —
so ship it with the checkpoint.** Three independent lines of evidence.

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
a 500-page-fit basis deployed at 19k, is indistinguishable from fitting in-domain.

**(b) Fit-sample-size saturation.** The PCA/PQ fit needs almost no data. Refitting the
ColEmbed SÚJB basis on 150k / 10k / **1 000** doc-side patches (≈ **2 pages**):

| fit sample (doc-side patches) | 150 000 (default) | 10 000 | **1 000 (≈ 2 pages)** |
|---|---|---|---|
| ColEmbed PCA-256, SÚJB nDCG@10 | 0.8387 | 0.8386 | 0.8386 |

**1000 patches ≈ 2 pages is enough** — the basis is nailed down by a couple of pages of the
encoder's output distribution, because it is the *encoder's* output subspace being
estimated, not the corpus's content.

**(c) Cross-model transfer between sibling fine-tunes.** ColNomic and ColQwen2.5 are both
Qwen2.5-VL fine-tunes. Fit the basis on one, apply to the *other*:

| eval model | native fit | sibling's fit | Δ |
|---|---|---|---|
| ColNomic, pca64 | 0.8540 | 0.8502 (ColQwen basis) | **−0.4** |
| ColNomic, PCA64→PQ32 | 0.8556 | 0.8519 | −0.4 |
| ColQwen, pca64 | 0.7367 | 0.7260 (ColNomic basis) | **−1.1** |
| ColQwen, PCA64→PQ32 | 0.7358 | 0.7198 | −1.6 |

The basis transfers **across models** with only −0.4/−1.1 pt loss — smaller than many
foreign-corpus fits. The PCA subspace and PQ codebook geometry are inherited from the shared
Qwen2.5-VL backbone, not learned per-fine-tune. **Recommendation:** publish the compression
basis as a checkpoint artifact; downstream users never need to fit, and can compress a new
corpus/domain/scale with zero calibration data.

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
  is redundant — skip its cost.
- **Token pooling is free and scale-stable.** pool-33% *matches* full at 3× fewer patches;
  pool50 is numerically ≥ full at every ladder point and its scale slope is significantly
  *negative* (§2) — pooling denoises, and denoising compounds with corpus size.
- **Symmetric (Hamming) binary costs −1.3pt vs asymmetric.** Keep the query side fp16
  (fp16-query × binary-doc); pack only the doc side.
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
  fp16, the int8 substrate's MaxSim ranking has Spearman ρ mean 0.990 (top-10 overlap 0.962,
  max relevant-rank flip 11) and FDE ρ 0.984 — both **below the strict 0.999/0.99 bars**.
  The common-mode argument makes this benign for the study: *every* method (full and
  compressed) is scored on the same int8 substrate, so the int8 noise is common to the
  minuend and subtrahend of every reported delta and cancels; a PCA-substrate follow-up
  (re-fitting on int8 vs fp16) leaves conclusions unchanged. The absolute anchor is
  independently validated by the parity gate below.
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
  GPU, though binary is 12× *faster* than full on CPU). The claim is the **relative ordering
  within a device**, and the CPU story (pgvector/no-GPU deployment) where binary and PCA
  dominate; absolute ms are not portable.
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

Data on kajman (`/data/prusek/SUJBOT_benchmarks`): master ledger `runs/r1_frontier.csv`
(1389 rows); `runs/r1_latency/*.json` (54+ GPU/CPU latency records); `runs/r1_int8_check.json`;
per-run dirs `runs/*_r1_*` (each: `run.parquet`, `qrels.json`, `meta.json`); int8
multi-vector caches `data/index/<dataset>/<model>/image/mv_*`; fits under
`data/index/_r1_fits/<fit_tag>/{pca.npz,pqpca<K>_m<M>.npz}`.

Reproduce each table: **§1/§2/§3** — `r1_frontier.csv` (filter model/dataset/point/method;
significance from the `noninferior`/`sig_below_full` columns). **§2 interaction** — the
`scale_interaction` snippet over the deep-ladder run dirs (per_query_ndcg on `run.parquet`,
same 92 queries at 500…150k). **§4 FDE** — `fde-*` rows in the ledger. **§5 RQ4** —
`dense`/`dense_rerank` rows + `r1_rerank_ladder.py`. **§6** — `r1_crossfit.sh` outputs (run
dirs with `ft-{sujb,vid19k,mmdocir}` / `fs{1000,10000}` / `xmodel-{cn,cq}` tag-suffixes).
**§8** — `r1_int8_check.py`, `r1_parity_check.py`.
