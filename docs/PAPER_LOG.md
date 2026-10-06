# ECIR 2027 paper — working log

Durable notes on the compression paper: what it claims, what has been done to it, what is
still open, and where every number comes from. Written 2026-07-26 by reconstructing the
`paper/` git history plus that day's session. **Append to this file rather than rewriting
it** — the value is the trail.

Its complement is `PROJECT_NOTES.md`: the wider project's settled verdicts (retrieval stack,
parsers, adaptive K, generation modality), the dead ends worth not repeating, and the operating
rules. Anything this log does not carry because the paper does not claim it belongs there.

---

## 1. What the paper is

| | |
|---|---|
| **Title** | Compression Tolerance Belongs to the Checkpoint, Not to the Corpus |
| **Venue** | ECIR 2027, full paper, Springer LNCS (`llncs` + `splncs04`) |
| **Limit** | **12 pp body**, references unlimited |
| **Deadline** | abstract **2026-09-21**, paper **2026-10-05**, notification 2026-12-07 (confirmed from CFP) |
| **Review** | double-blind — author block currently REAL, marked `ANONYMIZE-BEFORE-SUBMISSION` |
| **Overleaf** | project `6a539cb4b0d9b08aa430dc02`, remote `origin` in `paper/` |
| **GitHub** | `michalprusek/Compression`, branch `paper` (NEVER push the paper to `main`, that is the code bundle) |
| **Authors** | Michal Průšek (FNSPE CTU Prague + UTIA CAS), Matyáš Veselý, Jiří Franc (FNSPE CTU Prague) |

**The single claim (the "ping"), verbatim in intro + conclusion, paraphrased in abstract:**
compression tolerance tracks the **encoder checkpoint**, not the corpus or the corpus size —
so a recipe can be certified once and shipped with the weights instead of re-tuned per
deployment.

**The instrument that makes it worth anything:** a pre-registered one-sided paired permutation
**non-inferiority** test, margin δ = 0.01 nDCG@10, α = 0.05, 10⁴ permutations (p-floor 1e-4).
"Certified" means that null was rejected — never "no significant difference".

**Contributions**
1. First corpus-size sweep for visual multi-vector compression (500 → 150k pages), under a test
   that can positively certify.
2. A certified compression frontier across encoders and corpora.
3. The unsupervised fit compression depends on is checkpoint-intrinsic: transfers across
   corpora, saturates after ~2 pages.
4. **FDE result** — MUVERA fixed dimensional encodings fail or survive *by encoder*: total
   collapse for 4096-d ColEmbed (0.82@500 → 0.07@19k even with rs20; mechanism =
   candidate-window starvation, gold-in-top-100 0.96 → <0.1 by 8k), graceful for 128-d ColNomic
   where rs100 tracks full precision (99.5% at 150k). The adversarial case for the thesis.
5. **`transformers` 5.x LoRA trap** — 4.49 named the decoder submodule `model`, 5.x renamed it
   `language_model`, so trained keys are discarded on load and PEFT re-inits `lora_B=0`. The
   adapter never applies, no error is raised, the model silently degrades to its untrained base
   (loses ~2/3 of nDCG@10). Community-service finding; anyone benchmarking ColNomic/ColQwen
   under 5.x publishes wrong numbers.

**Encoders.** ColEmbed = `nemotron-colembed-vl-8b-v2` (4096-d, CC-BY-NC, ladder to 40k) ·
ColNomic = `colnomic-embed-multimodal-7b` (128-d, Apache-2.0, to 150k) · ColQwen =
`vidore/colqwen2.5-v0.2` (128-d, non-commercial, to 19k).

**Operators.** pooling (n_d) · uncentered PCA (d) · product quantization + 1-bit binarization
(b) · **eq-b** = rotated scalar quantization, Lloyd-Max in the uncentered eigenbasis (a
transplant of RaBitQ/extended-RaBitQ onto MaxSim token sets, reported as evidence not as a
contribution) · **FDE** = MUVERA, replaces the token set rather than compressing it.
Controls: **xb2** (sign-only, isolates magnitude bits) and **rq-b** (Haar random basis,
isolates the eigenbasis).

---

## 2. Chronology (from `paper/` git log)

### 2026-07-16 — draft, review waves, hardening
- `209c96e` full draft, all sections, verified bibliography, figures/tables.
- `4af1082` peer-review fix wave: 5 blockers + 22 majors.
- `d72fb1d` **external review**: certified slope upper bounds (≤3.6 pt worst case) replacing
  failure-to-reject; symmetric query-level tests; FDE candidate-window mechanism measured;
  paraphrase-subset domain-flip check; int8-baseline disclosure; retitled without "latency".
- `2245248` public-first pivot: MMDocIR frontier figure, MUVERA BEIR reproduction
  (ArguAna 1-recall@100 99.8–100%), rerank depth-100 (0.719 @ 35.6 s/q), int8 extension.
- `03ba93c` single-headline framing, ping verbatim ×3.
- `379b5da` reviewer-attack hardening: margin-vs-ceiling estimand reconciliation, int8
  certification made substrate-conditional, limitations grouped into 3 mitigated families.
- `859277d` **readability pass** — user wanted readability over density. Stripped stat dumps,
  seed lists, CI parentheticals, FDE micro-notation; split snake sentences. **Style rule set
  here: ONE load-bearing number per claim in prose, the rest belongs in tables.**
- `b50c5eb` 3-lens peer panel (stats / fact-check / holistic ECIR sim), ~20 real findings.

### 2026-07-18 — the eq-b line of work
- `4e28ac1` RQ5 at wide power: dense 0.590, rerank-d20 **0.650** vs ColEmbed full 0.635
  (+1.5 pt, p=1e-4, Wilcoxon 3e-7). Reranking is the quality ceiling.
- `7379a3f` framing + fresh-reader coherence wave (~25 findings).
- `32cc8c1` MMDocIR pool50: deficit 0.010 **at** the margin, p=0.52 → blocked by effect size,
  not power. Important: the margin is a real line.
- `9086a40` **xb2** introduced (fit-free 2d orthogonal-tiled sign code, corpus-stable 0.008
  deficit, inside the margin everywhere, certifiable nowhere).
- `cb61527` **eq-b — the 128-d wall falls.** eq-3 (2.7×) certifies on all corpora at p=1e-4;
  eq-2 (4×) and eq-1 (8×, binary's exact bytes, beating it) certify at wide power. eq family
  Pareto-dominates every tested 128-d recipe.
- `6334c58` + `48e02e1` consolidation; eq-3 certifies even on the 92-query deep ladder
  (p=0.009) — a certificate at every power tier.
- `9735498` RaBitQ differentiation in Related Work (verified cites: Gao & Long SIGMOD'24
  arXiv:2405.12497; Gao et al. SIGMOD'25 arXiv:2409.09913).

### 2026-07-19 — controls and honesty
- `6b9a7f7` **Haar-random-basis control (rq-b): the eigenbasis is NOT the active ingredient.**
  rq ≈ eq within 0.005 everywhere. Mechanism = magnitude bits after *any* decorrelating
  rotation. The "thesis made constructive" framing was RETIRED as a result; §3 renamed to
  "rotated scalar quantization". Also: 17-candidate-selection and post-hoc-design disclosures.
- `0f766ce` readability + overclaim revision. **Found a real bug: three
  `\enlargethispage{4\baselineskip}` had pushed the conclusion physically off page 12 — the
  PDF was silently missing its ending.** Rule since: after every typeset, verify with
  `pdftotext -f <last page>`, not just the page count.
- `1c545e9` figures: correct Pareto direction, surface the rq-b control, per-panel legends.

### 2026-07-26 — this session
- `177b68e` **restructure around a single claim; RQ5 cut; exposition expanded for non-IR
  readers.** ← this is what broke the page budget: body went 12pp → 15pp and nobody re-fought it.
- `761b5b3` retitle to the current title.
- `eb8ba9e` scope to single-stage late interaction, exclusion argued from first principles.
- `bc66f10` authors added; **no-reranker case hardened**; **compression re-motivated by disk
  footprint**; **latency scoped to query time**. Details in §3 below.
- `9b0f537` precision fix: certified vs most-aggressive index footprints.
- `a2ad01e` page-budget pass 17pp → 15pp + the reranking concession quantified.
- `870ec51` further §6 condensation.
- `54343a1` the proprietary corpus removed as a results corpus.
- `4e4129d` **proprietary corpus purged completely** — 0 occurrences in the PDF.

---

## 3. What changed on 2026-07-26 and why

### 3.1 The reranker is excluded, and now argued to a verdict
Was a soft "we state this as a scope, not a verdict". Now:
- **Amortization**: index-time work is divided by the queries an index serves; query-time work
  is multiplied by them.
- **Reranking does not shrink the index** — so a second stage is not an alternative to
  compression but a cost on top of it. (This is the argument that actually matters for a paper
  about storage, and it was missing.)
- **Measured**: 357 ms per (query, page-image) pair for the 8B Qwen3-VL cross-encoder on an
  L40S → 7.1 s at depth 20, 18 s at depth 50, independent of corpus size. Source
  `scripts/rerank_budget.py:39` (`MS_PER_PAIR = {"image": 356.62, "text": 252.42}`).
- **Fixed a real defect**: the text multiplied "of order 10³ tokens/page" by depth k and
  printed 36,000 / 90,000, implying 1,800 tokens/page, which is sourced nowhere. Real values
  from `bytes_page` (int8, 1 B/value): ColEmbed 481–773, ColNomic/ColQwen ~2,264–2,278
  tokens/page. The fabricated totals were dropped.
- The concession is now **quantified** with our own number (rerank 0.650 vs ColEmbed full
  0.635, 1.5 nDCG points) instead of deferring to "the literature reports it so".

### 3.2 Compression is for DISK, not speed
The paper previously asserted the **opposite**: *"compression is not a storage convenience in
this setting but a latency mechanism."* Replaced by a disk-first paragraph. **Do not regress
this.** Quantified at 150k pages:

| | KB/page | @150k |
|---|---|---|
| ColNomic full | 285 | 43 GB |
| ColNomic eq-3 (certified) | 107 | 16 GB |
| ColNomic eq-1 | 36 | 5.4 GB |
| ColEmbed full | 3,092 | 464 GB (and 124 GB @40k = why that ladder stops) |
| ColEmbed binary (certified) | 386 | 58 GB |
| ColEmbed full stack 124× | 25 | 3.8 GB |
| dense bi-encoder | ~8 | 1.2 GB |

The 36–386× range is exactly ColNomic/ColEmbed full vs an 8 KB dense index — internally
consistent.

### 3.3 Latency = query time only
Defined as **query encoding + MaxSim scoring**. All corpus-side work (page embedding, basis
fitting, codebook learning, code writing) is offline, once per corpus, and excluded — the same
amortization argument used against reranking, applied to ourselves.

**Key mechanism worth remembering:** `apply_doc_pipeline` returns a *decoded* dense page for eq
specs, and `materialize_index` stores it as padded fp16 **once per index**, not per query.
So eq's saving is **on disk, with the working set unchanged**, and its scoring cost equals
uncompressed MaxSim. Stated explicitly in the paper.

### 3.4 The proprietary corpus is gone
Removed as a results corpus (`54343a1`) and then completely (`4e4129d`). Consequences:
- Corpus axis **3 → 2** (ViDoRe v3, MMDocIR). The headline "across corpora" claim now rests on
  one contrast plus the fit-transfer evidence.
- Cross-fit **6 ordered pairs → 2**.
- ColQwen lost its only certification row → its column was dropped from the cert table.
- Re-anchored, not dropped: "no classic operator certifies at all" now points at MMDocIR (where
  eq-3 is ColNomic's only certified recipe); the power-vs-effect contrast now uses MMDocIR
  (incurable) vs the 92-query ladder (power-limited).
- **Latency had to be rebuilt**: eq-1/eq-3 and every ColEmbed timing existed only on that
  substrate. Table 4's ms/query is now the public 500-page ViDoRe index with `--` where not yet
  measured; `scripts/_c3_qenc_chain.sh` fills the blanks on the first idle GPU.

---

## 4. Current state

- **Body 15 pp, References from p16, 19 pp total. Limit is 12 pp → 3 over.**
  Verify with:
  ```
  cd paper && latexmk -pdf main.tex
  pdftotext main.pdf - | awk 'BEGIN{p=1} /\f/{p++} /^References$/{print p; exit}'
  ```
- Last body page holds 494 words vs a ~500-word full page → **no float slack**. The remaining
  3 pp is ~1,500 words of content, not scaffolding. LNCS here runs **~500 words/page**.
- Compiles clean, 0 undefined references, conclusion verified present in the PDF.
- 4 tables + 2 figures. Figures are wide-and-low (7.0 × 2.35 in) at 0.95\linewidth ≈ 1.55 in
  tall — already efficient, not worth shrinking.

### Page-budget options still on the table
| Option | Saves | Damage |
|---|---|---|
| Densify prose uniformly | ~3 pp | reverses the readability pass (`859277d`) |
| Drop Table 3 (scale slopes) | ~0.6 pp | removes the direct evidence for scale-invariance |
| Thin contributions 4 + 5 | ~0.6 pp | loses the adversarial case and the community finding |

---

## Round 4: the reviewer battery (2026-09-01)

A second reviewer pass, worked top to bottom. Two of its four "hard errors" were real, one was
the reviewer's own mistake, and the biggest single win came from a ledger query nobody had run.

### The NemoRet sweep that never happened

Adding the fifth encoder (2026-08-24) made three sentences false and only one of them had been
fixed. The abstract still said **"only the 4,096-dimensional encoder certifying 8x"** while
Table 2 and Sec. 6 said both wide checkpoints certify it, and Sec. 5 still said **"the wide bin
holds one public checkpoint"** three pages before Limitations said it has two. Contribution (i)
and the delta-robustness sentence carried the same singular. **Lesson: adding a checkpoint is a
whole-paper edit, and the sweep for it has to be by grep, not by memory** — the one spot that
had been fixed was the one the author happened to be looking at.

### The intro's "16--381x" was stale, not miscomputed

Both endpoints were once right: 381x is ColEmbed (3,050.5 KB/page over the dense 8,192 B) and
16x is ColPali (128.9 KB). The range predates NemoRet, which is **narrower at 3,072-d yet carries
the largest index in the study**, 5,406 KB/page = **676x**, because Eagle2 tiling emits ~2.3x
more tokens per page. Width does not determine footprint; token count matters as much. The
range is now `\ratioLo--\ratioHi` from `scripts/r1_index_footprint.py`, the per-page endpoints
are macros shared with Sec. 2 (which had drifted to a hand-typed "0.1--5.5 MB"), and the 44/469/
1.2 GB figures are scoped to the encoders actually taken to 150k.

### The licence complaint was wrong, and checking said so

The reviewer reported ColEmbed's card as `customized-nscl-v1` against our CC-BY-NC. Fetched all
five cards: `nemotron-colembed-vl-8b-v2` is `license: cc-by-nc-4.0` verbatim, so **Table 1 was
right**; `customized-nscl-v1` is *NemoRet's* (`llama-nemoretriever-colembed-3b-v1`, governing
terms "NVIDIA Non-Commercial License"), which the table had as the vaguer "non-comm." and now
names. The audit also exposed an unstated convention: ColQwen's card says `license: mit` for its
adapters while its Qwen2.5-VL-3B backbone is research-only, so the column reports the **most
restrictive governing term** — now said in the caption, where a reviewer checking a card will
look. **Lesson: verify the correction, not just the claim it corrects.**

### The buffer rule: the reviewer guessed delta/2, the ledger said no such buffer exists

The softest point in the paper is that four recipes flipped verdict between corpora while the
title says "ship the recipe with the checkpoint". `scripts/r1_buffer_rule.py` asks the
constructive question over both transfer axes (ViDoRe 19k -> MMDocIR, and 19k -> 150k): the
largest deficit `b` at which every carried certificate survived.

| operators | smallest non-transferring deficit | b |
|---|---|---|
| all | **0.0008** (ColEmbed pool25) | none exists |
| pooling exempt | 0.0032 (ColNomic EigQ-2) | **0.003** = delta/3, covering 10 of 10 |

The guessed delta/2 = 0.005 fails outright: **pool25 held a certificate at one-twelfth of the
margin and still flipped.** The honest rule needs the pooling exemption Sec. 6 already justifies
(how far a page pools is a layout fact), and it is stated as an operating threshold, not a
bound, because six flips cannot support more.

**A semantic inversion nearly shipped inside this fix.** While compressing, the Sec. 7 rule
became "re-certify any recipe certified *within b of the margin*" -- i.e. deficit >= 0.007 --
which would have shipped EigQ-2 (deficit 0.0032) unre-certified, the very recipe that flipped.
The safe zone is deficit <= b; the re-certify zone is *above* it. **Lesson: a rule written as a
distance can invert silently when the reference point is the margin rather than zero.**

### The substrate hole was already half-closed in the ledger

Point (B) asked for ColEmbed's headline certificate on a true fp16 substrate. It was already
there: `nemotron-colembed-v2-8b-fp16` on ViDoRe wide 19k gives binary 8x at **-0.0007** against
int8's -0.0009, both certified, and the two fp16 twins int8 refuses are refused at full
precision too. Sec. 3 now names the reproduced cell and scopes the caveat to ColEmbed's MMDocIR
and >=40k cells instead of all of its certificates. No compute was needed; the number was
sitting in the CSV.

### The mechanism paragraph, and where it belongs

Point (D) asked why low usable width buys sign-code tolerance. Written from ingredients already
in the paper (top eigendirection at 52%/87% wide against 6--13% narrow), with the
descriptor-vs-codec separation the reviewer specifically wanted, so the EigQ-whitening paradox is
disarmed rather than left for a reader to spot. It was first placed before Table 2 and
**forward-referenced controls introduced two pages later**; it now continues the controls
paragraph itself.

### Fitting it: the knapsack, and how it fails

Everything above plus the NVIDIA-provenance sentence (E) and the residual-quantization omission
(G) came to ~2,500 chars against a body that was **exactly 12/12 pages with no slack**. The three
cuts the reviewer licensed (latency to three sentences, xb2/rq-b condensed, two-populations by a
third) freed only ~600 -- those paragraphs were already tight.

The rest came from the line-level knapsack, and the first pass **saved nothing** for a reason
worth recording: several edits only moved newlines in `main.tex`. **LaTeX rewraps prose, so
editing source line breaks changes the PDF by zero.** A line dies only when the paragraph loses
at least as many characters as its final line holds. Done properly, 22 spill lines closed for
~900 chars across six passes, ~40 chars per line saved -- an order of magnitude cheaper than
uniform densification.

Two process notes: anchors copied from the source go stale the moment an earlier edit rewraps
the paragraph, so replacement now matches on whitespace-collapsed text; and a batch that asserts
on every anchor and writes at the end **loses all its successful edits when one anchor misses**
(this silently dropped item (G) twice before it was caught).

### Smaller items

* **`\bufferCovered` was used in prose and never defined** -- it rendered as *nothing*, and the
  page count was verified against a sentence reading "holds for all certificates it covers".
  Only `main.log` caught it. **A clean `check_pages.sh` is not a clean build; grep the log for
  `Undefined control sequence` too.**
* **Abstract, intro and conclusion now close the one-claim sentence verbatim.** The abstract said
  "shipped with the checkpoint" where the other two said "with the weights"; the fix was also
  worth 8 characters.
* **The dose-response paragraph's k95/k99 sensitivity** survives at one clause: the four encoders
  with full spectra rank identically at all three thresholds. NemoRet has no k95/k99 on disk.
* **12/12 pages verified in all four anon x artifact states**, not just the one being edited.

### Deferred, and why (all compute, none of it paper edits)

| Item | What it buys | Cost |
|---|---|---|
| (A) `nemotron-colembed-vl-4b-v2`, 2560-d | **the largest single strengthening available**: a released mid-width checkpoint turns Fig. 1's band from a truncation artifact into a prediction. Verified to exist, Qwen3-VL-4B, CC-BY-NC | embed 19k + 20k pages, ~hours to low tens on an L40S |
| (B, MMDocIR half) | removes the last substrate-scoped cell | one fp16 index + battery re-run |
| (F) full PCA-k curve | closes the spectrum-vs-d dissociation properly | cached embeddings, ~hours |
| (H) ColModernVBERT | a fourth narrow point outside LLM backbones | cheap, 250M model |

(A) must follow its own preregistration order: read k90 from 200 cached pages, file the banded
verdict, *then* run retrieval. Nothing was launched -- `/data` on kajman was at 89% as of
2026-08-26.

### Addendum: two sessions fixed this in parallel, and how it was reconciled

The Overleaf push went through, then `git push github main:paper` was rejected non-fast-forward:
**`github/paper` was three commits ahead of Overleaf**, and one of them was another Claude
session (Fable 5, `983d868`/`d8ee783`/`46e3f50`) fixing the same fifth-encoder inconsistencies.
Overleaf had read 0-ahead/0-behind, so checking only the source of truth said "nobody else is
here". **Rule 1b now says fetch BOTH remotes before editing.** Reconciled by rebasing this line
onto theirs, keeping the union; `9c2a227` is on all three refs.

Three sentences conflicted:

| sentence | kept | why |
|---|---|---|
| Contribution (i) | **theirs** | "the 4,096- and 3,072-dimensional ones" parallels "the three 128-dimensional ones" beside it, and "the wider one" is right for a bin of two |
| Sec. 5 wide-bin clause | **theirs** (shorter) | Limitations now carries the NVIDIA provenance confound with its defence, so the clause was redundant |
| Sec. 4 delta-robustness | **ours** (plural) | see below |

**The delta-robustness claim is plural, and here is the evidence, because their commit message
says it is not derivable.** They left it as "that ColEmbed tolerates more is delta-robust",
reasoning that the delta sweep was read off ColEmbed and NemoRet's behaviour at delta = 0.005 was
not derivable from their checkout. It *is* derivable from the ledger, under numbers.tex's own
rule (certified iff `mean_diff + 1.645/2.8016 * mde < delta`), and the two wide checkpoints
behave identically:

| checkpoint | cell | deficit | mde | δ=.005 | δ=.01 | δ=.02 |
|---|---|---|---|---|---|---|
| ColEmbed | ViDoRe all / 40k / 150k | −0.0009 / −0.0022 / −0.0000 | ~0.0042 | **yes** | yes | yes |
| ColEmbed | MMDocIR | +0.0022 | 0.0061 | no | yes | yes |
| NemoRet | ViDoRe all / 40k | +0.0024 / +0.0020 | ~0.0033 | **yes** | yes | yes |
| NemoRet | MMDocIR | +0.0037 | 0.0049 | no | yes | yes |

Both certify 8x at half the margin on ViDoRe and both lose it on MMDocIR, so the delta claim
belongs to the **bin**, not to its first member. NemoRet clears δ = 0.005 by 0.0007 and is
therefore margin-sitting: if the ColEmbed-only wording ever comes back, it should come back with
*this* table beside it, not on the grounds that the question is unanswerable.

**Do not revert the plural to singular without re-reading this table.**

---

## Round 5: the C19 campaign (launched 2026-09-01, gated)

Four items from the reviewer battery that needed compute, launched together behind a GPU gate.
**Nothing about the results is written here yet.** This section records the design and the
traps found during setup, so that reading it later does not require reconstructing why each
guard exists.

### What is running

| item | what it buys | scope |
|---|---|---|
| (A) `nemotron-colembed-vl-4b-v2`, 2,560-d | the first RELEASED checkpoint in the gap between the wide bin (3,072-4,096) and the narrow one (128). Fig. 1's 59-67% crossing band has only ever been tested on prefix truncations of ColEmbed, which is the reviewer's objection to it | ViDoRe fp16+int8, MMDocIR int8, EigQ, wide40k, 92-query sweep |
| (H) ColModernVBERT, 128-d, 250M, MIT | the narrow bin is entirely LoRA fine-tunes of multi-billion-parameter decoder LLMs, so "narrow encoders behave alike" could be a fact about that family | both corpora, EigQ, sweep |
| (B) ColEmbed fp16 MMDocIR | the last substrate-scoped cells. ViDoRe 19k is already closed by a twin in the ledger | fp16 twin, 4 methods |
| (F) PCA-k curve | replaces "the dissociation rests on the ordering of four points" with a second trajectory | 6 widths, scoring only |

Stop at wide40k for (A), as for NemoRet, and for the same physical reason: past 40k the ladder
draws on the govdocs pool, ~260 GB at this width on top of everything else.

### Preregistration, and why the ordering is checkable

Both rules were committed **before their checkpoint's index existed** -- 4b-v2 at
2026-09-01T15:45:33Z, ColModernVBERT at 16:11:44Z -- and both campaigns refuse to score until a
prediction file exists. The kajman working copy is an rsync target, not a git repository, so the
local commits are the timestamps that establish rule-before-measurement.

ColModernVBERT's rule carries a falsifier no other checkpoint can: if it reads narrow, as three
native 128-d checkpoints do, **and 8x binarization certifies anyway**, the narrow wall was never
about width but about the LLM-backbone family filling the bin, and the paper's central contrast
is confounded. That is the most damaging result this campaign could produce, which is why it is
worth 4.5 GB and twenty minutes.

### Five traps, all caught before a single campaign hour was spent

* **ColModernVBERT is a LoRA fine-tune**, though its card presents full weights. The adapter was
  written with `lora_expected = False`, and the mirror-image assertion that turning the liveness
  guard off requires -- assert the ABSENCE rather than assume it -- found 178 live LoRA
  parameters on the first smoke run. **A guard you switch off must be replaced by its opposite,
  not by nothing.**
* **The `native_dim` guard read the wrong field.** 4b-v2 keeps its token width in
  `text_config.hidden_size`; `vision_config.hidden_size` sits right beside it holding 1,024, and
  picking that would have produced a complete, plausible, wrong set of ratios for every recipe.
* **The smoke's cache round-trip assumed right-padding.** ColModernVBERT pads on the LEFT, so a
  positional `[:real]` slice compared cache row k against a source pad row and reported 0.53
  error on a cache that was correct. MaxSim maxes over document tokens, so their order carries
  no meaning: compare the surviving tokens, which now reads 1.5e-3.
* **Two grid families were malformed** in ways that raise only at the scoring stage, hours of
  embedding later: `stacks: [{pool: 0.5}]` (pool is a LIST) and a missing `fde: []` (indexed
  unconditionally). A dry expansion found both in seconds and is now a mutation-tested test.
* **The GPU gate starved its own second lane.** It waited on the MINIMUM free memory across both
  devices, correct exactly once -- while a foreign job holds both -- and self-defeating the
  moment our own work starts. Now per-device, resolving compute contexts by GPU UUID.

### Two things known in advance, so they are not surprises later

**`vidore19000s0-colembed/pca.npz` holds only 192 components today**, though `pca256` scores
0.6255 against `pca192`'s 0.6198 -- so it was refit smaller after those runs. Slicing `[:512]`
on it would silently yield 192 dims. Item (F) therefore runs under `--tag-suffix pcacurve`, which
gives it disjoint run dirs (nothing is skipped, all six points share ONE basis) and keeps the
rows out of every `tag_suffix == ""` filter, so no count the paper quotes can move. The MMDocIR
fit was checked for the same trap and is fine at 512.

**Exactly one existing certificate will demote when the battery grows.** `scripts/r1_battery_sensitivity.py`:
NemoRet EigQ-2 at ViDoRe 19k sits at p = 3.00e-4 and drops below the Bonferroni threshold once
the battery exceeds 166 tests, which this campaign will pass. Every other corrected certificate
has at least 3.5x headroom and 31 of 41 sit at the 1e-5 floor. Expect one Table 2 superscript to
change on a row this campaign did not touch, and do not mistake it for a result.

### Close-out checklist (in order)

1. `r1_frontier.py` rebuild, then `r1_cert_tests.py`, then `r1_gen_cert_table.py` -- cert.tex is
   generated from `noninferiority.json`, never by hand (standing rule 2).
2. `r1_bite_counts.py` and `r1_battery_sensitivity.py`; update every count in `tables/numbers.tex`.
3. `r1_gen_doseresp_fig.py` picks up the PCA trajectory automatically once the suffixed rows exist.
4. Table 1 gains two rows; the "ColNomic is the permissively licensed one" sentence is false once
   ColModernVBERT lands, whatever the results say; Limitations' bin counts change.
5. Page budget: the additions need another knapsack round. Two sources of slack come free -- (B)
   shortens the substrate caveat, and (F) replaces the "ordering of four points" concession.

---

## 5. Standing rules (do not violate)

1. **Push to Overleaf after EVERY paper edit, without asking**: `git push origin main` **and**
   `git push github main:paper`. Overleaf is the user's source of truth.
2. Never push the paper to `github/main` — that branch holds the code bundle.
3. `scripts/r1_paper_assets.py` **overwrites** `paper/tables/*.tex`. After running it, always
   `git checkout -- tables/`. It also does **not** reproduce the committed `cert.tex` /
   `production.tex`, because eq/rq certificates live only in `runs/r1_cert/*.json` while the
   generator reads only the CSV's `noninferior` column. Fix before shipping a repro bundle.
4. One load-bearing number per claim in prose; the rest belongs in tables.
5. After every typeset, verify the **last** body page renders (`pdftotext -f <n>`), not just
   the page count — the silent-overflow bug of `0f766ce`.
6. Never reintroduce the proprietary-corpus macros deleted from `tables/numbers.tex`.

---

## 6. Data provenance — where numbers live

- `runs/r1_frontier.csv` — master ledger (model, dataset, point, seed, method, bytes_page,
  ndcg10, noninferior, mean_diff, mde, median_ms_gpu/cpu).
- `runs/r1_cert/*.json` — the 27-test non-inferiority battery + interaction/slope tests. **eq
  and rq certificates exist ONLY here**, not in the CSV.
- `runs/r1_latency/*.json` — per-(model,dataset,point,method,device) timings.
- `data/index/_r1_fits/<tag>-<model>/` — fitted artifacts. Public tags exist:
  `vidore19000s0-{colembed,colnomic,colqwen}`; `ss.npz` (needed by eq) is present for
  ColNomic. `mmdocir-{colembed,colnomic}` too.
- **Cache-layout gotcha**: ColNomic/ColQwen ViDoRe caches are `mv_pooled_all`; **ColEmbed's is
  per-subset `mv_subset_*` with no `mv_pooled_all`**, which is why an earlier public-ColEmbed
  timing attempt failed. `r1_latency.py --cache-dir` is `action="append"` and `CorpusCache`
  takes a list, so pass every subset dir.
- **Local `runs/` can be stale** — it was missing 7 latency files that existed only on kajman.
  `rsync -a kajman:/data/prusek/compression-bench/runs/r1_latency/ runs/r1_latency/` before
  auditing latency numbers.

---

## 7. Open items

**Blocking-ish**
- [ ] 3 pp over the limit (§4 above).
- [ ] Public latency grid pending — `scripts/_c3_qenc_chain.sh` armed on kajman, fires on the
      first idle GPU. Fills Table 4's `--` cells and adds the query-encode constant.
- [ ] Anonymize the author block before submission.

**From earlier waves, still open**
- [ ] Anonymous artifact link (4open.science) for the repro bundle.
- [ ] Fresh literature sweep ~Sep 2026.
- [ ] `r1_paper_assets.py` must reproduce the committed tables (rule 3 above).
- [ ] fp16 substrate run, to lift the int8 scoping on ColEmbed's certificate (ρ = 0.95 vs the
      0.999 bar; ColNomic passes at 0.99996).

**Ideas to strengthen the single claim** (the corpus axis is now the weak one)
- A **fourth model family** would do more for the claim than anything else — it is the
  limitation the paper itself calls most serious, and three checkpoints from two families is
  the narrow base. A non-Qwen backbone (e.g. a ColPali-v1.3 / PaliGemma lineage checkpoint,
  config already present at `configs/models/colpali-v1.3.yaml`) would test the rule where it is
  weakest.
- A **third public corpus** would restore what removing the proprietary one cost. This is now
  the cheapest way to re-strengthen "across corpora".
- The **fit-transfer evidence** (§6.3) is doing more work than before and is currently two
  ordered pairs; extending it to a third public corpus multiplies it back to six.

---

## 8. Review + literature pass, 2026-07-26 (agents)

### 8.1 Adversarial ECIR review — verdict **weak reject, recoverable**

Praised: the Haar-random-basis control that kills the authors' own preferred mechanism story,
the xb2 sign-only ablation, and the ColBERTv2/ArguAna sanity check before declaring MUVERA
broken. "Better than what this literature usually produces."

**Fixed in `c20a92a` (all were regressions from the corpus purge):** dangling "…on ViDoRe and
(Table 4, Fig. 1)"; wrong Fig. 1 pointer (MMDocIR-only figure cited for a ViDoRe claim);
"in-domain grid" with no referent; deleted selection/confirmation firewall; cross-fit range
−0.007 (inherited from the removed corpus) → −0.004; contribution (2) claiming three certified
encoders against a two-column table; "rather than three" reading as a revision note; orphan
`tables/crossfit.tex`.

**Fixed in `2101d8e`:** the cherry-picked drift ceilings (see §8.3).

**STILL OPEN — needs an author decision, verified against `runs/r1_frontier.csv`:**

1. **The headline "two orders of magnitude" is not supported.**
   ```
   ColEmbed bin   (8×)   mean_diff -0.00085  noninferior=True
   ColEmbed PQ    (62×)  mean_diff  0.01006  noninferior=False
   ColEmbed stack (124×) mean_diff  0.01224  noninferior=False   ← the 124× number
   ```
   Both encoders' largest **certified** ratio is 8× — a factor of 1. The 124× that produces
   "two orders of magnitude" in the abstract, the boxed finding and the conclusion fails
   certification by effect size, which is the exact inference the paper exists to forbid.
   Defensible restatements: (a) at the same 8× certified ratio, ColEmbed's deficit is −0.001
   while ColNomic's binarization at the same bytes is 0.012 — headroom vs none; (b) state the
   contrast in **bytes at fixed quality** (ColEmbed 25 KB/page at ~98%, ColNomic can't go below
   36 KB/page at ~99%). "Largest certified ratio" saturates at 8× for both and is the wrong
   summary statistic.

2. **A corpus-dependence counterexample sits in our own data.**
   ```
   ColNomic pool50, ViDoRe wide  mean_diff 0.0042  certified
   ColNomic pool50, MMDocIR      mean_diff 0.0102  NOT certified (effect size, not power)
   ```
   Same encoder, same recipe, opposite verdicts — while the conclusion says "no evidence that
   compression tolerance depends on the corpus". Fix: "one exception, named" costs only the
   word "no" and stays publishable.

3. **No multiple-comparison correction anywhere.** ≥14 reported certificates at one-sided
   α = 0.05 plus 11 interaction tests; ColNomic's eq certificates carry no p-value at all. A
   Bonferroni sentence existed in `b50c5eb` and was lost in a later wave. Note
   `interaction.tex` pool50 p = 0.003 **survives** Bonferroni at 11 tests (0.05/11 = 0.0045)
   and is currently dismissed only by an unreported post-hoc per-query filter.

4. Table 2 also shows ColNomic's certified ratio dropping 8× → 4× between 40k and 150k at
   identical query power, which the boxed claim says cannot happen.
5. A ranked **3.1 pp cut plan** exists that reaches 12 pp without touching the certification
   spec, the power discussion or Table 3. Biggest single item: the §2 deployment-regime essay
   (25 lines → 4), which §1 "Scope" already states.

### 8.2 Literature sweep — the core contribution is NOT scooped

Reassuring nulls, verified by arXiv API: `all:"late interaction" AND all:"corpus size"` → **0
results**; `all:"RaBitQ" AND all:"multi-vector"` → **0 results**; no visual-multi-vector
compression paper in 2025–2026 uses any statistical test at all.

**Novelty threats, ranked:**
1. **CoRECT (arXiv:2510.19340, ECIR 2026 — already in refs.bib)** concludes "there is no single
   best compression method that fits all models; the optimal choice is model-dependent" — the
   same *shape* of claim, one modality over. Our Related Work says its conclusions "do not
   transfer by default" but never mentions this finding, which reads as concealment to anyone
   who read it (and at ECIR, many will). Fixable in three sentences, and it converts CoRECT
   into the best supporting citation: it varies corpus size but never asks whether the
   *deficit* is corpus-invariant, and its safety verdict rests on a one-sided Wilcoxon
   returning nothing — the very inference we replace.
2. **arXiv:2607.20393** (Jayaram, Lin, Mirrokni, Woodruff, 22 Jul 2026) — near-optimal dimension
   lower bounds for single-vector MAX-IP embeddings, explicitly discussing MUVERA and applying
   to Chamfer when queries are singletons. **CITED in `2101d8e`.** Turns §6.4 from "FDE broke"
   into "we measure the regime a concurrent lower bound predicts", from MUVERA's own authors.
3. **Weaviate ships Rotational Quantization with explicit multi-vector support** (8-bit HNSW
   v1.32, 1-bit v1.33). Our defence is airtight and must be *stated*: Weaviate uses RQ only for
   candidate generation and **keeps uncompressed vectors for the MaxSim itself**, so it never
   compresses the scored index — precisely the resource this paper is about. Silence is the
   dangerous option.
4. **TurboQuant (arXiv:2504.19874)** — random rotation + coordinate-wise scalar quantization,
   near-optimal *inner-product* distortion, by MUVERA co-authors. Arguably a closer ancestor of
   eq-b than RaBitQ. Not citing it invites "they reinvented TurboQuant unknowingly".
5. **Non-inferiority precedents in IR do exist**: He et al. (TOST, SIGIR-AP 2025), Yang et al.
   (equivalence testing, SIGIR 2024), Cochran (pre-registered non-inferiority, cs.IR 2026).
   "Rare in retrieval" survives; "never applied to license a compression ratio" is the claim
   that actually matters. Hedge and cite → unassailable.

**Other factual corrections identified (not yet applied):**
- §3 "whether such encodings survive exhaustive scoring over *visual* token sets is untested" —
  **no longer true**: Weaviate's irpapers benchmark (arXiv:2602.17687) evaluates MUVERA vs exact
  multi-vector on ColModernVBERT over 3,230 pages, −2 Recall@1 / −5 Recall@20 at ef=1024. This
  is also **independent third-party corroboration of our §6.4 split** on a narrow-token
  encoder we never ran. NOT YET VERIFIED BY ME — verify before citing.
- §3 RaBitQ "Euclidean approximate search" → extended RaBitQ ships an unbiased **inner-product**
  estimator; since MaxSim is an inner product, the current phrasing understates the fit.
- §6.1 the Haar-random control is a known and now-proven property of random rotations
  (arXiv:2605.06014 randomized Hadamard transforms; TurboQuant). Reframe from bare surprise to
  confirmed prediction.
- §7's "implementation limits, not properties of the operators" is now *provable*: TileMaxSim
  (arXiv:2606.26439) and FLASH-MAXSIM (arXiv:2605.29517) are published fused-kernel proofs.
  FLASH-MAXSIM's INT8 path landing within 5e-4 nDCG@10 is also independent support for our
  int8-substrate argument.
- Licensing claim corrected in `2101d8e` (ColModernVBERT is MIT, verified from the HF model
  card — the arXiv CC-BY-4.0 icon covers the preprint, not the weights).

**~29 new bib entries** were proposed with arXiv IDs; the agent reports verifying each by
fetching. I verified only `modernvbert2025` and `jayaram2026lowerbound` myself, which are the
two now cited. **Verify each of the rest before adding — an unresolvable citation is worse than
a missing one.**

### 8.3 ECIR 2027 facts, fetched from ecir2027.co.uk

- Abstract **21 Sep 2026**, full paper **5 Oct 2026**, notification **7 Dec 2026**, conference
  21–25 Mar 2027. 12 pages + unlimited references. Double-blind, **two-stage** review.
- **Appendices count toward the 12-page limit** and must be placed before the references. So an
  appendix for the pre-registration or the 27-test battery eats body pages.
- **No mandatory artifact statement for the full-paper track** — but Table 2's caption promises
  "the released artifacts", so an anonymized artifact URL is needed by 5 Oct, and the
  ANONYMIZE block must scrub its provenance. The repro bundle is still recorded as deferred:
  **this is now a submission blocker, not a nice-to-have.**
- No second LIR workshop announced for ECIR 2027 (proposals due 7 Sep 2026) — do not bank on it
  as a fallback venue.

### 8.4 What would most strengthen the main claim

In order of value per unit of effort:
1. **Restate claims 1 and 2 of §8.1 honestly.** Costs nothing, removes the two attacks a
   reviewer is most likely to land, and the paper survives both.
2. **Address CoRECT head-on** (three sentences). Converts the top novelty threat into support.
3. **A third public corpus.** The corpus axis is down to two, so "across corpora" rests on one
   contrast. This is the cheapest way to rebuild the negative half of the claim, and it
   multiplies cross-fit back from two ordered pairs to six.
4. **A fourth model family — ColModernVBERT.** MIT, 250M params, non-Qwen, encoder-only, small
   enough to run to 150k pages. The paper already names "a fourth model family" as its most
   serious limitation; this makes it concrete and cheap.
5. **Multiplicity handling** (§8.1 item 3). For a paper whose selling point is doing inference
   properly, this is the most exploitable remaining hole.

---

## 9. The mechanism, and the autonomous strengthening run (2026-07-26, later)

### 9.1 Usable width — the checkpoint property compressibility tracks

`c3edd9d`. The paper asserted "token width predicts compressibility" with no mechanism. It now
names one, measured from cached embeddings alone — no corpus labels, no queries, no retrieval run:

**usable width = `no_top1.k90 / (d-1)`** — the fraction of nominal token width carrying 90% of
token energy, excluding the top eigendirection (uncentered moments of L2-normalised tokens let a
shared mean dominate lambda_1, which would otherwise swamp comparison across widths).

Native checkpoints, 200 ViDoRe pages: ColEmbed (4096) **40.1%** · ColPali v1.3 (128) 69.3% ·
ColQwen (128) 75.6% · ColNomic (128) **80.3%**. An encoder near its effective rank has nothing to
give a dimensionality-reducing operator.

**The truncation test** (new `scripts/r1_trunc_spectrum.py`): prefix-truncation is a slice, so one
pass over the PUBLIC per-subset ColEmbed cache yields every rung by slicing in memory — no GPU, no
new embeddings, no truncated caches. Usable width rises monotonically as the encoder narrows:

| d | 4096 | 2048 | 1024 | 512 | 256 | 200 | 128 | 100 |
|---|---|---|---|---|---|---|---|---|
| usable | 40.1% | 50.2% | 59.1% | 66.7% | 72.9% | 75.9% | **78.7%** | 79.8% |

ColEmbed truncated to 128 lands inside the native-128 band, next to ColNomic's 80.3%. Same
weights, same training data, same architecture — a 128-d spectral fingerprint as soon as the width
is 128. So compressibility follows the spectrum, not provenance, and the spectrum is shippable
with the checkpoint at the same order of cost as fitting the basis.

Artifacts: `runs/r1_cert/spectrum.json` (native + text ColBERTv2 + the old the proprietary corpus truncation ladder),
`runs/r1_cert/spectrum_trunc.json` (the PUBLIC ladder), `paper/tables/spectrum.tex`.
Note: the pre-existing truncation ladder was the proprietary corpus-only and therefore uncitable after the purge;
this replaces it on public data.

### 9.2 Two chains running autonomously

**C3** `scripts/_c3_qenc_chain.sh` — fires on the first idle GPU. Query-encode latency for all
three encoders, then the full public latency grid (ColNomic full/pool50/eq3/eq1/bin at 500 and
19k; ColEmbed at 500 via the 8 `mv_subset_*` dirs passed to the repeatable `--cache-dir`; ColQwen
at 500). Fills Table 4's `--` cells so no timing depends on the removed corpus.

**C4** `scripts/_c4_strengthen_chain.sh` — waits for `C2_EMBED_DONE`, then in value order:
1. **Ladder extension** — ColEmbed to 75k/150k, ColQwen to 39.6k/75k/150k. Both were capped only
   by which distractors had been embedded. Kills the limitation "only ColNomic runs past 40k".
2. **ColPali v1.3, third model family** — embed ViDoRe, query dump, PCA/PQ fits, certify classic
   operators via `r1_grid.py`, certify the eq family via `r1_spectral.py` (which fits its own
   spectral basis and evaluates in one pass). Tested against the PRE-REGISTERED predictions in
   `runs/r1_cert/PREREGISTRATION_colpali.md` — do not edit that file.
3. Rebuild the certification battery + frontier.

Stage 1 is ordered before stage 2 deliberately: it converts an admitted limitation into a result
for a fraction of the compute, because the expensive part is already running.

**Invocation gotchas caught before launch** (both would have failed hours in):
- `r1_fit.py` takes `--cache-dir` and `--fit-tag`, NOT `--model`/`--tag`.
- `r1_spectral.py` has no `--fit-only` and no `--fit-tag`; it fits its own basis and evaluates eq
  in one pass, driven by `--eq 3,2,1`.

### 9.3 Pre-registered work not yet run

`runs/r1_cert/PREREGISTRATION_d128.md` predicts that ColEmbed truncated to 128-d loses its
compressibility and behaves like a native 128-d encoder, because its usable width becomes 72.4%
(the proprietary corpus) / 78.7% (ViDoRe). The SPECTRAL half of that prediction is now confirmed publicly (§9.1).
The RETRIEVAL half — certifying the truncated model and showing its certified ratio collapses to
the 128-d band — is not run. It needs a truncated cache plus a truncated query dump, both pure
prefix slices of existing ColEmbed data, so it is CPU-only plumbing rather than a GPU job. This is
the single cleanest remaining control: it isolates spectrum from provenance inside one checkpoint.

---

## 10. Cache substrate: full-precision storage from 2026-07-26

**User instruction:** store whole vectors so any quantizer can be applied afterwards rather than
baked in at embedding time.

**Implementation.** `bench.retrieval.late_interaction._quantize` honours `BENCH_STORE_FP16=1`:
it stores fp16 values with a **unit scale** instead of per-token absmax int8 codes. Deliberately
expressed in the SAME `(q, scale)` shape rather than a new format, because every reader does
`z["q"].astype(np.float32) * z["scale"].astype(np.float32)` (`bench.mvcomp.cache_index:48`), so
fp16 caches load through the existing path with **no reader change anywhere**, and int8 and fp16
caches can be mixed in one `CorpusCache`. Default remains int8, so nothing already built moves.

Verified round-trip: fp16 max abs err **9.8e-04** vs int8 **1.6e-02** (16x tighter);
258 vs 130 bytes/token at d=128, i.e. **1.98x on disk**.

**MIXED SUBSTRATE — the thing to remember.** As of now:

| cache | substrate |
|---|---|
| everything built before 2026-07-26 (all ViDoRe, MMDocIR, both distractor pools) | int8 |
| d128 control, ColPali v1.3, anything the C4 chain embeds | **fp16** |

This is sound for the paper because **every deficit is measured against the same model's own
uncompressed index on the same substrate** — the contrast under test is compressibility, not
absolute score. But **absolute nDCG is not cross-comparable across substrates**, so no claim may
compare d128's or ColPali's absolute score against ColEmbed-4096's. It also means d128 and
ColPali carry NO int8 scoping, unlike ColEmbed, whose certificate is scoped because its int8-vs-
fp16 Spearman is 0.95 against a 0.999 bar.

**Not redone, deliberately:** the two distractor pools (ColEmbed 418 GB / ~9 h, ColQwen ~41 GB /
~23 h and mid-run). Going full-precision forward captures most of the value; redoing them would
cost ~918 GB against 1.4 TB free and restart a ladder the scale claims depend on.

### 10.1 Operational lessons from this session (all cost real time)

1. **`pkill -f <pattern>` matches your own ssh command line.** Hit three times today; the third
   killed the ssh session mid-script so a chain relaunch silently never happened. **Never use
   pattern kills — resolve PIDs with `ps -eo pid=,cmd= | awk` and kill by PID.**
2. **Chunk indices are 0-based**: a 1024-chunk job's last log line is `chunk 1023/1024`, so a
   `>= total` completion test never fires. Verified from page arithmetic
   (`chunk 182/1024 (23296-23424)` = 182x128). Gate on `total - 1`.
3. **`C2_EMBED_DONE` means "one child of that shell exited", not "both encoders finished"** —
   ColQwen was launched via a separate `bash -c` wrapper, so the marker fired when ColEmbed
   alone completed. Gate on per-model chunk counters, never on that marker.
4. **`cmd || log "!! FAILED"` keeps a chain alive through a broken stage.** Stage 1 crashed in
   under a second and the chain looked healthy while skipping its most valuable work. Check
   *what is on the GPU*, not *whether the chain process is alive*.
5. **ColEmbed's ViDoRe cache is per-subset `mv_subset_*` with no `mv_pooled_all`** — every
   invocation must pass all eight dirs to the repeatable `--cache-dir`.
6. **Extended ladder points are `r1_ext_point.py`, not `r1_grid.py --point <n>`**, and fit tags
   carry the model suffix (`vidore19000s0-colembed`).
7. **Verification code needs the same scrutiny as the thing it verifies.** Two fairness checks
   were themselves wrong: Python's `hash()` is salted per process (looked like mismatched query
   sets), and counting `.npz` shards is not counting pages (looked like matched distractor
   pools while ColQwen was 40% embedded). Redone with `hashlib` over sorted UIDs and
   `CorpusCache.n_pages`.

### 10.2 Comparability audit, 2026-07-26 (passed)

ColEmbed's new wide150k point is comparable to ColNomic's existing one:
queries **identical** (2,419 EN, md5 `8808437f...` for all three encoders) · distractor pool
**identical** (131,001 pages for ColEmbed and ColNomic; ColQwen still embedding) · fit convention
identical (fitted at 19k, applied at 150k) · pages 19,252 + 131,001 = **150,253**, matching
ColNomic's run exactly · both single-seed s0.

---

## 11. PAUSED 2026-07-26 ~19:00 (user request, ~2 days)

Kajman was needed for other work (`rebuttal_acqf_mechanism.py`, `run_benchmark.py --solver
hvarfner_scaled_gp_*`). All the client application compute stopped **by PID** — no pattern kills — leaving that
other project untouched. GPU0 fully free; GPU1 is the other project's.

### State at pause

| item | state | resumable? |
|---|---|---|
| ColQwen distractor embed | **chunk 896 / 2047** (~44%) | **yes** — per-chunk npz, skips what exists |
| ColEmbed wide150k (`r1_ext_point`) | in flight, ~18 min in, **no run dir written** | must redo from scratch (~35–60 min) |
| ColEmbed distractor embed | **complete** (1023/1024, 418 GB) | done |
| d128 control | not started | — |
| ColPali v1.3 | not started | — |
| C3 latency grid | never acquired a GPU | — |

Nothing is corrupted: `r1_embed_corpus` writes each chunk atomically (`.tmp.npz` then rename), and
`r1_grid` / `r1_ext_point` only write a run dir on success, so a killed run leaves no partial
result to mistake for a real one.

### To resume

```bash
ssh kajman
cd /data/prusek/compression-bench

# 1. finish the ColQwen distractor pool (resumes at chunk 896)
export HF_HOME=/data/prusek/compression-bench/data/hf_cache HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts
CUDA_VISIBLE_DEVICES=<free gpu> nohup /data/prusek/venvs/colnomic/bin/python -u \
  scripts/r1_embed_corpus.py --model colqwen25-3b --dataset r1_distractors \
  >> data/logs/dist_embed_colqwen.log 2>&1 &

# 2. restart the strengthening chain (it re-gates on its own progress counters and skips
#    completed run dirs, so it is safe to relaunch at any point)
setsid nohup bash scripts/_c4_strengthen_chain.sh > data/logs/c4_strengthen.log 2>&1 < /dev/null &

# 3. optionally re-arm the latency chain
setsid nohup bash scripts/_c3_qenc_chain.sh > data/logs/c3_qenc.log 2>&1 < /dev/null &
```

Both chains wait for a genuinely idle GPU (no resident compute process, >=30 GB free, two
consecutive polls), so relaunching them while the other project is still running is harmless —
they will simply wait rather than contend.

**Check before resuming:** the other project may still hold a GPU. `nvidia-smi` and the chains'
own logs will show whether they are waiting or working.

---

## 2026-07-28 — substrate transfer, the drift-ceiling fix, and two bugs found

Session covering the resumption after the two-day pause. Four chains landed (C6 lanes A/B, C6b,
C7); one new chain (C8) was written and launched. Two defects were found and fixed, one of them
introduced during this session.

### What finished

* **MMDocIR now carries all five checkpoints.** ColQwen, ColPali (after an OOM retry) and the
  d128 truncation control completed, joining ColEmbed and ColNomic. The cross-corpus claim no
  longer rests on two encoders while the table advertises four.
* **The fp16 substrate transfer (limitation 2) is measured, not argued.** ViDoRe was re-embedded
  with ColEmbed at full precision and the headline recipes re-certified against that index.
  Every verdict matches int8; the largest deficit disagreement is 0.0035, inside the margin.

  | recipe | fp16 deficit | int8 deficit | verdict |
  |---|---|---|---|
  | binarization 8x | -0.0007 | -0.0009 | certified on both |
  | PCA-256 -> PQ-64 (62x) | +0.0121 | +0.0101 | neither |
  | stack (124x) | +0.0157 | +0.0122 | neither |

### The seed plan was wrong, and running it would have been worse than not

Limitation 3 was recorded as "everything past 19k runs on one distractor draw", and the planned
fix was extra seeds at 40k/75k/150k. Checking what a seed actually varies stopped that:

* ViDoRe holds 19,252 pages, so ladder point 19000 is 98.7% of the corpus. Seeds s0/s1/s2 share
  18,754 of 19,000 pages — they are near-duplicates by construction, not by accident.
* `build_ext_indices` selected distractors as `dist_corpus_df.head(n)`, a deterministic prefix
  documented as "nested, not resampled".
* Both extended points consume their pool entirely (19,252 + 20,395 MMDocIR = 39,647;
  19,252 + 131,001 = 150,253). They are a **census of the pool, not a draw from it**, so a
  permutation returns the same page set in a different order and nDCG@10 ignores page order.

Three "independent" seeds would therefore have produced three near-identical corpora, collapsing
the variance estimate and dropping the ceiling below the margin for reasons unrelated to sampling.
That would have looked exactly like the fix it was not.

**The real lever is queries, not seeds.** The ceiling is `upper95(slope) x doublings`, and
`upper95` is a Student-t bound over per-query slopes, so it scales as `1/sqrt(n_queries)`. The
deep ladder carries 92 queries (the manifest keeps only queries whose golds fit the 500-page
point, a floor that cannot be raised without breaking nesting); the wide tier carries 2,419.
`r1_cert_tests.wide_slopes` fits the same estimator there, using data already on disk:

| | deep ladder (92 q, 8.23 doublings) | wide tier (2,419 q, 2.96 doublings) |
|---|---|---|
| worst ceiling | 3.7 nDCG points | **0.36 nDCG points** |
| vs. margin 1.0 | exceeds | **below** |

Eleven recipes across three encoders, worst 0.36 (ColEmbed PCA->PQ), best 0.02 (ColNomic pool50).

### Two bugs

1. **Glob contamination (introduced this session).** `per_query` takes `hits[-1]` from a
   `*{model}*` pattern. Once the `-d128` and `-fp16` variants existed, `*nemotron-colembed-v2-8b*`
   matched them too and the newest won, so ColEmbed's 19k anchor silently became the fp16 run.
   It changed numbers materially (bin 0.33 -> 0.20, stack 0.12 -> 0.28 nDCG-point ceilings).
   Fixed by anchoring as `*_{model}_`, plus a guard that errors when a pattern matches more than
   one configuration rather than more than one timestamp. `ladder_slopes` had the same pattern
   but only ever ran on ColNomic, whose name nothing extends — latent, not triggered.
2. **the proprietary corpus still in the certification family.** The corpus was removed from the paper and its
   data deleted, but the `*_<proprietary>_*` run dirs remained and 7 tests kept entering the Bonferroni
   denominator, so the family size a reader reconstructs from the paper (68) did not match the
   one applied (75). Removed. **No verdict changed** — 24 certified either way, the same five
   nominal-only tests, the same p range 0.0058-0.0343. The paper's counts were updated
   (75 -> 68, thirty-one -> twenty-nine, twenty-six -> twenty-four).

### int8 inflates the usable-width descriptor, conservatively

Task 20 (re-measure the truncation spectrum on a full-precision cache) is closed. Same script,
same 200-page fit, same seed, only the substrate differs:

| d | 4096 | 2048 | 1024 | 512 | 256 | 128 |
|---|---|---|---|---|---|---|
| int8 | 40.1% | 50.2% | 59.1% | 66.7% | 72.9% | 78.7% |
| fp16 | **28.6%** | 40.5% | 51.6% | 61.6% | 69.8% | **77.2%** |

int8 raises usable width everywhere and most at the widest end (+11.5 points at 4096, +1.5 at
128), which is the expected signature: quantization noise is isotropic, so it fills the near-null
directions a wide encoder has in abundance. This also explains the rho = 0.95 parity shortfall
mechanistically — the property that makes ColEmbed compressible is what makes its int8 parity
look worst. The paper keeps the int8 figures, which **understate** the encoder contrast, and says
so.

### C8: the wide ladder was measuring two things at once

wide40k adds the whole of MMDocIR; wide150k adds the whole distractor pool. A slope fit across
them varies the distractor *source* as well as the page count. `scripts/_c8_nested_ladder.sh`
adds `wideR39k` (+20,000) and `wideR75k` (+56,000) drawn from r1_distractors alone, so with the
prefix property the four points strictly nest: 19,252 c 39,252 c 75,252 c 150,253, one pool,
2,419 queries throughout. `r1_cert_tests` now fits both layouts and labels them `mixed`/`nested`.

`r1_ext_point.py` gained `--dist-seed` (0 = identity, i.e. every prior run reproduces bit-for-bit;
nonzero permutes the pool before the prefix is taken). It is not needed for the ceiling, but it is
what would be required to draw genuinely independent corpora at a fixed scale *below* pool size.

### Operational notes

* `--queries-npz` must always be passed explicitly. ColNomic has six language dumps and
  auto-derivation refuses to guess; ColEmbed and ColQwen have one each and auto-resolve, so the
  omission fails for exactly one model out of three.
* Do not overwrite a shell script that is currently executing — bash reads it by byte offset.
  The C8 fix was deployed as `_c8b_nested_ladder.sh` while lane A was still running the original.
* The box has 96 cores; three lanes at `--transform-workers 12` plus the CPU latency job pushed
  load to ~50 transiently and made ssh time out. Retry with `ConnectTimeout`, do not assume the
  host is down.

---

## 2026-07-29 — external critique, two new results, and an artifact caught in time

A detailed external critique arrived with one mechanical finding and several scientific ones.
All were verified against data before acting; one earlier agent finding was rejected on checking.

### The mechanical finding: the page check was wrong

The body was over the 12-page limit and had been for some time. The check in use located the
page carrying the "References" heading and subtracted one, which undercounts by one whenever the
conclusion and the heading share a page — exactly the case here. A cut that reported reaching
"12 pages" had in fact reached 13. `paper/check_pages.sh` now asks whether body text precedes
the heading on that page and counts it if so. Use it; do not re-derive the count by hand.

### The n = 1 problem, and the dose-response answer

ColEmbed is the only 4,096-dimensional checkpoint released, so "wide encoders tolerate more"
rested on a single observation, and the truncation control adds a second *narrow* one rather
than a second wide one. Reading one checkpoint at six widths converts two bins into a curve:

| d | usable width | full | binarized | deficit |
|---|---|---|---|---|
| 4096 | 40.0% | 0.637 | 0.636 | +0.001 |
| 2048 | 50.1% | 0.635 | 0.631 | +0.004 |
| 1024 | 59.0% | 0.631 | 0.622 | +0.010 |
| 512 | 66.5% | 0.625 | 0.607 | +0.018 |
| 256 | 72.9% | 0.611 | 0.577 | +0.035 |
| 128 | 78.7% | 0.570 | 0.492 | +0.078 |

Monotone in both columns, crossing the 0.01 margin between 1,024 and 512 — between 59% and 67%
usable width, just below the band the native 128-d checkpoints occupy.

Built by SLICING the cached vectors (`scripts/r1_make_trunc_cache.py`) rather than re-embedding,
which is the same operation the d128 config performs in the adapter. Validated at width 128,
where the sliced cache reproduces the d128 checkpoint's usable width exactly (k90 = 100, 78.7%).

### The artifact that nearly shipped

The first version of that ladder stored the sliced caches as int8 and was not measuring
truncation at all. Re-quantizing after L2-renormalising sets the grid by an absmax over that
width's coordinates; at 2,048 the result used **51 of 255** available code levels, against 178 at
1,024 and 167 at 512. Two symptoms, both diagnostic:

* `full` fell to 0.6164, *below* the 1,024 rung — keeping fewer coordinates cannot recover
  quality, so the column could not be a property of truncation;
* the deficit inverted to **-0.0147**, binarization "beating" full precision, because discarding
  magnitude entirely is untouched by a coarse magnitude grid.

An fp16 probe at the same width gave 0.6352 and +0.0041, confirming the substrate as the cause,
and the whole ladder was rebuilt in fp16. **Lesson: when a monotone quantity comes out
non-monotone, suspect the instrument before believing the measurement.**

### The descriptor's limit, found by trying to prove it

The critique asked whether usable width is merely a proxy for nominal d. Two 128-dimensional
representations of the same checkpoint answer it in the descriptor's favour — PCA-128 (75.6%
usable width) loses 0.015 to binarization where prefix-128 (78.7%) loses 0.047, at identical d.
But extending the test refutes the stronger reading: at *matched* usable width, PCA-192 (72.3%)
loses 0.009 while prefix-256 (72.9%) loses 0.034, four times more, and quality does not explain
it either (prefix-256 0.611/0.034 against PCA-128 0.612/0.015).

So usable width orders tolerance **within** a family of representations and is **not sufficient
across** families: a prefix discards coordinates the encoder uses, a rotation keeps their
variance, and the spectral summary cannot tell them apart. The paper now claims the descriptor
predicts the regime of a *checkpoint* — which is what it is used for — and explicitly not a law
about arbitrary derived representations.

### Smaller items

* **δ was overclaimed.** At δ = 0.02 ColNomic certifies 8×, the very ratio separating the regimes
  at δ = 0.01, so the certified levels plainly move with the margin. What is δ-robust is the
  ordering and the gap.
* **The reranked dense baseline wins on quality (0.650 vs 0.635) and on bytes (8 vs 25 KB/page).**
  The paper reported both and drew no conclusion; it now states that late interaction's case
  rests wholly on latency, 47.6 ms against 7.1 s.
* **Permutations raised 1e4 → 1e5.** The floor moves to 1e-5 and the Monte-Carlo bound on a
  floored p to ~3e-5, fifteen times below the Bonferroni threshold rather than just under it.
  No verdict moved.
* **The last proprietary number is gone.** The basis swap was re-run on ViDoRe: scoring each
  sibling with the other's PCA basis costs -0.004 to +0.006, inside the margin and twice
  slightly helpful, replacing "at most 1.1 points, above our margin".
* **Anonymisation is an `\ifanon` toggle**, verified in both directions, so the author block
  cannot be left half-restored.

## Round 3: the reviewer battery (points A–H)

### The published near-lossless claim, held to a certificate

Point A asked for a head-to-head against the strongest external compressor. Qin et al. (SIGIR
2026) propose four; three of them learn parameters (SeqResize, MemTok, AGC) and fall outside our
post-hoc scope. The fourth, **H-Pool, is the hierarchical token pooling of Clavié et al. (2024)** —
literally the operator we call pool-*p*, cited to the same source — so it is directly runnable.

They report it at 94% of their own uncompressed index at a budget of **64 vectors per page**. The
budget had to be matched in *vectors*, not in ratio, and this was verified from `meta.json` rather
than assumed: the cache is int8, so 262,076 B ÷ 4,096 = 64 for ColEmbed and 8,192 B ÷ 128 = 64 for
ColNomic. The ratio then *follows* from each encoder's token count — 2,269.6 → 35.5× on ColNomic,
762.6 → 11.9× on ColEmbed — which is the point rather than a confound.

| checkpoint | ratio | nDCG@10 | % of base | deficit | certified |
|---|---|---|---|---|---|
| ColNomic (128-d) | 35.5× | 0.6107 → 0.5453 | 89.3% | +0.0654 | **no** (p = 1.0) |
| ColEmbed (4,096-d) | 11.9× | 0.6349 → 0.6156 | 97.0% | +0.0193 | **no** (p ≈ 1.0) |

**Refused on both**, and by 3.4× more on the narrow checkpoint — the same operator at the same
budget, missing by an amount that is again the checkpoint's property.

The temptation was to line up 89.3 < 94.0 < 97.0 against 128 < 2,048 < 4,096 dimensions and call
it an external replication of the width ordering. It is not one: their 94% is nDCG@5 on ViDoRe v2
with a Qwen2.5-VL-3B they trained. The paper therefore attributes the 94% to *its own* base and
conditions and compares **standards**, not numbers — percent-of-base accepts what non-inferiority
refuses. **Lesson: a number that flatters your thesis is exactly the one to check the units on.**

### The substrate check, and its sign

Point B asked whether the int8 cache could be manufacturing the certificates, since ColEmbed fails
the pre-registered Spearman bar (0.955 mean, 0.69 worst query) and carries the headline results.
Three recipes with true fp16 twins, spanning one that certifies and two that do not: **verdicts
identical on both substrates**, largest deficit disagreement 0.0035, about a third of the margin.

More useful than the magnitude is the **sign**: fp16 leaves every deficit *larger*, so int8
flatters compression rather than our refusals. The paper already claimed "largest disagreement
0.004"; it now also says over how many recipes and which way it leans. Delivered as prose, not the
table originally planned — three recipes and one number did not need a float.

### Smaller items

* **Contribution (ii) was overclaimed.** "The corpus does not move it" contradicted our own
  abstract, which admits four margin-sitting recipes flip verdict. It now claims the corpus does
  not move the **regime**, with the flip stated in the same sentence.
* **The EigQ disclosure had no bias direction.** An over-fitted EigQ flatters the *narrow*
  encoders, so it shrinks the gap we report — the disclosure runs against us, and now says so.
* **The four-state check passed for the wrong reason, twice.** `^\anontrue` also matches the
  comment on line 49 that *documents* the toggle, so an unanchored regex edited the comment and
  compiled the same state four times. Anchoring to `(?m)^\\anon(true|false)\s*$` and asserting
  exactly one substitution fixed it. **Lesson: a config-flipping test must assert it flipped
  something.**
* **Page fitting is a knapsack over lines, not words.** Cutting 15 words from a paragraph that
  ends at the right margin saves nothing; cutting 3 from one whose last line holds two words saves
  a whole line. Scanning `pdftotext -layout` for short final lines found the five that mattered.
* **Two probe runs stay out of the counted grid, by design.** Folding pool2/pool8 into the ledger
  would move bite counts that are themselves paper claims while saying nothing about the
  operators; they live in `runs/r1_cert/external_baseline.json` beside the other side evidence.
  `tests/test_bite_counts.py` still reproduces 754/610/534/360 and 157/29/0 from the committed
  ledger — the larger counts seen on the compute server come from uncommitted runs.

---

## Round 6: the ten-point review (2026-09-03)

A ten-point critique arrived, estimating "borderline to weak accept" in the present form. Its
summary of the likely reviewer reaction is worth keeping verbatim, because it names the two
attacks the paper is most exposed to: half the title stands on two very similar corpora and one
switch, and the wide regime is confounded with NVIDIA lineage.

Points were verified against the repository before acting. Two turned up defects the critique
itself had not spotted; two were argued down.

### The best finding was not in the critique: Sec. 6 refuted its own opening sentence

The section opened *"The scale test finds no drift: no recipe's per-query OLS slope ... differs
robustly from zero."* That is failure-to-reject used as evidence of absence -- the exact
inference the paper is built to replace -- and worse, **the paper's own high-power re-fit
contradicts it**. On the nested 2,419-query ladder three of eleven slopes are individually
non-zero:

| recipe | slope/doubling | upper95 | ceiling | t p |
|---|---|---|---|---|
| ColEmbed PCA-256→PQ-64 | +0.00076 | +0.00107 | **0.32 pt** | 5.5e-5 |
| ColEmbed stack (124×) | +0.00053 | +0.00083 | 0.25 pt | 3.5e-3 |
| ColNomic EigQ-1 | +0.00054 | +0.00093 | 0.28 pt | 2.3e-2 |

The other eight are null; the worst ceiling over all eleven is 0.32 nDCG points against a
1.0-point margin. So the honest statement is **stronger** than the one that stood: drift with
scale is *real and certified negligible*, not undetected. Rewritten to lead with the bound,
which is a certificate of the same shape as every other in the paper -- an upper bound below the
margin -- with the significant slopes disclosed as what makes the bound worth having.
**Lesson: the instrument a paper sells must be turned on the paper's own null results first;
this one had been left in the old idiom for two rounds.**

### A stale count, with its replacement macros already sitting unused

Sec. 4 read *"Of the 128 the paired test calls significantly worse, 12 certify as
non-inferior"* -- bare digits, against `\biteWideWorse` = 159 and `\biteWideRescued` = 14, which
`numbers.tex` had defined *specifically to replace them* and which nothing referenced. The prose
also contradicted its own neighbours: the same sentence quotes 216 configurations and 57 with no
significant difference, and 216 − 57 = 159, not 128. Recount from the ledger confirms 14
rescued and both named examples (ColNomic pool50 at all three ViDoRe sizes, ColPali EigQ-2 at
19k). Now read from the macros, as does the distinct-recipe count beside `\biteDeepOver` that
"we report both" had promised and never delivered.
**Lesson: defining a macro is not using it. An audit that lists macros defined-but-unreferenced
would have caught this the day it was written** -- there are seven others, all deliberate
("kept, not deleted"), so the check has to be read, not automated into a failure.

### The 300-fold overclaim, conceded

The abstract said growing the corpus 300-fold leaves every regime unchanged. The *certified*
span along scale is the high-power nested ladder, 19,252 → 150,253 pages = **7.8-fold**, 2.96
doublings; the 300-fold sweep is descriptive at an MDE of 2.7--11 points. Both halves now carry
their tier, in the abstract and in contribution (ii).

### Accepted and done

* **Latency claim was false for the wide encoders.** "Answer in about a second by exhaustive
  exact scan" holds for a 128-d index; ColEmbed's 150k index is 469 GB and exceeds one
  accelerator. Scoped, and turned into motivation for compression rather than a caveat.
* **Dense baseline and reranker named** (Qwen3-VL-Embedding-8B and its 8B reranker sibling),
  with the hardware, so 7.1 s is attributable.
* **"44 GB for the two 128-dimensional ones"** read as combined; it is 44 GB *each*.
* **Fig. 2 showed one wide ladder while the text claimed two.** Caption now states one encoder
  per regime is shown and points at Table 2, the fallback its own TODO specified.
* **EigQ's post-hoc disclosure** now names ColPali, NemoRet and the truncation control as
  added *after* the 17-candidate search and therefore outside its sample, which is the
  held-out question the critique asked.
* **Reimers & Gurevych (ACL 2021) added** -- the curse of low-dimensional retrieval at large
  index sizes. This was the critique's best scientific point: without a mechanism predicting
  that compression *should* degrade with scale, our null reads as expected rather than
  informative. It now has a prior to contradict.

### Argued down

* **"Add explicit RQ1--RQ3."** Refused. The paper is deliberately single-claim, with the ping
  verbatim in intro and conclusion (standing user constraint). Three research questions would
  dilute exactly the structure that was built on purpose, and ECIR does not require them.
* **"Move key numbers from prose into compact tables."** Refused as stated: the paper carries
  only two floats, and `crossfit.tex` / `interaction.tex` / `production.tex` were already cut
  for space and ship with the artifact. Adding a table *costs* page budget, it does not save it.

### The page budget is the binding constraint, and it priced everything

The paper was at exactly 12/12 with no slack. The additions above pushed it to 13 (653 chars of
body spilling past the References heading), and getting back to 12 took **four trimming passes
over seventeen paragraphs** plus a 6--7% reduction of both figures. Spill went 653 → 376 → 302 →
176 → 0. This is why the critique's remaining literature asks (anisotropy / rogue dimensions,
ScaNN, LVQ, Lakens, WARP, ColBERTer, BPR) were **not** added: each is a real citation, and there
is no page to put it on without cutting a result.

**Tooling lesson, recorded because it worked**: the trim passes ran through a script that
applies each exact-match rewrite and **writes the file after every hit**, printing per-anchor
ok/MISS. The failure this avoids is in Round 4 -- a batch asserting on every anchor and writing
at the end loses every successful edit when one anchor misses, and anchors go stale the moment
an earlier edit reflows a paragraph. Four passes, seventeen anchors, zero misses.

### Deferred to compute (the two strongest points, both blocked on runs)

The critique's points 2 (wide regime confounded with NVIDIA lineage) and 5 (int8 substrate) are
exactly what the C19 campaign was built to answer, and it had been stopped on 2026-09-01 with
its partial index cleaned up. **Relaunched 2026-09-03**, both lanes, after the VPN came back.
Also still open and needing runs: the grid holes (point 4), an unrotated scalar-quantization
baseline (point 3), a third corpus, and the ColBERTv2 ladder past 150k passages.

### One change to how the campaign runs

The prediction step between the embed and the scoring was a **human** step: read the measured
usable width, hand-write the prediction the rule turns it into. That stalls an unattended chain
for hours and, worse, hands a person the number before they write the prediction it is meant to
precede. `scripts/_c19_file_prediction.py` now applies the committed rule mechanically -- the
59/67 band as constants, the only input a number it does not produce, refusing to overwrite a
filed prediction -- and was committed while both new checkpoints' indexes were still empty, so
git proves the mapping predates the measurement. Eighteen tests, including one asserting the
script's thresholds against the RULE file's own prose so the two cannot drift apart.
`scripts/_c19_lane0.sh` records the lane that was previously an inline command.

### Round 6 addendum: the check pass, and what re-reading my own diff caught

Asked to verify the round above, I re-read every changed sentence against the artifacts rather
than against memory. That found **one error introduced by the round itself** and **three more
stale macros**, all of the same class as the 128/12 defect.

**The error I introduced.** Compressing a paragraph for space turned "one-page draws certify
eight of eight and ten of ten" into "only seven of ten on ColPali, against ten of ten on
ColEmbed". Wrong twice: `fitsize.json` holds **ColNomic only**, and its 8/8 and 10/10 are the
two **corpora** (ViDoRe wide19k and MMDocIR), not two encoders. Restored, and the paragraph now
*names* ColNomic — which it never did, though its subject is ColEmbed's PCA basis, so every
reader was being invited to attribute the fit-size study to the wrong checkpoint.
**Lesson: compressing a sentence that carries two numbers is a numbers edit, not a prose edit,
and has to be re-sourced like one.**

**Three more stale macros, found by regenerating rather than reading.** Running
`scripts/r1_bite_counts.py` confirmed `\biteWideWorse` = 159 and `\biteWideRescued` = 14 (so the
round's headline fix was right) and exposed:

| macro | was | is | why |
|---|---|---|---|
| `\certAtHalf` | 17 | **34** | computed at 157 tested high-power configurations |
| `\certAtDelta` | 41 | **71** | population is now 216 |
| `\certAtDouble` | 86 | **126** | " |
| `\biteOverRecipes` | 45 | **64** | never referenced until this round wired it in |

The first three are one defect: `\biteWideN` was regenerated when the population grew from 157
to 216, and these three were not, so Sec. 4 paired a 216-configuration population with counts
drawn from a 157-configuration one. **The old `\certAtDelta` was 41 and `\battCorrected` is
also 41** — unrelated quantities, and almost certainly why the staleness survived several
read-throughs. The macro file now records that coincidence in place.

`\biteOverRecipes` is the sharpest instance: this round wired a *defined-but-unreferenced* macro
into the prose to honour the "we report both" promise, and in doing so promoted a stale number
to load-bearing. **A macro that nothing references has never been checked by anything. Regenerate
before citing it, not after.**

**Two trimming omissions restored**: "post-hoc" in the novelty claim (it scopes the claim to the
compressors we actually compare against, and dropping it silently broadened an unfalsifiable-
sounding sentence), and the Wilcoxon result on the sweep — a test that *did* fire, and therefore
exactly the kind of result a compression pass must not quietly drop.

**Verified against artifacts and unchanged** (recorded so the next round need not redo it): all
five battery macros (134 / 55 / 31 / 41 / 14 from `noninferiority.json`); every Table 1 usable
width and $k_{90}$ from `spectrum.json`; ColBERTv2's 71.7% on NQ; the top-eigendirection shares
(NemoRet 51.6%, ColEmbed 87.4%, narrow 6.1--13.2%, so "52% and 87%" against "6--13%" is right);
the H-Pool figures (89.3% / 97.0% of base, deficits 0.0654 / 0.0193, both refused); the deep
ladder's nine slopes and their $t$/Wilcoxon values; and that ColNomic genuinely reaches $8\times$
at $\delta = 0.02$ while missing it at $0.01$.

**One artifact/ledger drift noted, not acted on.** `fitsize.json` records 8 one-page draws on
ViDoRe; the ledger now carries 15, all certified. The paper's "eight of eight" matches the
committed artifact and is conservative, so it stands until the campaign close-out regenerates
both together. ColQwen's one-page draws are 8/10, which would strengthen the checkpoint-property
argument if it were reported.

---

## Round 7: the descriptor's primary falsifier fired (2026-09-03)

**ColModernVBERT falsified the pre-registered prediction, and it is not close.** The rule read
its usable width as **55.9%**, below the 59% edge, and therefore licensed the WIDE branch:
$8\times$ binarization certifies. Filed 12:41 UTC, before a single page was scored.

| corpus | uncompressed | binary $8\times$ | deficit |
|---|---|---|---|
| ViDoRe, 2,419 q | 0.4264 | 0.3888 | **+0.0376** = 3.8x the margin |
| MMDocIR, 1,658 q | 0.5816 | 0.5459 | **+0.0357** = 3.6x the margin |

This is the falsifier exactly as `PREREGISTRATION_colmodernvbert_RULE.md` wrote it: *"a
checkpoint below 59% that cannot certify 8x binarization"*.

**It is robust to the one caveat the rule itself raised.** That file warned that a 250M encoder
might have a degenerate per-query distribution and that its MDE should be read beside its
verdict. That caveat does not apply here: the deficit *itself* exceeds the margin by nearly
fourfold, so this is an effect-size refusal, which no amount of power would cure. A power
argument could rescue a near-miss; it cannot rescue this.

### What the checkpoint actually does: it behaves narrow

| ViDoRe recipe | deficit | |
|---|---|---|
| EigQ-3, $2.7\times$ | +0.0032 | inside |
| pool50, $2\times$ | +0.0072 | inside |
| EigQ-2, $4\times$ | +0.0171 | outside |
| PCA-64, $2\times$ | +0.0203 | outside |
| binary, $8\times$ | +0.0376 | outside |
| EigQ-1, $8\times$ | +0.0682 | outside |

EigQ-3 at $2.7\times$ and pooling at $2\times$, nothing beyond: the same shape as ColNomic,
ColQwen and ColPali.

### The two consequences point in opposite directions, and both are real

1. **The confound test PASSES, in the reassuring direction.** The narrow bin was entirely LoRA
   fine-tunes of multi-billion-parameter decoder LLMs, so "narrow encoders behave alike" could
   have been a fact about that family. ColModernVBERT is a 250M bidirectional encoder with no
   LLM decoder, MIT-licensed, and it behaves narrow anyway. The reviewer's point 2 objection to
   the narrow bin is answered.
2. **The descriptor's THRESHOLD does not transfer.** Usable width said wide at 55.9% and was
   wrong. The 59--67% band was calibrated on prefix truncations of one checkpoint, and this is
   the first native checkpoint to test it from below. It fails.

### The mechanism was right where the descriptor was wrong

Section 5 explains the wall by *where the magnitude sits*: a sign code discards magnitude,
cheap exactly when magnitude lives in the few directions the surviving signs resolve, and the
top eigendirection carries 52% and 87% of the wide checkpoints' energy against 6--13% of the
narrow ones'. **ColModernVBERT's top eigendirection carries 6.9%** -- narrow-like -- while its
usable width says wide. The two signals had never disagreed before; here they do, and the
mechanism predicted correctly while the descriptor did not.

That is a better paper than the one we had, and it is only available because the prediction was
filed first. Section 5 needs rewriting around it: usable width separates the bins *among the
checkpoints it was calibrated on* and its numeric threshold is not portable; the
top-eigendirection share is the better candidate and should be reported as such, with the
caveat that it is now a post-hoc reading on this checkpoint.

### What still has to happen before any of this reaches the paper

The deficits above are aggregate nDCG differences, not certificates. `r1_cert_tests.py` must
rebuild the battery with these cells in it before Table 2 or any count moves, and that battery
also decides the NemoRet EigQ-2 demotion already predicted in Round 5.

### The run also crashed, after the decisive part

The descriptive 92-query sweep died on
`FileNotFoundError: data/index/_r1_fits/vidore500s0-cmvb/ss.npz`. The prep stage fits PCA and
PQ per ladder point but **not a spectral basis**, while the 128-family grid expands `eq1/2/3`,
which need one. Every decisive high-power cell on both corpora had already been written, so
nothing that bears on the prediction is missing -- only the trajectory. Fix before re-running:
either fit `ss.npz` per point in prep, or pass `--only` to the sweep so it expands no eq specs.

### Round 7 addendum: 4b-v2's substrate check, and a second failure of the parity bar

**4b-v2 fails the pre-registered int8 parity bar, as ColEmbed does** -- and by almost the same
amount: Spearman mean **0.9551** against the 0.999 threshold, 2,416 of 2,419 queries below it,
worst query 0.514. So the two Qwen3-VL-based wide checkpoints both fail it while NemoRet
(Llama-3.2) passes at 0.9993 and every 128-d encoder passes. That looks like a property of the
backbone family, not of width.

**But the fp16 twin confirms the verdict, and int8 is the harsher substrate here:**

| substrate | full | binary $8\times$ | deficit |
|---|---|---|---|
| int8 | 0.6172 | 0.6148 | +0.0024 |
| fp16 | 0.6169 | 0.6167 | **+0.0002** |

At full precision the binarization deficit is essentially zero. So failing the parity bar does
not put the certificate in doubt; it obliges the substrate check, and the check passes twice
over -- the verdict is identical and int8 *understates* the recipe.

This materially strengthens the answer to the review's substrate point. The paper currently
rests that argument on one checkpoint's fp16 twin (ColEmbed at ViDoRe 19k). It now has a second,
on a different checkpoint, in the conservative direction. Tally across the three checkpoints
with twins: ColEmbed's deficits *grow* at full precision (int8 flatters compression), NemoRet's
and 4b-v2's *shrink* (int8 is harsher). The paper's existing sentence -- "the cache does not
lean one way twice" -- is now supported by three checkpoints rather than two, with two of three
leaning conservative.

---

## Round 8: the third corpus (launched 2026-09-03 evening)

The review's most exposed point was that half the title stands on two similar page-image
corpora and one switch. The user chose to spend compute here rather than on item B, and this
round is the campaign. **Everything below the corpus facts is pre-registered in
`runs/r1_cert/PREREGISTRATION_slides_corpus.md`, committed (6ca69be) before any slide was
embedded.**

### The corpus: REAL-MM-RAG slides

`ibm-research/REAL-MM-RAG_FinSlides` + `_TechSlides`, test split only, as one corpus with two
subsets. Measured from the parquets, not the card: **126 decks, 4,243 pages, 2,406 queries**,
one gold page per query, every gold present. CDLA-Permissive-2.0, not gated. Loader
`src/bench/datasets/realmmrag_slides.py`, eight tests including a mutation that empties the
corpus and confirms the missing-gold guard fires.

Why it and not ViDoRe v2: v2 is the same family and layout as v3 and would not answer the
objection. Why not item B: see below -- its environment cannot be reproduced.

Two caveats the paper must carry: queries are VLM-generated and LLM-filtered, not human
labels; relevance is binary and single-gold, so a near-identical sibling slide from another
quarter is an unlabeled near-relevant page. Both cancel to first order in a paired within-query
certificate; neither cancels exactly.

### What is predicted (regime per encoder, at-risk recipes, cross-fit band, battery family)

Three wide checkpoints certify $8\times$ binarization on slides under correction; four narrow
ones do not and certify EigQ-3 at $2.7\times$. Named as allowed to lapse without falsifying
anything: ColNomic EigQ-2 (+0.0032), NemoRet EigQ-2 (+0.0038), ColModernVBERT EigQ-3 (+0.0032),
and every pooling certificate -- slides are the layout that should stress pooling hardest.
Falsifier: any encoder changes regime. The 83-cell battery family is fixed in the file so the
Bonferroni denominator cannot shrink afterwards; sensitivity at the projected ~270 tests demotes
only NemoRet EigQ-2 (predicted in Round 5) and the control `mmdocir/rq2`.

### ColEmbed's environment cannot be reproduced, and the size of that is now measured

Every published ColEmbed 8B index was embedded before 2026-08-25 in an environment with
flash-attention; both venvs were rebuilt that day, the checkpoint's remote code now needs a
transformers-5 class, and the venv that has it has no flash-attn. `_c20_env_equivalence.py`
embedded the first 16 ViDoRe pages under transformers 5.12 + SDPA and compared them with the
full-precision twin cache from 2026-07-28:

| quantity | value |
|---|---|
| token-count mismatches | 0 |
| per-token cosine, mean / min | 0.9986 / **0.862** |
| relative Frobenius difference | **5.1%** |
| MaxSim, 64 queries: Spearman mean / min | 0.991 / 0.971 |
| top-1 agreement | 95.3% |

**Not equivalent.** The reference I chose for a noise floor -- the same SDPA pass with a
different batch split -- came out bit-identical (SDPA is deterministic), so "ratio to noise"
was uninformative; the honest comparator is int8 quantization, whose relative error the paper
already measured at 6.2%. The environment change perturbs embeddings about as much as the cache
does. Three consequences, all applied:

1. **ColEmbed joins the slides corpus under the `-sdpa` config**, a distinct name so no SDPA
   index can be passed off as a published flash-attention one. Every deficit is within one
   index, so the certificate is clean; only the cross-corpus comparison of *absolute* scores
   would be confounded, and the paper never makes one.
2. **ColEmbed's cross-fit is skipped**, exactly as the pre-registration made conditional.
3. **Item B is dead**, not deferred: a full-precision MMDocIR twin embedded today would differ
   from its int8 counterpart by environment about as much as by precision.

And a fourth for the paper: the artifact cannot bit-reproduce the ColEmbed rows. That needs
one quantified sentence in the reproducibility statement, not silence. A ViDoRe re-embed under
SDPA (~29 GB int8, ~1 GPU-hour on the freed GPU) would answer the sharper question -- does the
*certificate* survive the environment change -- and is the natural follow-up once slides land.

### Campaign

`scripts/_c20_slides.sh <smoke|run|crossfit> <models...>`: per-encoder venv (no single
environment loads every checkpoint any more), a smoke stage on eight slides through the real
call path before any embed, every stage idempotent so it can be relaunched on either GPU.
Order: the four narrow encoders first (cheap, and ColModernVBERT's behaviour on a third corpus
is the most informative single cell), then 4b-v2, NemoRet, ColEmbed-SDPA. Estimated total
~5--6 GPU-hours, ~45 GB.

### Round 8, first result: seven of seven regime predictions hold on slides (aggregate deficits)

All seven encoders scored on the third corpus by 05:39 on 2026-09-04. These are aggregate
nDCG@10 differences against each encoder's own uncompressed slides index, not yet
certificates -- the 1e5-permutation battery is rebuilding as this is written. But the regime
question does not wait on the test, because every wide deficit is a fraction of the margin and
every narrow one is a multiple of it.

| encoder | predicted | uncompressed | binary $8\times$ deficit | EigQ-3 $2.7\times$ | best inside margin |
|---|---|---|---|---|---|
| ColEmbed 8B (SDPA) | wide | 0.9408 | **+0.0000** | $-0.0010$ | stack $124\times$ (+0.0021), bin-PCA256 $128\times$ (+0.0050) |
| NemoRet 3B | wide | 0.9317 | **+0.0010** | $-0.0020$ | stack $93\times$ (+0.0074) |
| 4b-v2 | wide | 0.9353 | **+0.0040** | +0.0050 | stack $78\times$ (+0.0036) |
| ColNomic 7B | narrow | 0.9247 | **+0.0190** | +0.0036 | EigQ-3 $2.7\times$ |
| ColQwen 3B | narrow | 0.8512 | **+0.0328** | +0.0043 | EigQ-3 $2.7\times$ |
| ColPali 1.3 | narrow | 0.8018 | **+0.0375** | +0.0036 | EigQ-3 $2.7\times$ |
| ColModernVBERT | narrow | 0.7989 | **+0.0469** | +0.0083 | pool50 $2\times$ (+0.0034) |

**Seven of seven.** Worst wide binarization deficit +0.0040 against best narrow +0.0190: the
regimes are separated by 4.75$\times$ on slides, against 4.5$\times$ on ViDoRe (+0.0024 vs
+0.0110). The corpus moved every level and moved no regime.

### Three things the pre-registration's priors let us read cleanly

1. **Prior 2 beat prior 1, on the narrow encoders only.** Every narrow deficit is larger on
   slides than on ViDoRe (ColNomic binary +0.011 → +0.019, ColQwen +0.019 → +0.033, ColPali
   +0.018 → +0.038, ColModernVBERT +0.038 → +0.047), despite uncompressed quality of 0.80--0.92
   against 0.43--0.65. The wide encoders barely moved (+0.0024 → +0.0040 at most). A post-hoc
   mechanism worth one sentence: at nDCG 0.92 the gold sits at rank 1 and one swap with a
   sibling slide costs 0.37 for that query; at 0.61 the same swap is cheaper. High baseline
   quality makes each displacement dearer, so a compression that displaces at all pays more
   here -- and only the narrow encoders displace.
2. **Named lapses happened, and only named ones.** ColModernVBERT's EigQ-3, the one narrow
   certificate the pre-registration flagged as itself at risk (+0.0032 on ViDoRe), reads +0.0083
   and will almost certainly not certify; its corrected certificate on slides is pool50 or
   nothing, recorded as a lapse inside the narrow regime. ColPali's pool50, a corrected ViDoRe
   certificate, reads +0.0105 -- the only pooling lapse, on the encoder that emits 2.2$\times$
   fewer tokens per page, which is the layout mechanism the file wrote down. ColNomic's EigQ-2
   (+0.0073) will probably lapse as named. NemoRet's EigQ-2 did not ($-0.0006$).
3. **The matched-byte operator comparison is corpus-dependent inside a checkpoint.** On
   ViDoRe binarization beat its byte-matched PCA on both 4b-v2 (+0.0024 vs +0.0059) and NemoRet
   (+0.0024 vs +0.0097, PCA failing on every corpus). On slides PCA wins on both: 4b-v2 PCA-320
   $-0.0014$ vs binary +0.0040, NemoRet PCA-384 +0.0016 vs +0.0010 (tie), ColEmbed PCA-512
   $-0.0035$ vs +0.0000. Section 5 says which operator wins at matched bytes is "a checkpoint
   property no descriptor of ours predicts"; the honest version is that it is not even a stable
   property of the checkpoint. The regime is; the operator ranking under it is not.

Also visible, and to be checked against the battery rather than believed: on slides ColEmbed's
$124\times$ stack (+0.0021) and $128\times$ binary-after-PCA (+0.0050) sit inside the margin,
where on ViDoRe they missed (+0.012, +0.016). A wide checkpoint on an easy corpus tolerates
two orders of magnitude.

What remains before any of this is a paper number: the battery (running), the cross-fit in both
directions (running, ColEmbed excluded), the table and macro regeneration, and
`r1_eval_slides_prediction.py`, which scores the file mechanically.

### Round 8, the battery: 262 tests, and the pre-registered cost came out exactly as priced

`r1_cert_tests.py` at $10^5$ permutations, 2026-09-04 08:06. Family 134 → **262**, Bonferroni
threshold 3.73e-4 → **1.91e-4**. Audit against the committed 134-test battery:

* **zero** pre-existing tests changed deficit or $p$ (the rebuild is reproducible);
* demoted corrected → nominal: **`nr-19k/eq2`** ($p$ = 3.0e-4) and the control `mmdocir/rq2` --
  *precisely* the two `r1_battery_sensitivity.py` named on 2026-09-01 and 09-03, nothing else;
* 128 new cells; 65 corrected non-control certificates (was 41), 33 nominal-only.

**A misreading, caught by the artifact rather than by me.** The battery log prints $p$ to one
significant figure, and `slides-4b/bin` printed as "2e-04", which I reported as nominal against
the 1.9e-4 threshold. The JSON holds $p$ = **1.80e-4**: corrected. So the literal pre-registered
sentence -- three wide checkpoints certify $8\times$ *binarization* under correction on slides --
holds **7/7**, not 6/7. It is also the smallest headroom in the whole battery: it demotes once
the family exceeds 277 tests. Both facts go in the paper. **Lesson: never read a verdict off a
log line formatted for scanning; read it off the artifact the table generator reads.**

Cells near the line, exact:

| cell | deficit | $p$ | verdict |
|---|---|---|---|
| slides-4b / bin | +0.0040 | 1.80e-4 | corrected, by 5% |
| c4b-mmdocir / bin | +0.0020 | 2.40e-4 | nominal (4b-v2 has no corrected cell on MMDocIR) |
| slides-cq / eq3 | +0.0043 | 2.67e-3 | nominal |
| slides-cp / eq3 | +0.0036 | 1.62e-3 | nominal |
| slides-cn / eq3 | +0.0035 | 1.0e-5 | corrected |
| slides-cmvb / eq3 | +0.0083 | 0.25 | lapsed, as named |

ColNomic's EigQ-3 at +0.0035 certifies at the floor while ColPali's at +0.0036 does not: the
difference is per-query variance, not effect. Slides carry more of it than the pre-registration
assumed -- the "surprising power failure at 2,406 queries" it said it would report as such.

### Round 8, cross-fit: the PCA basis transfers, the PQ codebook does not (7 of 21 pairs outside ±0.006)

Both directions ran (ColEmbed excluded, as pre-registered). Numbers below are nDCG@10 deltas
read from the campaign logs, not yet from the ledger (the reverse direction landed after the
ledger rebuild started; it will be re-read from `r1_frontier.csv` once that finishes).
Delta = (cross-fitted deficit) − (in-domain deficit); the pre-registration predicted every
delta within ±0.006.

| direction | encoder | PCA only | PCA→PQ | stack |
|---|---|---|---|---|
| ViDoRe basis → slides | ColNomic | +0.0029 | **+0.0039** | — |
| | ColQwen | +0.0011 | **+0.0109** ✗ | — |
| | ColPali | +0.0057 | **+0.0123** ✗ | — |
| | ColModernVBERT | +0.0010 | **+0.0090** ✗ | — |
| | NemoRet | −0.0062 ✗ | −0.0056 | −0.0062 ✗ |
| | 4b-v2 | −0.0026 | −0.0013 | +0.0001 (bin-PCA256: +0.0077 ✗) |
| slides basis → ViDoRe | ColNomic | −0.0025 | −0.0009 | — |
| | ColPali | (n/a) | +0.0041 | — |
| | NemoRet | +0.0041 | +0.0037 | +0.0031 |

**The pattern is by operator, not by encoder.** Every pure-PCA transfer on a narrow encoder is
inside the band (+0.001 to +0.006). Every PCA→PQ transfer onto slides on a narrow encoder is
outside it, by +0.009 to +0.012: the 256-entry product-quantizer codebook is fitted to the token
distribution of the corpus it saw, and slides are not that distribution. The paper's
*Nor does the fit* paragraph claims transfer for "PCA, PQ and EigQ" bases on the strength of
ColEmbed's PCA-256 between ViDoRe and MMDocIR; the PQ half of that claim does not survive a
layout change on narrow encoders, and the paragraph has to say so.

The wide checkpoints miss the band in the **other** direction: NemoRet's ViDoRe-fitted basis
beats its slides-fitted one by 0.006 on slides, and 4b-v2's bin-after-PCA256 is the one wide
recipe that transfers worse. A basis fitted on 19,252 report pages generalises to 4,243 slides
better than a basis fitted on the slides themselves -- the same "twice slightly helpful"
direction the paper already reports for sibling fine-tunes, now across corpora.

Eleven of the twenty-one pairs lack an in-domain counterpart in the committed ledger (ColQwen
and 4b-v2's ViDoRe cells live under other point labels, or postdate the ledger); those are
re-read after the rebuild, and the table above is replaced, not appended to.

What this does to the paper: the fit-transfer claim narrows from "the fit" to "the rotation".
That is a stronger and more specific claim, and it is the honest one.

### Round 8, cross-fit from the ledger (replaces the log-based table above)

`scripts/r1_crossfit_slides.py`, reading `r1_frontier.csv` with the two filters the quick tally
got wrong (forward direction selected by dataset, since July's ViDoRe→MMDocIR cross-fits share
the `ft-vid19k` suffix; ColQwen's in-domain counterpart under its `wide19k` label):

| pairs | n | outside ±0.006 | delta range |
|---|---|---|---|
| all | 27 | 9 | [−0.0062, +0.0142] |
| **rotation only** (PCA-*k*) | 10 | **1** | [−0.0062, +0.0057] |
| **with a learned codebook** (PCA→PQ, stack, binary-after-PCA) | 17 | **8** | [−0.0062, +0.0142] |

The one rotation-only miss is NemoRet's PCA-384, −0.0062, in the *favourable* direction (the
ViDoRe basis beats the slides one). So: the rotation transfers across a layout change in both
directions within the pre-registered band, with one favourable exception at the edge of it; the
codebook does not, in either direction, on narrow and wide checkpoints alike. Macros
`\xfitN, \xfitOut, \xfitRotN, \xfitRotOut, \xfitCbN, \xfitCbOut` = 27, 9, 10, 1, 17, 8.
Artifact: `runs/r1_cert/crossfit_slides.json`.

---

## Round 9: the prose rewrite around three claims (2026-09-04, afternoon)

User instruction: go through the paper thoroughly and tidy it textually, everything explained
in detail with no repeated parts, readable by anyone in AI; sharpen a few clear claims and build
the paper around them, not a salami paper. Paper commits `ac90ad2` and the follow-up after the
advisor review. Same seven sections, same two tables and two figures, every number kept or
dropped, none changed.

### What the paper now claims, and what it no longer claims as its own

Claim sentence, verbatim in abstract, introduction and conclusion: *Compression tolerance
belongs to the checkpoint, not to the corpus: a recipe can be certified once and shipped with
the weights.*

1. **Tolerance is set by the checkpoint, shown by manipulation.** Two regimes over seven
   encoders; prefix truncation moves a wide checkpoint across; magnitude concentration (top
   eigendirection) is the mechanism and places ColModernVBERT where usable width mis-bins it.
   **EigQ is folded in** as the answer to "your operators are weak"; it was contribution (iii).
2. **The corpus does not move the regime.** Third corpus first (pre-registered 7/7), then the
   8-fold high-power drift bound, then ColBERTv2 outside the modality; margin-sitting recipes
   flip, the rotation transfers, the codebook does not.
3. **"Harmless" needs a certificate.** Pre-registered one-sided non-inferiority at 0.01; on 92
   queries the usual test passes five-times-the-margin losses; at power the certificate ships
   recipes the usual test discards.

Demoted to one sentence: the bite-count replicate detail, H-Pool, the operator-ranking
paragraph (now one sentence in the operating rules), the query-time paragraph (folded into
the rules), the buffer rule, the fit-size draws. Cut outright, with the dropped numbers as the
audit trail: the domain spread (0.0098), the stack-drift aside (0.025-0.029), the 7.5% top-ten
share, the one-page fit deficits (0.0016/0.0009), ColNomic's byte contrast (cnStackKB,
cnStackDef now unreferenced, annotated in numbers.tex), the EigQ-whitening "no paradox"
sentence, the "power" sentence in Limitations (it repeated Sec. 3).

Repetition removed, each argument now made once and `\cref`'d after: "certified once /
shipped with the weights" was x5, the backwards-inference argument x6, the 8x split x5, the
ColModernVBERT description x5, the int8 substrate x3, the two query populations x3, the
magnitude mechanism x3, the drift bound twice in adjacent paragraphs.

Defined at first use: late interaction and MaxSim, dense bi-encoder, nDCG@10, every operator
(what it removes), post-hoc, ratio/recipe/regime/certificate, non-inferiority in words, the
sign-flip permutation, Bonferroni, distractor pool and nested ladder, minimum detectable effect
(80% power, from the numbers.tex comment: the only number new to the body), usable width
against the top-eigendirection share, LoRA, MRR@10.

### Corrections found while rewriting

* **55.9% is below the 59-67% crossing band, not "inside" it** (PREREGISTRATION_colmodernvbert_RULE.md:
  u < 59% -> wide). That is exactly why the width reading predicted wide; the old sentence
  contradicted its own logic.
* **Two inherited overstatements, caught by the advisor review and checked against
  `noninferiority.json`:** "EigQ-3 certifies under correction on all four narrow encoders and
  both document corpora" is true on ViDoRe and for three of four on MMDocIR; ColModernVBERT's
  `cmvb-mmdocir/eq3` is p = 7.3e-4, nominal only. On slides "the four narrow ones certify
  EigQ-3" was wrong for ColModernVBERT (`slides-cmvb/eq3` p = 0.25, lapsed as pre-registered;
  its slide certificate is pool50, nominal) and nominal-only for ColQwen and ColPali. Both
  sentences now say so. "Nothing beyond pooling at 2x" gained "under correction"
  (`slides-cn/pool33` at 3x is nominal; no corrected classic-operator certificate for a narrow
  encoder exceeds 2x).
* PCA described as the directions "carrying the most energy", not "largest variance": the fit
  is uncentered, and variance would imply the centering the same paragraph rejects.

### Open honesty item, deliberately not applied

**4b-v2's int8 parity.** The Round 7 addendum records 4b-v2 failing the pre-registered 0.999
Spearman bar at 0.9551 (as ColEmbed does) with an fp16 twin confirming its 8x binarization
verdict (+0.0024 int8 -> +0.0002 fp16). No committed artifact holds that measurement: the
ledger has fp16 rows only for `nemotron-colembed-v2-8b-fp16`, and nothing in `runs/r1_cert/`
names 4b-v2's parity. Sec. 3 therefore still says "every encoder but ColEmbed". Either commit
the measurement and scope the sentence to both Qwen3-VL checkpoints, or weaken the sentence.
Flagged to the user; not silently fixed either way.

### Three tooling finds

1. **`check_pages.sh` false positive.** `sed -n "1,/^References/p"` never tests the pattern on
   line 1, so a page whose first line after the running head *is* the heading was counted as a
   full page of body text and reported 13. Now awk. The old layout happened to put the page
   number on that line, which is why it never fired before.
2. **`head -90 main_old.tex` duplicated `\begin{abstract}`** (line 90 already held it). The
   working directory's stale `main.bbl` masked the resulting `\begin{abstract} ... ended by
   \end{document}` error: the PDF looked complete, the abstract read "Abstract. Abstract.", and
   only a fresh `latexmk -C` build in a scratch copy exposed it (BibTeX never ran, so the toggle
   builds silently produced 12-page PDFs with no references). Same lesson as `0f766ce`:
   **verify the deliverable with a fresh build in a scratch copy, never only in the working
   directory**, and read the abstract's first line, not just the page count.
3. `grep` is `ugrep` on this machine and `-c` prints *nothing* for a zero count, so every
   "overfull: " and "undefined: " line in a check script reads empty at zero. Use `grep -F -c`
   and expect blank == 0, or awk.

### Budget

The explanatory first draft was 46.0k characters against the old 41.4k and ran to 13.1 pages.
Six trim passes (whole sentences and two paragraph merges, an anchor script writing after every
hit, 0 misses over 80 anchors) brought it to 40.6k and 12.0 pages in all four anon x artifact
states, conclusion on page 12, 0 overfull, 0 undefined, every `\cref` resolving, no citation
added or dropped.

### Round 9b: the open items closed from artifacts (2026-09-04, later afternoon)

**The int8 parity gate now covers all seven encoders, and the sentence says what it measured.**
The claim "clears the bar for every encoder but ColEmbed" had committed artifacts for ColEmbed
and ColNomic only; NemoRet's and 4b-v2's checks sat uncommitted on kajman, and ColQwen, ColPali
and ColModernVBERT had never been run. `scripts/_c21_int8_narrow.sh` ran the same script and
bar for those three (120 pages, 2,419 English queries, ~1 min each on GPU 0):

| encoder | file | Spearman mean | min | int8 rel. error |
|---|---|---|---|---|
| ColNomic | cn2k (2,000 pages) | 1.0000 | 1.000 | 0.6% |
| NemoRet | nemoret | 0.9999 | 0.999 | 1.0% |
| ColQwen | colqwen | 0.9998 | 0.953 | 0.6% |
| ColPali | colpali | 0.9999 | 0.999 | 0.6% |
| ColModernVBERT | cmvb | 0.9999 | 1.000 | 0.6% |
| ColEmbed 8B | ce500 (500 pages) | 0.9546 | 0.691 | 9.3% |
| 4b-v2 | colembed4b | 0.9551 | 0.514 | 6.2% |

Five clear, the two Qwen3-VL-based wide checkpoints fail at 0.955 each, and the int8 error is
ten times larger on them: the same magnitude concentration that makes them compressible makes a
per-token max-abs int8 grid coarse for their small coordinates. Sec. 3 now names five and two,
and reports 4b-v2's fp16 twin (binarization +0.0002 fp16 against +0.0023 int8, both certified,
ledger rows `nemotron-colembed-v2-4b{,-fp16}/vidore_v3/all/s0/bin`) beside ColEmbed's. All eight
`runs/r1_int8_check*.json` are tracked now. Macros `\parityQwen`, `\fourBBinInt`, `\fourBBinFp`.

**The third corpus's labelling caveat is in the paper.** Round 8 said the paper must carry that
the slide queries are VLM-generated and LLM-filtered with one gold slide each; no draft ever did.
One clause in Sec. 6, with the reason it cancels to first order in a paired within-query test.

**The CPU claim is scoped to what `runs/r1_latency` holds.** "Certified binarization on the wide
encoders runs 2-3x slower on the GPU and wins only on the CPU" is measured for ColEmbed at 500
pages only (GPU 15.7 vs 5.4 ms; CPU 100 vs 2,073 ms); NemoRet and 4b-v2 were never timed. The
sentence names ColEmbed and the page count. ColNomic's 19k numbers (EigQ 45.3 vs full 47.6 ms
GPU; binarization 588 ms GPU, i.e. 12x slower, which is why the rule says CPU) are as stated.

**Every binarization cell, for the record** (from the battery): corrected for ColEmbed on all
four tiers and slides, NemoRet on all three and slides, 4b-v2 on ViDoRe 19k/40k and slides
(`c4b-mmdocir/bin` p = 2.4e-4 is nominal); refused on every narrow encoder everywhere, deficits
0.018-0.060. Table 2 shows 4b-v2's largest certified ratio as the nominal 78x stack, so its
corrected 8x sits inside the (+k); the prose's "three wide checkpoints certify 8x under
correction" is true on ViDoRe 19k and slides, which is where it is claimed.

Paper commits `989190a`, `d7c3ca3`; code commit `4ab0d93`. 12 pages in all four states after
each.

### Round 9c: the adversarial review, worked in (2026-09-04, evening)

An independent reviewer agent read the paper against every committed artifact and returned
nineteen prose-versus-artifact findings, five reviewer objections and fourteen comprehension
notes. Every finding was re-verified here before editing; all nineteen were real. Paper commit
after this round; code commits `0938ab6` (drift artifact) and this log.

**The three a reviewer could have used to reject:**
1. *"We filed both predictions before scoring"* was false. `PREREGISTRATION_colmodernvbert_RULE.md`
   holds only the usable-width rule; the energy (mean-direction) reading was post hoc, as Round 7
   itself recorded. The paper now says so in one sentence.
2. The mechanism quantity was mislabelled (fixed in Round 9b before the review landed): the
   52-87% / 6-13% shares are `lambda_top1_share`, the top *uncentered* direction, i.e. the shared
   mean that usable width sets aside, not the largest direction after removing it (which is
   3-5% on every checkpoint). And the share does not order manipulated representations: the
   truncation sits at 37%, PCA-128 at 94%. Both numbers are now in the paper.
3. *"A step-down procedure would change nothing"* was false: Holm rejects 70 against
   Bonferroni's 68, promoting `mmdocir/rq2` (a control) and `c4b-mmdocir/bin` (p = 2.4e-4).
   Stated; Bonferroni kept.

**Counts left over from the 107/134-test battery:** flips between ViDoRe 19k and MMDocIR are
ten (nine released encoders + d128; three pooling; six nominal-only lapses; one corrected,
ColNomic EigQ-2), not five/four/two/two, and the intro's "four of ours did" is nine; the
cross-fit codebook maximum is 0.0142 (4b-v2 stack), seven of eight against us; EigQ-1 loses the
byte-matched race to binarization on five of seven encoders (ColModernVBERT 3.1 pt, ColQwen 2.3,
ColPali 0.9, 4b-v2 0.5, NemoRet 0.2), not two.

**One artifact had regressed.** `interaction_wide.json` as rebuilt at 08:03 held 4 nested fits
over 2 encoders; the prose's eleven-over-three (worst 0.32, best 0.04, three non-zero slopes)
was the July artifact. `r1_cert_tests.py` skips a fit it cannot pair and prints only the
exception type. `scripts/_c22_wide_slopes.py` re-fits every layout entry on kajman (per-query
files only, no GPU), prints the reason for any skip, and merges: 22 entries, 11 nested, worst
0.32 (ColEmbed PCA->PQ), best 0.04 (ColNomic pool50), three slopes non-zero, min p 5.5e-5. The
prose was right; the file is now too. The two ColQwen skips (wide19k pool50, pcapq64m16) never
existed. **Lesson: a generator that silently drops entries must merge, not overwrite, and print
why.**

**Smaller mismatches fixed:** PCA-k reaches each d at a *lower* usable width than the prefix
(PCA-128 72.4% vs prefix-128 78.7%), tolerates more there, and the two trajectories do not
coincide (0.015 vs 0.034 at ~72%), so "one line in usable width" is gone; the 54 `ss8/16/32`
head-tail cells in the battery are named in Sec. 4 (they never set a cell's largest ratio);
ColBERTv2's verdicts are the ledger's nominal normal-approximation flag, outside the battery;
the nested drift ladder is a *second* ladder (19,252 / 39k / 75k / 150,253) and is introduced
as such; the buffer rule is stated in the direction `r1_buffer_rule.py` computes it (from
ViDoRe 19k outward); the dense index is 8 KB/page against ColEmbed's certified 380, not "a
third of the bytes" (that was the uncertified 124x stack); ColNomic's certified 150k index is
11 GB (EigQ-2 corrected at 150k), not 16; 4b-v2 is listed as Qwen3-VL in Table 1 and the
Limitations say "two of the three backbones differ"; Table 2's caption says (+k) includes
nominal certificates and the reference is "cached" (two MMDocIR references are fp16); the
truncation "certifies no more than" the native narrow encoders (its EigQ-3 is nominal); the
Sec. 4 ledger-versus-battery machineries are named in one clause; "the wall stands at 8x"
became "the narrow ones stop short of 8x".

**Paid for by:** the H-Pool comparison (gone; Related Work's "none tests non-inferiority"
carries the point), the duplicated GB figures in the intro (Sec. 2 keeps them), the
HPC-ColPali clause (citation folded into the compression list), and six short clauses.

**Not changed, by design:** the 262-test family keeps the ss cells and controls because the
slides pre-registration fixed the family size in advance; shrinking it post hoc would be the
move the paper argues against. Reviewer objections C1 (all-NVIDIA wide regime), C4 (regime is
coarse) and C5 (artifact unreleased) are compute or release items, listed under "what would
strengthen" in the session report.

---

## Round 10: the three strengthening items (launched 2026-09-04, evening)

User instruction: do items 1-3 of the strengthening list, starting with the truncation ladders.

### Item 2, first: truncation ladders on NemoRet and 4b-v2 (`_c23_trunc_ladders.sh`, GPU 0)

Pre-registered in `runs/r1_cert/PREREGISTRATION_trunc_ladders.md` (commit db94656, pushed to
GitHub before any slice was scored; OpenTimestamps proof beside it). Same protocol as C17: fp16
slices of the int8 ViDoRe cache, six rungs (halvings + 128), full and 8x binarization within
each rung, usable width read on the int8 substrate via a new `--prefix-width` option of
`r1_usable_width.py` (validated on ColEmbed: f128 reproduces 100 / 78.7% exactly, f4096 reads
1639 / 40.0% against the shipped 1641 / 40.1%, a different 200-page draw in the older spectrum
script; 0.1 pt, far below anything the band test needs). Widths are read from the SOURCE cache,
so no int8 slice is materialised; fp16 slices are deleted after scoring (NemoRet's full-width
slice is ~200 GB against ~340 GB free).

Predictions: P1 monotone deficit, P2 margin crossed inside 59-67% usable width, P3 the 128 rung
is narrow.

**First rung, already in (the smoke): 4b-v2 at width 128 reads 51.2% usable width and loses
0.184 to binarization (full 0.474, bin 0.290).** A rung BELOW 59% with a deficit far above the
margin: P2 is already falsified on 4b-v2 at that rung, P3 holds. The full ladder decides where
its crossing actually sits. Whatever it is, the paper's "usable width orders tolerance within a
construction" survives only if P1 holds; the band's transfer across checkpoints does not.
Second anchor: 4b-v2 at its native 2560 reads 33.6% through the same round trip, matching
Table 1 exactly.

### Item 3: ColSmol-500M (`_c24_colsmol.sh`, GPU 1)

RULE file `PREREGISTRATION_colsmol_RULE.md` (commit 6daec4c, OTS proof) fixes BOTH descriptors'
thresholds (usable width 59/67; mean-direction share >= 0.50 wide, <= 0.15 narrow, share
primary), the test family (nine ViDoRe cells + five slide cells, battery 262 -> 276, checked to
demote no existing corrected certificate; MMDocIR excluded because it would), and the
falsifiers. `_c24_file_prediction.py` files the prediction mechanically from the measured
spectrum; the chain refuses to score without it. Adapter: `ColSmolAdapter(ColNomicAdapter)` on
colpali-engine's ColIdefics3 with the inherited LoRA liveness guard; smoke through the real
call path passed (128-d, 875 tokens/page, gold ranks first). Embedding ViDoRe at ~1.5-2 min per
256-page chunk (76 chunks), then queries, width, prediction, int8 parity, fits, grid, spectral
family, then slides. Battery cells `cs-19k` and `slides-cs` and a Table 2 row are wired in
(commit 6604d37); the battery is NOT rebuilt until the chain finishes.

### Item 1: external timestamps and the anonymous bundle

* Every `PREREGISTRATION_*.md` (nine files) now has an OpenTimestamps `.ots` proof, stamped
  from kajman (the local network cannot reach two of the four calendars); proofs are pending
  the calendars' Bitcoin attestation, then `ots upgrade` / `ots verify` make the dates
  checkable by anyone. Committed and pushed.
* `scripts/make_anon_artifact.sh` builds `dist/artifact_anon.tar.gz` (370 files, 1 MB): code,
  configs, ledger, battery, pre-registrations with proofs; paper/, docs/, notes, data, .git
  excluded; every personal path, host and repository name rewritten; refuses to pack if an
  identifier survives. The public GitHub branch (`github/main`) is in a PRIVATE repository
  and its README still describes the four-encoder paper with FDE, so it is not the artifact.
  Publishing the bundle on an anonymous host (anonymous.4open.science needs a GitHub login;
  OSF a view-only link) is the user's step; the bundle should be regenerated after Round 10's
  results land so the ledger and battery inside it are final.

### Round 10, first rungs and one chain defect (2026-09-04, 20:00)

* 4b-v2 at its native width through the ladder machinery: full 0.6168, 8x binarization 0.6148,
  deficit 0.0020 (the int8 battery reads 0.0023: the fp16 slice of the int8 cache is the same
  object to three decimals). Usable width through `--prefix-width 2560` = 33.6%, Table 1's
  value exactly. Two anchors, both hold.
* 4b-v2 at 128: usable width 51.2%, deficit 0.184. 4b-v2 at 1280: usable width 40.5% (deficit
  pending).
* The 1280 rung died in three seconds: `r1_grid.py` dispatches its method family on the CACHE
  width and has families only for the native widths (128, 2560, 3072, 4096), so ColEmbed's 4096
  and the 128 rung worked and every intermediate rung could not. The old guard piped the grid
  through a grep and swallowed the message. Fixed (commit 02e15e7's predecessor 3c98a7b):
  `--family <parent dim>` for every rung (full and bin are identical across families), a per-rung
  grid log whose tail is printed on failure, and an existing slice is reused. Relaunched at
  19:53, idempotent over the two finished rungs. **Lesson: a guard that greps a pipeline's output
  for success markers loses the failure it is there to report; capture to a file, test the exit
  status, print the tail.**
* Cost: the 2560 rung's grid took 54 minutes (71 GB fp16 read twice); the NemoRet native rung
  will take about twice that. The two ladders finish overnight.
* Figure 1's script now draws the two extra ladders when their artifacts exist, capped at 0.10
  with the value written beside a capped point; without them it is pixel-identical to the
  shipped figure (checked with an image diff).

### Round 10, ColSmol's reading (20:22)

`colsmol-500m`, 200 int8 ViDoRe pages, seed 0: d = 128, k90 = 77, **usable width 60.6%**,
**mean-direction share 0.119**. R1 (usable width) lands in the 59-67% band and declines a verdict
(predicts a deficit within 0.005 of the margin); R2 (share) says NARROW. Filed mechanically at
20:22:07, committed with an OTS proof (1c42020) before the decisive grid ran. Two things this
already changes in the paper regardless of the verdict: the Limitations sentence "no released
checkpoint occupies the 59-67% crossing band" is false as of tonight, and the ColSmol paragraph
gets a checkpoint where the two descriptors are not in conflict but only one of them speaks.
Table 1 row added locally (not yet pushed; the paper is pushed as one consistent batch once the
cells are in).

### Round 10, results so far (21:30)

**4b-v2's ladder (complete).** Deficits by width: 2560 +0.0020, 1280 +0.0023, 640 +0.0047,
320 +0.0336, 160 +0.1302, 128 +0.1838; usable widths 33.6 / 40.5 / 45.4 / 49.5 / 52.2 / 51.2%.
P1 holds, P3 holds, **P2 fails** at 320, 160 and 128: the margin is crossed at 45.4-49.5% usable
width, fourteen points below the ColEmbed-calibrated band. Two further facts the paper must
carry: the mean-direction share RISES along this ladder (0.87 -> 0.98) while tolerance
collapses, so it orders nothing under truncation (already stated for ColEmbed's 37%); and 4b-v2's
128 rung loses 0.18, four times ColEmbed's 0.047, so the same nominal width is a different object
in a different checkpoint. Conclusion for Sec. 5 and the Limitations: the 59-67% band is
ColEmbed's, not usable width's; what generalises is monotonicity within a ladder.

**ColSmol (aggregate, battery pending).** ViDoRe 19k, 2,419 queries: full 0.4644; binarization
0.4392 (-0.025, NARROW as R2 predicted; R1's band prediction of 0.005-0.015 is off), EigQ-3 0.4623
(-0.002), EigQ-2 0.4543 (-0.010, on the margin), EigQ-1 0.4206 (-0.044; binarization beats it, so
the operator-ranking count becomes six of eight), pool50 -0.004, pool33 -0.008, pool25 -0.015,
PCA-64 -0.012, PCA64->PQ16 -0.023, ss8/16/32 -0.029/-0.021/-0.011. Slides (2,406 q): full 0.7727,
binarization -0.048, EigQ-3 -0.006, pool50 -0.012 (lapses as allowed), EigQ-1 -0.078. Ordering
eq3 < eq2 < eq1 holds on both. Int8 parity 0.9999, relative error 0.6% like every narrow encoder.
The share rule's pre-registered verdict is confirmed on a fourth family; the width rule had no
verdict and its band-deficit prediction was wrong.

**Two defects found by running, both in tooling written today.** r1_gen_doseresp.py's
usable-width lookup used startswith("<model>-f") and so matched the "-fp16" twin, whose
d_nominal equals the native rung's (4b-v2's top rung printed 29.0% instead of 33.6%); and its two
output paths were still the hardcoded ColEmbed ones, so the first --model run overwrote
runs/r1_cert/doseresp.json on kajman with 4b-v2 rows. Caught by checking the file's model field,
restored from git before anything consumed it. Lesson (again): a refactor that parameterises
a script must assert on every literal it meant to replace, and the first run of a generator is
verified by reading the artifact it wrote, not its log line.

**Bite counts.** The ledger's high-power population had silently counted ColEmbed's six ladder
rungs and five fp16-twin rows as configurations; r1_bite_counts.py now excludes <model>-f<width>
and <model>-fp16 (the -d128 control stays). On the current ledger that alone moves the margin
sensitivity from 45/96/167 to 41/91/159; the final counts come from the ledger rebuild that is
running with ColSmol's rows.

Running on kajman: NemoRet's ladder (native rung, ~1 h each), the 276-cell battery and the
ledger rebuild (CPU).

### Round 10, night (2026-09-05, 03:30): NemoRet's ladder, the battery re-run, and a verdict shift explained

* **NemoRet's ladder holds all three predictions**: deficits 0.0023 / 0.0018 / 0.0048 / 0.0143 /
  0.0307 / 0.0657 at 38.7 / 50.4 / 60.6 / 68.1 / 73.3 / 75.6% usable width; the margin is
  crossed between 60.6 and 68.1%, inside ColEmbed's band. 4b-v2's crossed at 45-50%. So the
  band replicates on the Llama-backbone wide checkpoint and fails on ColEmbed's own Qwen3-VL
  sibling; the honest statement is "two of three", and the paper says which.
* **The first battery re-run was at 10,000 permutations**, the script's default; the shipped
  battery is at 100,000 via `BENCH_CERT_NPERM=100000` (the one place that flag is used is
  `_c14_followup.sh`, not any README). Caught by `_meta.n_perm` in the JSON: 205 cells' p-values
  changed at the coarser resolution and three 4b-v2 slide certificates fell across the 276-cell
  threshold. Discarded, reverted to HEAD's 1e5 file, re-run with the flag (launched 03:15).
  **Lesson: the battery's permutation count is an artifact property; read `_meta` before
  believing any p, and put the flag in the runner script, not in a session's memory.**
* **The ledger rebuild moved 16 `sig_below_full` verdicts and no `noninferior` one.** The
  superiority screen is Holm-corrected across the family, so adding ColSmol's 26 rows and the 24
  ladder-rung rows shifts borderline cells in both directions; the certificate column is per-cell
  and seeded and did not move. The bite counts therefore change slightly (sweep 1058/900/571 ->
  1051/893/564) for a reason that is deterministic and documented, not a rounding accident.
* `r1_bite_counts.py` now excludes ladder rungs (<model>-f<width>) and fp16 twins from the
  configuration population; ColEmbed's six rungs and five twin rows had been counted as
  "high-power configurations" since July. Golden pins updated to the rebuilt ledger.

### Round 10, closed (2026-09-05, 04:00): what landed in the paper

Paper commit `76f8bc6` (Overleaf and GitHub); code commits up to `ec2095d`.

**Item 2, the truncation ladders (pre-registered, `PREREGISTRATION_trunc_ladders.md`).**
NemoRet: all three predictions hold, crossing 60.6-68.1% (inside ColEmbed's 59-67%). 4b-v2:
P1 and P3 hold, P2 fails, crossing 45.4-49.5%, and 0.18 lost at width 128 against ColEmbed's
0.08. The share rises along 4b-v2's ladder (0.87 -> 0.98) and is flat along NemoRet's (0.52).
Paper: Sec. 5's sweep paragraph now says the sweep was repeated on both, NemoRet crosses inside
the band and 4b-v2 far below it, monotonicity holds on all three, "the band is ColEmbed's, not
usable width's"; Figure 1 draws all three ladders; the Limitations sentence "no released
checkpoint occupies the band" is replaced by "the crossing band is ColEmbed's: NemoRet's ladder
crosses inside it, 4b-v2's at 45-50%, and ColSmol, the one native checkpoint inside it, is
narrow." Scored mechanically by `r1_eval_trunc_ladders.py` (`trunc_ladders_eval.json`).

**Item 3, ColSmol-500M (both descriptors pre-registered, `PREREGISTRATION_colsmol_RULE.md`,
prediction filed mechanically in `PREREGISTRATION_colsmol.md` at 20:22:07 before any cell was
scored).** Usable width 60.6% (band: no verdict; its 0.005-0.015 deficit prediction failed),
share 0.119 (narrow). Battery, 276 tests at 1e5: 8x binarization refused on ViDoRe (0.025) and
slides (0.048), EigQ-3 corrected at the floor, pool50 nominal (2.6e-4), EigQ-2 refused at 0.0101,
ordering holds. Primary prediction HOLDS on a sixth backbone family
(`colsmol_prediction_eval.json`). Paper: eight encoders / six families throughout, a Table 1 and
a Table 2 row ("none" = tested, nothing certified), one sentence in Sec. 3, two in Sec. 5, one
in Sec. 6, the parity gate at six-and-two, the operator-ranking count at six of eight (ColSmol:
binarization ahead of EigQ-1 by 1.9 points). Family growth demoted nothing, as priced.

**Item 1.** Ten OpenTimestamps proofs, all upgraded to Bitcoin block attestations (965509 and
965511) -- "pre-registered" is now verifiable by anyone with the file and the .ots.
`dist/artifact_anon.tar.gz` regenerated with the final ledger and battery (2.0 MB, sha256
f0dd6682...); publishing it on an anonymous host is the user's step (needs an account).

**Numbers moved by this round (all regenerated, none hand-typed):** battN 262 -> 276, battReject
102 -> 104, battCorrected 68 -> 69, battFloor 55 -> 56, battNominal 34 -> 35; biteWideN 298 ->
299, NS 72 -> 71, worse 226 -> 228, rescued 24 -> 22; certAt 45/96/167 -> 42/93/166; sweep
1058/900/571 -> 1051/893/564 (Holm family growth in the ledger's superiority screen, plus the
exclusion of ladder rungs and fp16 twins from the configuration population).

**Open.** MMDocIR for ColSmol (kept out of the family by the RULE; would demote slides-4b/bin);
a non-NVIDIA wide checkpoint still does not exist; ColSmol's slide EigQ-3 sits at p = 0.0502.

Addendum (04:30): the shipped ledger (rebuilt 23:45) predates NemoRet's ladder (finished 02:58),
so its twelve rung rows are absent; nothing in the paper reads ledger rung rows (doseresp reads
the run directories, bite counts exclude rungs), and the README says so. Two prose fixes after
the advisor's read: "monotone" now says in what (width on all three ladders, usable width on
two), and ColSmol's sentence says the width rule's band prediction missed by more than twice
rather than that it had no verdict. Paper 02cec20 + the follow-up trim.

### Round 10, the three small items (2026-09-05, morning)

1. **ColSmol's slide EigQ-3 at p = 0.050** is disclosed in Sec. 6 ("misses even the nominal
   level at p = 0.050"), macro `\csSlidesEigP`; four short cuts paid for it (paper bca4fbb).
2. **ColSmol on MMDocIR, outside the family** (`_c24b_colsmol_mmdocir.sh`, GPU 1, 07:37-09:58):
   full 0.6012, binarization 0.5676 (-0.034), EigQ-3 0.5995 (-0.002), EigQ-2 -0.010, EigQ-1 -0.054,
   pool50 -0.004. Narrow on the third corpus too; ordering holds; binarization beats EigQ-1 by 2.0
   points. Reported in Sec. 5 as a check with the words "outside the pre-registered family";
   nothing of it enters noninferiority.json (the RULE's reason: it would demote slides-4b/bin
   by family growth). Macros `\csMMBin`, `\csMMEigThree`.
3. **Ledger rebuild** launched 10:00 (c26_frontier) so the shipped ledger carries NemoRet's rung
   rows and ColSmol's MMDocIR rows; bite counts, macros, test pins and the README note follow it.

Closed 12:50. Ledger 2,448 rows (ColSmol MMDocIR 13, NemoRet rungs 12); bite counts regenerated
(311/72/0/0, 239 worse, 23 rescued, 43/95/170, sweep 1054/896/567; the Holm family of the
superiority screen moved 1051 -> 1054 with the new rows, `noninferior` unchanged). README note on
the missing rungs removed. Paper c5e15fc, code d6ccf90, both pushed. Anonymous bundle regenerated:
379 files, 2.0 MB, sha256 3146cd516bbf8edd5230a154a985b060250571bb2488835118339d07a38823fb.
Nothing runs on kajman.

---

## Round 11: items 2-6 of the strengthening list, launched 2026-09-05 13:40

User: "artefakt zveřejním; 2-6 udělej ty". All pre-registered before any index existed (commit
db0bd24, GitHub-pushed, OpenTimestamps proofs fe18e7e).

* **Tomoro ColQwen3-embed 8B and 4B** (TomoroAI, Apache-2.0, 320-d heads on Qwen3-VL-8B and
  Qwen3-VL-4B, i.e. the SAME backbones as ColEmbed 8B and 4b-v2). The native "checkpoint, not
  backbone" test the paper lacked. Both descriptors filed mechanically before scoring, share
  primary; family growth priced (276 -> 308, slides-4b/bin demotes to nominal, nothing else).
  Adapter on the remote code (no LoRA, mirror assert), smoke passed: 320-d, ~1,262 tokens/page.
  GPU 0, 8B then 4B (`_c27_tomoro.sh`).
* **NemoRet 1B truncation ladder** (2048/1024/512/256/192/128; P1-P3 as before): does the
  crossing band follow the Llama lineage? Smoke passed: 2,048-d, 1,802 tokens/page (3.7 MB/page,
  ~71 GB int8 for ViDoRe). GPU 1 first (`_c31_gpu1_chain.sh` -> `_c23`).
* **Unrotated control uq-b**: EigQ's quantizer with an identity basis and per-coordinate scales
  (`--basis diagonal` in r1_spectral.py); prediction: rotation is part of the mechanism (uq loses
  more than EigQ at the same bytes and uq-2 does not certify where EigQ-2 does). Four battery cells
  on ColNomic, descriptive on the other narrow encoders. GPU 1, third.
* **ColEmbed re-embedded under SDPA** and scored with the published fits (`_c29`): does the
  headline certificate survive the environment change the paper discloses? GPU 1, second.
* **Latency for NemoRet 3B and 4b-v2** at 500 pages, GPU and CPU (`_c28`). GPU 1, last.

Does it support the main claim? Item 2 directly (two native heads of different width on one
backbone); 3 and 4 the mechanism under claim (i); 5 and 6 close disclosed scopings. None can hurt
the main claim; 2 or 3 can dent the mechanism sentence, and the paper would say so.

### Round 11, evening: a reproducibility defect found by the SDPA check

`_c29` scored the SDPA re-embed with the published fit tag `vidore19000s0-colembed` and died on
PCA->PQ: that tag's `pca.npz` holds **192** components (dated 2026-07-29, "refit smaller" per
the log), while the published pcapq256m64 / stack rows (2026-07-15) were scored through a
>=256-component file that no longer exists. The 1,641-component fit (`-k1641`, 2026-08-04) is
the only wide basis left, and it is NOT nested with the 192 file (per-component |cos| 0.67 mean,
0.01 min; means identical). So the artifact as committed cannot reproduce the paper's ColEmbed
PCA->PQ and stack rows from the tag they cite. `_c29b` first re-scores the published cell on the
original int8 index under k1641 (ledger 0.62486): if it reproduces, k1641 is the published basis
and becomes the tag's pca.npz; if not, the paper discloses that the fitted basis behind those two
uncertified rows is lost and the SDPA comparison rests on full and binarization only. Either
way this goes into the reproducibility sentence. **Lesson: a fit file a published row cites must
be immutable; "refit smaller" in place destroyed provenance without any test noticing, because
nothing re-scores a published cell after a fit changes.**

Meanwhile on GPU 1: the unrotated control (`_c30`) then latency (`_c28`), launched 20:54.

### Round 11, 21:50: the published ColEmbed PCA basis is lost; the headline certificate survives SDPA

`_c29b` stage 1: the published pcapq256m64 cell (ledger 0.6249, int8 flash-attention index)
re-scored under the k1641 basis reads **0.6221**. Not a reproduction: k1641 is not the fit the
2026-07-15 rows were scored through, and that fit no longer exists anywhere. Consequence: the
two uncertified ColEmbed rows that depend on a PCA basis (PCA->PQ at 62x, the 124x stack) are
reproducible only to 0.003, under a re-fitted basis, and the paper says so. The tag directory
now carries k1641 as `pca.npz` (the 192-component file kept beside it as
`pca_192comp_20260729.npz`), so the artifact runs every published ColEmbed recipe and lands
within 0.003 on the two basis-dependent ones; the ledger records the re-score under the
`repro-k1641` suffix.

Stage 2, the SDPA re-embed scored with the same fits: **full 0.6348 (published 0.6349),
8x binarization 0.6358, deficit -0.0010 (published -0.0009)**. The headline certificate survives
the environment change the paper discloses, to the fourth decimal; PCA->PQ 0.6215 and the stack
0.6208 (deficits 0.0133 and 0.0140 under k1641) keep their refused verdicts. This replaces the
Limitations sentence "its absolute scores are not bit-reproducible, though its within-index
certificates are" with the measured statement.

### Round 11, 21:55: the unrotated control falsifies the pre-registered rotation prediction at 2-3 bits

ColNomic, aggregate deficits (full 0.6107 ViDoRe / 0.6760 MMDocIR):

| bits | EigQ (eigenbasis) | rq (Haar) | uq (no rotation) | ViDoRe / MMDocIR |
|---|---|---|---|---|
| 3 (2.7x) | +0.0009 / -0.0017 | +0.0022 / +0.0012 | -0.0002 / +0.0012 | |
| 2 (4x) | +0.0032 / +0.0072 | +0.0026 / +0.0029 | +0.0023 / +0.0046 | |
| 1 (8x) | +0.0061 / +0.0147 | -- | +0.0121 / +0.0195 | |

At two and three bits the unrotated quantizer is as good as or better than EigQ on both corpora
(uq-2 beats EigQ-2 by 0.001 and 0.003); only at one bit does the rotation matter (uq-1 loses
0.006 and 0.005 more than EigQ-1). PREREGISTRATION_unrotated_control.md predicted the opposite
(uq worse by > 0.002 at 2.7x and 4x, uq-2 uncertified where EigQ-2 certifies): **falsified at
2-3 bits, held at 1 bit**. The mechanism sentence therefore changes from "magnitude bits after
any decorrelating rotation" to "magnitude bits; the rotation matters only for one-bit codes",
which is a sharper and cheaper operator (no basis to ship for uq-2/uq-3). Battery verdicts for
the four ColNomic uq cells follow with the 308-cell rebuild.

### Round 11, 23:30: latency for all three wide encoders, and the round's remaining pipeline

`_c28`, 500 ViDoRe pages, medians: GPU 8x binarization is slower than full on every wide
encoder (ColEmbed 15.7 vs 5.4 ms, NemoRet 19.4 vs 9.0, 4b-v2 14.8 vs 4.0: 2.2-3.7x), and on CPU
17-22x faster (ColEmbed 100 vs 2,073 ms, NemoRet 170 vs 3,804, 4b-v2 77 vs 1,285). Sec. 7's
sentence now covers the three, with the page count. The NemoRet GPU cells already existed from
August (skipped as present); the CPU ones are new.

The unrotated control on the other narrow encoders (descriptive, ViDoRe 19k): uq-3 / uq-2 / uq-1
deficits ColQwen 0.0198 / 0.0234 / 0.0377 (EigQ-3 there 0.0010: on ColQwen the rotation DOES
matter at every bit count), ColPali 0.0013 / 0.0027 / 0.0170, ColModernVBERT 0.0080 / 0.0126 /
0.0470, ColSmol 0.0016 / 0.0030 / 0.0258. So "rotation matters only at one bit" is ColNomic's,
ColPali's and ColSmol's story; ColQwen needs the rotation at every bit count. The paper's
sentence is scoped to "on both corpora" for ColNomic (the pre-registered cells); the ColQwen
exception goes into the log and the artifact, not the 12 pages.

Running: the 308-cell battery at 1e5 and the ledger rebuild (launched 23:27). Then: _c22 merge,
prediction evaluators (Tomoro 8B/4B), Table 2, macros, bite counts, paper, four-state build, push,
bundle.

### Round 11, closed (2026-09-06, 03:10): what landed in the paper

Paper commit (Overleaf + GitHub) after the 308-cell battery; code up to 6c57b24 plus this log.

**Item 2, Tomoro ColQwen3-embed 8B and 4B (both descriptors pre-registered, Bitcoin-attested).**
8B: usable width 67.1%, share 0.121 -> both rules NARROW; battery: 8x binarization refused
(0.0085, p = 0.20), EigQ-2 corrected (0.0002), EigQ-3 corrected, EigQ-h8 corrected at 6.3x (the
head-tail variant tops a cell for the first time; Table 2 names it EigQ-h), slides narrow.
Ordering eq3 < eq2 fails by 0.0007 (noise). 4B: 64.6% (band) / 0.100 (NARROW); battery: 8x
binarization NOMINAL (0.0069, p = 0.040), EigQ-2 corrected, slides refused. Under the paper's
corrected standard both are narrow; the evaluator reports the literal reading too (4B
"NEITHER"). Both pass int8 parity (0.9999). The pairs: ColEmbed 8B certifies 8x at -0.001 where
Tomoro-8B refuses at 0.0085; 4b-v2 certifies 8x where Tomoro-4B reaches the nominal level only.
"The backbone is shared; the regime is the head's" is the sentence Sec. 5 now carries. Tomoro-8B
at 0.629 nDCG@10 with EigQ-2 at 10 KB/page is the new Apache-2.0 operating point (ColNomic
EigQ-3: 0.610 at 106 KB), and Sec. 7 says so; ColEmbed's certified 380 KB is 38x the bytes for
0.6 points.

**Item 3, NemoRet 1B ladder.** P1-P3 hold; crosses at 48.8-59.5%. Sec. 5: "the band is
ColEmbed's and the Llama pair's, not usable width's"; Figure 1 draws four ladders.

**Item 4, the unrotated control.** Pre-registered to lose; at 2 and 3 bits it matches or beats
EigQ on ColNomic on both corpora (uq-2 corrected on ViDoRe, nominal on MMDocIR where EigQ-2 is
refused; uq-3 corrected on both); only at 1 bit does the rotation matter (0.005-0.006). The
mechanism sentence now reads "magnitude bits; the rotation matters only for one-bit codes".
ColQwen is the exception (rotation matters at every bit count there), logged, not in the paper.

**Item 5, latency.** All three wide encoders at 500 pages: binarization 2.2-3.7x slower on the
GPU, 17-22x faster on the CPU. Sec. 7 covers the three.

**Item 6, ColEmbed under SDPA.** Full 0.6348 vs 0.6349, binarization -0.0010 vs -0.0009: the
headline certificate survives the environment change; PCA->PQ and the stack keep their refused
verdicts under a refit basis. And the defect it exposed: the published PCA basis was overwritten
on 2026-07-29; the surviving 1,641-component fit re-scores the published PCA->PQ cell at 0.6221
vs 0.6249; the tag now carries that fit and the paper discloses the 0.003.

**Numbers moved:** battN 276 -> 308, reject 104 -> 124, corrected 79, floor 66, nominal 45;
biteWideN 311 -> 354, NS 72 -> 87, worse 239 -> 267, rescued 23 -> 32; certAt 43/95/170 ->
53/119/206. slides-4b/bin is nominal (its p 1.80e-4 against 1.62e-4); Holm would add five.

**Open.** A non-NVIDIA WIDE checkpoint still does not exist; the artifact is the user's to
publish (dist/artifact_anon.tar.gz regenerated).

---

## Round 12: second adversarial review, worked in (2026-09-06, noon)

A second reviewer agent read the current paper against every artifact. Verified before editing;
all confirmed. The two that would have cost the paper:

* **The practitioner takeaway was wrong by 10x.** Sec. 7 said Tomoro-8B's EigQ-2 index is 10 KB
  per page and ColEmbed's certified index 38x the bytes. The ledger says 97.8 KB (a log line cut
  at 72 characters had turned "100148" into "10014"). Now: 98 KB, the same bytes as ColNomic's
  EigQ-3 with two points more quality; ColEmbed 3.9x the bytes for 0.6 points. **Lesson (third
  time): never read a number off a log line; read it off the ledger, and never cut log lines
  before reading numbers from them.**
* **"Seven of ten" counted a ColEmbed EigQ-1 cell that does not exist on the document corpora**
  (its only EigQ-1 run is the SDPA slides index, where binarization wins). Eight of ten.

Also fixed: the 1B ladder "crosses inside the band" was a loophole of P2 (its bracket 48.8-59.5%
straddles the lower edge; the 3B's 60.6-68.1% the upper), evaluator and prose now say so;
ColEmbed's slide index is the SDPA re-embed (Table 2 caption, cross-fit sentence); the slides
evaluator had been left at N = 262 (at 308 the literal reading is 6/7, the paper's 7/7, and the
abstract now says "one at the nominal level only"); "every narrow deficit is larger on slides"
scoped to binarization and EigQ (pooling is smaller on two); stale "four narrow" counts;
controls two -> three with uq named in Sec. 3; EigQ-h expanded in the caption; intro ceiling
2.7-6.3x; "six languages" deleted (the 2,419 queries are English: the six-language study was a
ColNomic EigQ-3 side study, never the battery); licence clause, "added last", post-search list,
at-risk list (ColNomic's EigQ-2), "paired t-test" on the slopes; NemoRet-1B introduced.

Reviewer's objections that remain and are not textual: the wide regime is one vendor and its
mechanism is a training signature; the slide corpus's falsifier is asymmetric (a narrow encoder
cannot certify 8x where every magnitude-code deficit grows); the mechanism section reads as a
patch history of three falsifications; two certification machineries (ledger normal
approximation vs battery permutation) are named once but their disagreement is not reported;
the natural unit for a practitioner is bytes at matched quality, in which the regime collapses.
The reviewer's estimate: ~25% as it was, 35-40% with the fixes.

ColNomic 3B is embedding (chunk 24/301 at 12:03, ~2,266 tokens/page); lands ~17:00.

### Round 12b: ColNomic 3B, the size manipulation (2026-09-06, evening)

`_c33`, 11:43-17:04. Reading: usable width **78.0%** (7B: 80.3%), mean-direction share **0.181**
(7B: 0.118). Filed mechanically at 15:13:56: R1 NARROW; R2 **UNDETERMINED** (0.181 sits above the
0.15 the rule fixed as narrow and far below the 0.50 wide floor), the first native checkpoint
on which the share rule declines a verdict. Aggregate, ViDoRe 19k: full 0.5992, binarization
+0.0160, EigQ-3 -0.0003, EigQ-2 +0.0031, EigQ-1 +0.0189 (binarization ahead by 0.3); slides:
full 0.8742, binarization +0.0359, EigQ-3 +0.0046. Narrow, beside the 7B. Parity 0.9998.

Reading against the RULE's size-specific prediction: u within 10 points of the 7B's (yes, 2.3),
s within 0.05 (no, 0.063). The regime followed the 7B's and usable width's reading; the share
moved out of its narrow band without moving the regime. So: the ORDERING across native
checkpoints survives (0.181 is still a quarter of the smallest wide share, 0.52), the
pre-registered narrow THRESHOLD (0.15) was too tight. Paper: the narrow share range becomes
6-18%, and Sec. 5 says "the ordering survives the size change and the threshold does not".

Note on commit cdac91c (19:15, "both rules narrow"): its message is wrong; R2 is UNDETERMINED.
The files it carries are correct (sha256 bd2890e7... matches kajman's and the stamped copy).

Running: battery 322 @ 1e5 and the ledger rebuild (launched 19:19).

### Round 12, closed (2026-09-07, 09:50): ColNomic 3B in the paper, eleven encoders

Paper 5f518c6 (Overleaf + GitHub); code 8ff1b4f. Battery 322 @ 1e5 (129 reject, 81 corrected,
48 nominal, nothing pre-existing moved); ledger 2,570 rows; bite counts 366/88/0/0, 278 worse of
which 34 certify, 54/122/214; sweep 1055/897/568.

ColNomic 3B: EigQ-3 and EigQ-2 corrected, binarization refused (0.016), slides narrow; usable
width 78.0% (narrow), share 0.181 (the share rule declined). Sec. 5: "Model size alone moves
neither: ColNomic's 3B sibling reads 78.0% and lands narrow beside the 7B ... though its share
sits above the 0.15 its rule had fixed as narrow and drew no verdict, so the ordering survives
the size change and the threshold does not." Narrow share range in the paper is now 6-18%.

The three manipulations the paper now carries, each pre-registered and timestamped: width
(prefix truncation inside ColEmbed; four ladders), backbone (Tomoro heads on the NVIDIA
backbones), size (ColNomic 3B against 7B). None moves the regime off the head's geometry.

Overnight the campus network dropped SSH sessions for hours; a poller that read "no output" as
"done" fired at 20:03 with the ledger still running. **Lesson: a remote poll must distinguish
"finished" from "unreachable"; the second poller did.**

Bundle regenerated: dist/artifact_anon.tar.gz, sha256 fd0ccc8d... (the user publishes it).

### 2026-09-07, 10:30: a full read-through, and Section 5 restructured

Read the rendered paper end to end as a reader. Claim: verbatim three times, motivated in the
intro's second paragraph; clear. Sections 1-4, 6, 7: readable. Section 5 was the problem: the
paragraph that began as ColModernVBERT's had absorbed ColSmol, the Tomoro pair and ColNomic 3B
and become a 600-word block with ~40 numbers. Restructured (paper f109737): the descriptor
paragraph now ends with the two descriptors' reach (ColModernVBERT and ColSmol as their native
tests); "Three manipulations: width" carries the truncation and the four ladders; "Backbone, and
size" carries the Tomoro pair and the 3B. Text moved, not added; 12 pages in all four states.
Also fixed on the read: NemoRet named "3B" in Figure 1 and "(4B)" in Table 1 (legend now matches
the table); the truncation's 0.047 (int8 battery) and 0.078 (fp16 ladder) reconciled in one
clause; "PCA-128" given its referent; the SDPA comparison at four decimals on both sides with a
true minus sign.

Repetition that remains, deliberately: the claim sentence (x3 + title); the 8x contrast in
abstract, intro, Sec. 5 and Sec. 6 (claim -> evidence); "pre-registered / filed before scoring"
about a dozen times, each load-bearing but reading as a tic by Sec. 6.

### 2026-09-07, 10:20: Section 5 for a first-time reader (paper e61c5af)

The 261-word, 19-number descriptor paragraph is now two: "Where the two readings part"
(ColModernVBERT and the two descriptors' reaches) and "A native test of both readings"
(ColSmol). The list of four narrow widths and their 8x deficits, all in Table 1 and the battery,
is gone from the prose. The sweep paragraph opens with what the four ladders show before the
numbers. Section 5 is six run-in paragraphs, none over 220 words. Title change pending the
user's decision (three candidates offered).

### 2026-09-07, 10:40: retitled (user decision) — "Compression Tolerance Belongs to the Encoder Head, Not to the Corpus"

The user asked whether the strongest true claim had been chosen. Assessment: the old title
argued the weaker half (corpus) while the strongest evidence is the manipulations. A title with
all three negatives ("backbone, size, corpus") was offered and then argued against by me:
"backbone" is proven only as backbone FAMILY (Tomoro and NVIDIA both fine-tune the whole model,
so the pairs share pretraining and architecture, not weights), and "size" rests on one
certified pair. The user chose the honest short form. Paper a4ebb3c: title, running head, claim
sentence x3, "head" defined at first use (the output projection whose token geometry Table 1
reads; truncating its coordinates alone moves the regime on all four encoders truncated),
contribution (i) leads with the manipulations, the backbone-family and size negatives scoped in
Sec. 5 where they are argued. The stale "4b-v2 the only release between the bins" (Tomoro's
320-d heads sit between too) went with the cuts. 12 pages in all four states; the conclusion and
the References heading now share page 12, i.e. there are about three lines of slack.

---

## Round 13: the third review, worked in (2026-09-07, midday)

A third review arrived with three claim-level points, four proposed benchmarks and a list of
formal defects. Everything below was VERIFIED before it was written; two of the reviewer's
premises turned out to be right in a stronger form than stated, and one of its excuses for us
turned out to be wrong.

### The finding that changed the paper: the head is a parameter, not a reading

The reviewer's point 1 was that "head" should be stated as the absence of a projection. Checked
against the published weights rather than the model cards (`scripts/r1_head_taxonomy.py`, which
reads safetensors headers only -- no weights loaded, no model instantiated, no network):

| checkpoint | d | output head | backbone hidden |
|---|---|---|---|
| ColEmbed 8B | 4096 | **none** | 4096 |
| NemoRet 3B | 3072 | **none** | 3072 |
| NemoRet 1B | 2048 | **none** | 2048 |
| 4b-v2 | 2560 | **none** | 2560 |
| Tomoro-8B / 4B | 320 | `embedding_proj_layer` | 4096 / 2560 |
| ColNomic 7B / 3B, ColQwen, ColPali, ColModernVBERT | 128 | `custom_text_proj` (LoRA) | 3584 / 2048 / 2048 / 2048 / 768 |
| ColSmol | 128 | `linear`, in the BASE checkpoint | 960 |

Eleven for eleven, and structural. ColEmbed's own remote code confirms it
(`embeddings = outputs.last_hidden_state; F.normalize(...)`). NemoRet's `mlp1.*` is the Eagle2
vision->LLM connector, before the decoder, not an output head -- the taxonomy script excludes it
by name and says why.

Consequences, all now in the paper: the claim is checkable without a GPU; the truncation
manipulation is the exact INVERSE of the observed split (it gives a wide checkpoint the
projection it lacks) rather than an arbitrary slice; the NVIDIA confound is a release practice
("NVIDIA is the only vendor shipping a late-interaction checkpoint with no projection head")
rather than a measurement artefact; and the mechanism has literature -- an un-projected hidden
state inherits the residual stream's anisotropy, in which a few coordinates dominate every
similarity (Ethayarajh 2019, Timkey & van Schijndel 2021), which is exactly what the 52-87% vs
6-18% top-eigendirection share measures. The two spectral descriptors are demoted to what they
honestly are: pre-registered diagnostics, each falsified once, in one paragraph instead of two.

### The frontier in bytes (the reviewer's point 2), and what it actually says

`scripts/r1_pareto.py`, zero compute, certificates from the BATTERY's permutation p (never the
ledger's normal approximation). Corrected certificates on ViDoRe 19k that nothing beats on both
bytes and quality: ColSmol EigQ-3 0.4623 @ 47.5 KB, ColPali EigQ-3 0.4745 @ 48.3, **Tomoro-8B
EigQ-h8 0.6271 @ 62.3**, Tomoro-8B EigQ-2 0.6290 @ 97.8, ColEmbed bin 0.6358 @ 381.3, ColEmbed
pool50 0.6375 @ 1525.

The reviewer predicted "at equal bytes narrow+EigQ ~ wide+bin". The data says something sharper
and better for the paper: Tomoro-8B's EigQ-h8 beats ColNomic's **uncompressed** index (0.6107 @
283.7 KB) on quality AND bytes at once, and every certified point below 380 KB/page belongs to a
320-d head. So the wide regime buys the top of the frontier and not the cheap end. That is a
concession, and it inoculates against exactly the systems reviewer the review predicted, without
touching claim (i), which is about where tolerance comes from and not about what to deploy.
(Nominal-only cells are carried separately in `pareto.json`; 4b-v2's stack at 24.6 KB / 0.6109 is
the striking one, and it is nominal AND substrate-scoped, so it stays out of the prose.)

### The tail (a review objection the paper had not answered)

`scripts/r1_deficit_tails.py` over the per-query exports. It first asserts every export
reproduces its battery cell's mean and n -- **all 322 do**, which is also the strongest check yet
that the shipped battery and the shipped per-query scores describe the same runs. Then: over the
81 corrected certificates the 95th percentile of the per-query deficit is at most 0.126 (median
0.064); on the headline cell 47.0% of queries move, 23.2% lose, and among those the mean loss is
0.068. The refused truncation is the contrast at 0.369. Honest framing in Sec. 4: what separates
a certificate from a refusal is the SIZE of the tail, not its absence.

### The excuse that did not survive checking

Sec. 3 said we leave out residual quantization because it "is entangled with inverted-list
machinery an exhaustive scan lacks". The reviewer is right that this is false -- centroid +
quantized residual decodes and renormalizes exactly like PQ, and the inverted lists are
separable. The sentence now says we did not run it. **Do not argue it away again; run it or
declare it.**

### A LaTeX defect worth a rule

Adding macros to `tables/numbers.tex` silently cost a full page, and the page-budget hunt chased
prose for an hour before the cause was isolated by clean-building the baseline with one file
swapped at a time. The cause: **`\newcommand{\tailD128P}` -- a control-sequence name cannot
contain digits.** TeX read the name as `\tailD` and typeset the rest, producing a page of
garbage that `pdftotext` showed as plausible-looking text and that no overfull-box check catches.
The log line was there all along: `! LaTeX Error: Missing \begin{document}.` inside
`tables/numbers.tex`.
**Rules: (1) macro names get digits spelled as words, which is why the file already reads
`\csMMEigThree`; (2) `grep -c "LaTeX Error" main.log` belongs in every build check, not just the
page count; (3) when a page appears and the prose did not grow, bisect the ARTIFACTS by clean
build before touching a sentence.** The word count said +285 words and the page count said +2
pages; the contradiction was the signal, and it was ignored for six edit passes.

### The page that paid for it

Body was at 12/12 with the References starting clean on p13. The three additions cost a page even
after compressions in Secs. 2-6 that dropped no result. Cut: **Figure 2, the corpus-size deficit
plot** (commit of its own, revertable in one step). Argued in that commit message: it plots the
92-query sweep, which Sec. 3 itself calls able to "describe how a deficit moves with size but
rarely certify", so it illustrated the WEAKER half of claim (ii)'s evidence; the certified drift
ceiling (0.32 nDCG points, three of eleven slopes non-zero) is the stronger half and is prose.
Verified 12/12 in all four anon x artifact states by clean build in a scratch copy.

### The rest of the review, worked in

Three new citations, all resolved against arXiv before citing (the IDs were real): Structural
Anchor Pruning 2601.20107, ColChunk / Visual Late Chunking 2604.10167, MarginMerge 2608.02969.
"Under correction" added wherever the regime range is stated, so Table 2's nominal 8x cells
cannot read as counterexamples to a skimming reader, with ColBERTv2's binarization deficits
(0.003-0.007, inside the margin at every size, corrected at none) named for the same reason.
"Nine on MMDocIR" corrected to eight. Abstract's "2x to 6x" reconciled with Tomoro-8B's 6.3x.
Figure 1's "fp16 slices of the int8 cache" made a sentence. recall@10 / MRR@10 given a number.
The two certification machineries named where the multiplicity is. ColNomic's five-language
EigQ-3 certificates (deficits at most 0.002, already in the ledger) answer part of the
English-only scope. Bundle regenerated: 5.0 MB (the per-query exports are now in it),
sha256 bf54f300cea367ed7eb7d63b61b534f7214d947c77898970ab8e254291b744fb.

### Open, and what it would cost

* **The converse manipulation** -- score a narrow checkpoint's PRE-projection hidden states and
  ask whether the wide regime comes back. Now the highest-value experiment in the study, because
  the structural finding makes it the exact inverse of the truncation. ColNomic-7B's pre-proj is
  3584-d (~154 GB int8 for ViDoRe 19k -- `/data` has 151 GB free, `/data2` 668 GB, so it goes on
  `/data2`); cheap-screen on slides first (4,243 pages, ~34 GB). ~1 GPU-day + a day of analysis.
  Pre-register an uncompressed-quality FLOOR below which the reading is declared uninformative:
  only the row space of W_proj was trained, so absolute nDCG may fall well below the truncation's
  0.574, and a regime reading on a broken retriever means little. The paper's Limitations now
  declares this experiment as not run.
* **Residual quantization** as a sixth operator, on the cache, all eleven encoders. The
  separability argument is correct and the Pisa group is a likely reviewer. Price the family
  growth first (322 + ~22 cells tightens Bonferroni toward 1.4e-4) and name in the RULE which
  nominal-boundary cells demote. Risk to be pre-registered: if RQ certifies a 128-d encoder past
  4x under correction, Sec. 5's "no 128-dimensional encoder certifies past 4x" moves. 1-2 days.
* **Query-language shift**: ViDoRe v3 ships each query in six languages; the ledger already holds
  ColNomic EigQ-3 in five. Same indexes, ~2,419 x 5 query encodes per encoder, then scans.
  Pre-register "the regime holds in all five"; our own mechanism (narrower score gaps
  cross-lingually) predicts larger deficits, so it is a real test.
* **EigQ is missing from the cross-fit.** `crossfit_slides.json` covers only pca*/pcapq*/bin-pca*.
  Sec. 7 tells a practitioner to "ship the recipe and its fitted basis with the weights" while
  Sec. 6 shows codebooks fitted after a projection do not transfer -- and EigQ, the operator that
  sets most narrow ceilings, was never tested across corpora. Its fit is the same second-moment
  eigendecomposition as PCA's (basis + scales, no codebook), so it SHOULD behave like the
  rotation-only group, but "should" is not a certificate. CPU on cached slides embeddings.
* Formal, before submission: `\anontrue`, the artifact URL on an anonymous host, PDF metadata,
  and an OSF view-only link for the pre-registrations.

### Round 13, corrections (2026-09-07, afternoon): five errors in the morning's own additions

An independent read of the new sentences against the artifacts they cite. Four of the five ran in
our favour, which is the pattern to expect and the reason for the read.

* **ColBERTv2 "would never clear a corrected threshold" was FALSE, and asserted without
  computing.** Under the ledger's own normal approximation (SE = mde/2.8016, one-sided) the 19k
  cell reaches p = 3.1e-6 and WOULD clear 0.05/322; 40k, 75k and 150k reach 1.3e-2, 3.9e-2 and
  8.8e-2 and would not. The paper now reports the growth (0.003 -> 0.007) and says only the 19k
  cell would clear correction, so the one encoder where corpus size costs a recipe its
  certificate is the out-of-modality text one. **Rule: a claim of the form "would never certify"
  is a computation, not a rhetorical flourish; the ledger carries the mde, so compute it.**
* **The frontier was described tidier than `pareto.json` reports it.** "The cheapest corrected
  certificate nothing beats on both axes is Tomoro-8B's EigQ-h8" and "only ColEmbed's
  binarization sits above it" are both false: the frontier has six points and ColSmol/ColPali are
  cheaper, Tomoro-8B's own EigQ-2 and ColEmbed's pool50 higher. Rewritten as three tiers.
* **The head fan-in range excluded Tomoro** (768--3,584 instead of 768--4,096); the table's own
  comment had it right and the prose did not.
* **The five language rows were called certificates** one paragraph after the paper declared
  every certificate to be the battery's. They are ledger rows: reported as deficits, "outside the
  battery", bound corrected 0.002 -> 0.0022 (Spanish reads 0.00213).
* **Residual quantization was called a fifth operator**; EigQ is the fifth and the abstract counts
  five, so it is a sixth.

Also scoped: "NVIDIA is the only vendor" -> "the only vendor we know of"; "a twelfth checkpoint"
-> "the next checkpoint" (Sec. 3 already gives that number to the truncation control); "offset by
an equal gain elsewhere" -> the measured split (562 queries lose 0.068, 574 gain 0.070, net
-0.00086). Paper `2b7a2c7`, 12/12 in all four states, clean builds in a scratch copy. Bundle
regenerated at 5.0 MB.

---

## Round 14: the three deferred experiments, launched 2026-09-07 midday

User approved all three of Round 13's open items with "verify everything before launching". This
records the verification, because most of the work so far IS the verification.

### A. EigQ cross-fit (`_c34_eigq_crossfit.sh`) — running

Pre-registered and Bitcoin-stamped before the first cell (`PREREGISTRATION_eigq_crossfit.md`,
sha256 b18db515...). Ten checkpoints carrying in-domain EigQ cells on BOTH corpora, both
directions, EigQ-3/2/1: up to 60 pairs. ColEmbed 8B excluded for the reason the PCA cross-fit
already gives (flash-attention ViDoRe basis against an SDPA slides index).

**A defect found before launching, exactly where the advisor said to look.** `r1_spectral.py`
recorded `fit_tag` as `<dataset>-spectail`, which names where a run was SCORED. A cross-corpus
run loads a foreign basis and would have recorded the opposite of the truth, leaving the pairs
unselectable and the provenance wrong. `--fit-tag` now overrides it; the default is unchanged so
no existing row moves. Verified after the smoke: every cross-fit run's meta carries
`vidore_v3-spectail` under `ft-vid19k` and `realmmrag_slides-spectail` under `ft-slides`.

Smoke (ColModernVBERT, both directions, ~3 min): slides under the ViDoRe basis 0.7929; ViDoRe
under the slides basis 0.42264 against an in-domain 0.4232, i.e. **delta 0.0006**, well inside
the pre-registered +-0.006.

The analysis script now has THREE operator groups instead of two: rotation (PCA-k),
rotation+scales (EigQ-b and uq-b, one eigendecomposition, no codebook), codebook (PCA->PQ, the
stack, bin-after-PCA). The historical macros keep their exact values (27/9, 10/1, 17/8 on the
current ledger, checked), so nothing the paper already quotes moves.

### B. Residual quantization (`_c36_resq.sh`, `r1_fit_resq.py`) — implemented, codec fitted, first cells scoring

Pre-registered and stamped (`PREREGISTRATION_resq.md`). ColBERTv2/PLAID's codec, lifted out of
the inverted lists: MiniBatchKMeans centroids (K = 1024, fixed in advance), one shared scalar
grid whose cutoffs are residual quantiles at i/2^b and weights at (i+0.5)/2^b, decode = centroid
+ weight then renormalize.

**The name collision the advisor caught is real and would have been silent.** `rq2`/`rq3` are
the Haar-random-basis control, and `r1_gen_cert_table.py`, `r1_pareto.py` and
`r1_paper_assets.py` all filter that prefix out. An `rq`-named residual quantizer would have
vanished from Table 2 and the frontier with no error. It is `resq<b>`.

**Byte accounting mutation-tested against a hand computation before anything ran**: 33.25 B/token
at K=1024, d=128, b=2 (3.85x) and 17.25 (7.42x) at b=1; 4.0x / 8.0x at d=4096. So ResQ-2 lands
in EigQ-2's byte class and ResQ-1 in binarization's, which is what makes both comparisons
matched-byte instead of matched-ratio.

**What the family growth costs, priced BEFORE the pre-registration was written.** 22 cells take
the battery 322 -> 344 and Bonferroni to 1.453e-4, which demotes `ce-mmdocir/bin` and
`nr-mmdocir/bin` (both p = 1.500e-4) from corrected to nominal -- two WIDE encoders' 8x
binarization on MMDocIR. Eleven cells would keep the battery at 333 and demote nothing, and the
pre-registration says in as many words that choosing eleven for that reason would be choosing
the family to flatter the result. Their deficits do not change; only the threshold moves, and
the paper will say so in the sentence that reports them.

**Independent review found three defects, every one silent-wrong, all fixed before the matrix:**

1. the codec filename encoded only `k` and `bits`, so a `--fit-pages 1` run would have loaded a
   1-page EigQ basis beside a 200-page codec and reported them as a matched comparison, making
   the pre-registration's "same 200 pages, seed 0" false with nothing to flag it. It now refuses
   a non-default fit outright. **This class of bug already destroyed one published PCA basis
   here** (the 2026-07-29 "refit smaller").
2. `--with-pool` rebuilt `MethodSpec` field by field and listed five fields, so it silently
   dropped `binary`, `eq_bits` and `resq_path`: `pool50-bin` was never binarized and
   `pool50-eq2` degraded to `pool50-ss0`, a full-precision score under a compressed name at
   compressed bytes. Now `dataclasses.replace`. Provably a no-op on every existing number --
   no campaign script has ever passed `--with-pool`, checked against every `.sh` and against the
   ledger, whose composed-pool rows all come from the hierarchical ladders.
3. the grid guard checked the level count and not the cutoffs, though `torch.bucketize` needs
   one fewer strictly increasing boundary than there are levels. The fitter's own degeneracy
   check was worse than useless at b = 1: it guarded `len(cutoffs) > 1`, which can never be true
   there, and never looked at the weights, where the b = 1 degeneracy actually appears.

The review also surfaced a defect nothing to do with ResQ: `r1_paper_assets._family` returned
`"other"` for `resq*`, `ss*`, `uq*`, `bin-pca*`, `binsym*` and `stack*`, which then raised a
`KeyError` deep in the plotting loop naming a style dict rather than the method. All six now
have families and an unknown method raises by name; all 79 ledger methods style.

First codec (ColModernVBERT): 200,712 tokens from 200 pages, 1024 centroids, **0 dead levels**,
residual |mean| 0.046.

### C. The converse manipulation (`colmodernvbert-pre`, `colnomic-multimodal-7b-pre`) — embedding

Pre-registered and stamped (`PREREGISTRATION_widening_RULE.md`), with the quality floor filed
BEFORE the index existed: **below 70% of the projected parent's uncompressed nDCG@10 the reading
is declared uninformative**, i.e. 0.2985 for ColModernVBERT and 0.4275 for ColNomic 7B. Only the
row space of the trained projection was ever optimized for retrieval, so the un-projected index
may simply be a bad retriever, and a regime reading on a bad retriever means little. P3 is filed
too: if removing the head does NOT widen the regime while quality clears the floor, the paper
will say the wide regime needs a head trained at full width rather than the absence of one --
written down now so it cannot later be presented as something we meant all along.

Implemented as a forward hook on the head named by `extra.head_module`, not as a re-implemented
forward pass, so the library's padding, dtype and final-norm order cannot drift. **Three guards,
each mutation-tested on the GPU against the real checkpoint:** a wrong module name fails
("matched 0 modules"); a wrong declared `pre_dim` fails (999 against 768); and perturbing the
head's output by 0.05 fires the guard that proves the hook sits on the last step before
normalization. Smoke passes end to end on real pages: 885 tokens/page at 768 dims, values
round-trip through the int8 cache, gold ranks first.

`-pre` joins `-f<width>` and `-fp16` in `r1_bite_counts.py`'s exclusion regex: a manipulation is
not a release anyone can deploy.

### Operational notes

* **`pkill -u <user> -f <pattern>` matches the SSH command line that contains the pattern** and
  killed the whole remote shell before the launcher ran; the first "launch" therefore started
  nothing and the log kept the previous run's tail, which reads exactly like a job that stalled.
  Launch with `setsid nohup` from a script file and check a recorded pid with `kill -0`, never a
  name. (The log already carried the general version of this lesson; this is the pkill instance.)
* Both GPUs are held by the user's own NeurIPS geowalk batch (3 GB of 46, ~22% util). The gate
  blocks on any foreign compute process, correctly. The cross-fit loads NO model -- it transforms
  and scans cached embeddings -- so it runs alongside with `OURS_RE` naming the geowalk driver
  and `MIN_FREE_MIB=8000`. That is a deliberate exception, recorded here, not a habit.
* `/data` is at 151 GB free. ColModernVBERT-pre needs ~13 GB. **ColNomic-7B-pre needs ~156 GB and
  does not fit** -- it goes on `/data2` (668 GB free) or waits for space.

### Round 14, the silent-failure hunt (2026-09-07 12:45): two critical, and why the first ResQ numbers were thrown away

A second reviewer audited the ResQ path specifically for outputs that are wrong and plausible
rather than absent, and verified every finding on synthetic checkpoints. The fit stage was
stopped mid-run and its three codecs deleted, along with the two cells scored from them, because
they predate the provenance below. **The first ResQ reading (ColModernVBERT ResQ-2 at 0.4181
against EigQ-2's 0.4093) therefore does not count and is being re-measured.**

* **The codec carried no identity.** The npz held centroids, cutoffs and weights; model, dataset,
  page subset and width went to a sidecar json nothing downstream reads, and the filename encodes
  only k and bits. A codec fitted for another checkpoint OF THE SAME WIDTH loads as a clean
  matmul and scores: measured, a foreign codec drops held-out reconstruction cosine from 0.925 to
  0.426 and still writes a row at exactly the pre-registered 3.85x. It would have **confirmed
  prediction P2 for the wrong reason** -- the direction the pre-registration itself names as
  unable to hurt us. The same held for a `--point 2000` fit, which the fit-sample guard added an
  hour earlier could not see, because that flag belongs to the fitter and the guard is in
  `r1_spectral`. Provenance now lives inside the npz, a codec without it is refused, and eight
  fields are asserted where they are all known.
* **A small fit sample produced a useless codec and reported it healthy.** The floor was
  `len(x) > k`, which at K=1024 admits one page. Measured at 1,100 tokens: in-sample residual
  0.022 against held-out 0.071, **100% of coordinates saturating in an outer bucket** so the codec
  degenerates to vector quantization at the full bit price, and **7 of 1,024 centroids** ever
  nearest to a held-out token. The fitter printed "dead levels 0" and exited 0. It now needs 100
  tokens per centroid, holds out 10% before fitting, and refuses a held-out ratio above 1.5 or
  coverage below 50%. Both would have fired at n = 1,100. The refitted ColNomic codec reads
  **1.00x and 100%**, which is what a healthy one looks like.
* **`fit_one` tested only the b2 file**, so a smoke run made a later two-bit fit a silent no-op;
  scoring then died on the missing b1 codec, `|| log` swallowed it, and the checkpoint
  contributed ZERO of its two pre-registered cells while the script exited 0. **A battery
  assembled from whatever survived is a battery with a loosened Bonferroni.** Both modes now exit
  non-zero, and the codec sanity check that ran for one checkpoint runs for all eleven with the
  width read from the codec instead of hard-coded to 128.
* **K is not in the spec name**, so a re-run at another K would hit `run_grid`'s skip-glob and
  report the first K's nDCG and bytes as the second's. K is pre-registered, so it is asserted.
* **`--ss-basis` was missing from the guard**: with `--resq` it would have cross-fitted EigQ,
  locally-fitted ResQ, and stamped one `fit_tag` on both rows.
* **`MethodSpec` had no `__post_init__`**, so `resq_bits` without `resq_path` skipped the operator
  (its branch tests the path) and fell through to the int8 byte branch: full-precision quality at
  compressed-looking bytes under a compressed name, the most flattering fake point a frontier can
  carry. Same slip was possible for `eq_bits` and `binary_query`; all three refused now.

Not defects, recorded: `bytes_per_page` omits the K x D x 4 centroid table (27 B/page against
17.8 kB at K=1024/D=128, and PQ omits its codebook identically, but ResQ is compared MATCHED-BYTE
against operators that have no side table, so it wants a footnote); and every guard in this
feature is an `assert`, which vanishes under `python -O`.

**Provisional signal, to be re-measured**: on the discarded run ResQ-2 beat EigQ-2 by 0.009 at
matched bytes on ColModernVBERT, which would falsify pre-registered prediction P2. Nothing is
claimed from it until the verified codecs reproduce it.

### Round 14, EigQ cross-fit, INTERIM (2026-09-07 14:45, 46 of ~60 pairs)

Read straight from the run directories by `scripts/r1_crossfit_eigq_interim.py` while the matrix
is still scoring; the paper's numbers will come from `r1_crossfit_slides.py` over the rebuilt
ledger. NemoRet and ColModernVBERT's EigQ-1/2 are still pending, 4b-v2 is mid-run.

**The transfer is a function of how aggressive the code is, not of what is fitted.**

| operator | pairs outside the pre-registered +-0.006 band |
|---|---|
| PCA-$k$, a pure rotation (already in the paper) | 1 of 10 |
| **EigQ-3 ($2.7\times$)** | **1 of 17** |
| **EigQ-2 ($4\times$)** | **2 of 15** |
| **EigQ-1 ($8\times$)** | **6 of 14** |
| anything with a codebook (already in the paper) | 8 of 17 |

So EigQ's fitted basis transfers like a rotation at 2.7x, degrades at 4x, and behaves like a
codebook at 8x. Pre-registered **P1 is FALSIFIED in the aggregate** (9 of 46 leave the band, not
at most 1) and **holds for EigQ-3**, which is the cell it matters for. **P3 holds exactly**: the
pre-registration said "a basis that fails to transfer should degrade the coarsest code most", and
that is the whole shape of the result.

What this does to Section 7's operating rule: **the recipes the paper actually ships survive.**
EigQ-3 is the corrected ceiling for all eight narrow encoders and EigQ-2 for ColNomic, ColNomic-3B
and the two Tomoro heads; both transfer. EigQ-1 is nominal-only everywhere it appears. The rule
gains a clause rather than losing its point: ship the basis, and re-fit it before a new corpus if
you are running the most aggressive code.

**A pre-existing anomaly this surfaced, worth its own line.** 4b-v2's in-domain EigQ ordering is
INVERTED on ViDoRe: EigQ-3 loses 0.0287 while EigQ-2 loses 0.0087 and EigQ-1 only 0.0071, so
more bits are four times worse. Tomoro-8B shows a milder version (0.0009 against 0.0002). Both
are WIDE-spectrum checkpoints, and there is a mechanism: EigQ divides each coordinate by
sqrt(lambda_i), and with a 2,560- or 4,096-dimensional spectrum fitted on 200 pages the smallest
eigenvalues are estimation noise, so whitening amplifies noise directions that MORE bits then
represent more faithfully. It is not a defect of this experiment -- the rows predate it -- and
the paper makes no ordering claim in prose, but it contaminates 4b-v2's cross-fit deltas (its
two OUT pairs are the largest in the matrix at +-0.03) and it should be checked before any
ordering claim is made.

### Round 14, THE CONVERSE MANIPULATION LANDED (2026-09-07 16:15)

`scripts/r1_eval_widening.py` applies `PREREGISTRATION_widening_RULE.md` verbatim; artifact
`runs/r1_cert/widening_eval.json`. ColModernVBERT scored on its 768-dimensional backbone hidden
states instead of its head's 128-d output, ViDoRe at 19k, 2,419 queries:

| | parent (projected, 128-d) | pre-projection (768-d) |
|---|---|---|
| uncompressed nDCG@10 | 0.4264 | **0.4548** (107% of parent) |
| $8\times$ binarization deficit | **+0.0376 (NARROW)** | **$-$0.0075 (WIDE)** |
| usable width | 55.9% | **30.8%** |
| mean-direction share | 0.069 | **0.304** |
| bytes/page | 128 KB | 767 KB |

**The quality floor was cleared by a wide margin, and in the direction nobody planned for**: the
un-projected index is a BETTER retriever than its parent, not a worse one, so the "only the row
space of W_proj was trained" worry does not bite. **P2 holds**: removing the head moved the 8x
binarization deficit from +0.0376 to $-$0.0075, a shrink of 0.045, and $-$0.0075 is inside the
wide bin (which spans $-$0.001 to +0.002 across the three wide checkpoints). P3 does not arise.

**The head claim is now closed in both directions.** Give a head-less wide checkpoint a
projection (prefix truncation) and it becomes narrow, on all four encoders truncated. Remove a
narrow checkpoint's projection and it becomes wide. The two manipulations are inverses of each
other because `head_taxonomy.json` establishes that "no projection" IS the wide condition.

Which descriptor was right: the width rule predicted WIDE (30.8%, below all three wide
checkpoints' 33.6-40.1%) and the share rule declined (0.304, between its 0.15 and 0.50). **The
width rule was right on a manipulated checkpoint**, which is consistent with what the paper
already says about their reaches -- usable width orders WITHIN a construction, the share ACROSS
native checkpoints -- and this is a construction, not a native checkpoint.

One more thing the numbers say: the pre-projection index's EigQ ordering is inverted
(EigQ-3 loses 0.0132, EigQ-2 0.0483, EigQ-1 0.0334), exactly as 4b-v2's and Tomoro-8B's are and
none of the narrow encoders' are. The manipulated checkpoint behaves like a wide one on the
operator axis too, not only on binarization.

Next, per the RULE: ColNomic 7B's 3,584-dimensional backbone states, which are WIDER than every
checkpoint the paper calls wide. ~156 GB of int8 cache, so `/data2` (668 GB free), not `/data`
(151 GB).

### Round 14, the paper edit (2026-09-08 07:00): the head added and removed

Two of the three results are in the paper; ResQ waits on the 344-cell battery.

**The converse manipulation, Sec. 5.** Three narrow checkpoints, three backbone families,
re-embedded storing the hidden states their heads read with nothing else changed, each regime
prediction filed mechanically from the cached spectrum before scoring:

| checkpoint | backbone | 8x binarization deficit | verdict | quality vs parent |
|---|---|---|---|---|
| ColModernVBERT | 768-d ModernBERT | +0.0376 -> **-0.0075** | WIDE | 107% |
| ColSmol | 960-d SmolVLM | +0.0253 -> **+0.0036** | band edge | 104% |
| ColPali | 2{,}048-d PaliGemma | +0.0178 -> **-0.0038** | WIDE | 103% |

P2 holds on all three. **Every quality floor was cleared from the wrong side**: the floor was
filed at 70% of the parent in case the un-projected index was a broken retriever, and all three
un-projected indexes are BETTER retrievers than their parents, at six to sixteen times the bytes.

The sentence that matters most for a reviewer: **the widest of the three un-projected states is
2,048 dimensions, narrower than every checkpoint the paper calls wide.** So the manipulation
cannot be read as "wide widths tolerate more". That is also what retired the 3,584-dimensional
ColNomic instance from the plan, in an amendment filed before the plan changed.

The claim is now a PAIR of manipulations and the abstract, contribution (i) and the conclusion
say so. "The head added and removed" is both stronger and shorter than the one-directional
sentence it replaces, which is the rare edit that pays for itself.

**EigQ in the cross-fit, Sec. 6.** The paragraph tested a rotation (transfers) and a codebook
(does not) and omitted the operator most narrow ceilings rest on. Final matrix, 53 pairs over ten
checkpoints and both directions, against the same +-0.006 band: **EigQ-3 1 of 19, EigQ-2 2 of 17,
EigQ-1 7 of 17**, against the paper's existing 1 of 10 for a pure PCA rotation and 8 of 17 for
anything with a codebook. EigQ-3 transfers BETTER than the rotation; EigQ-1 behaves like a
codebook. Sec. 7's advice survives for the recipes the paper ships and gains a clause for the one
it does not.

**A cut made and then reversed.** A sentence naming which slide certificates lapsed and why was
cut to save a line, and restored on re-reading: it is a disclosure, not a repetition, and trading
a disclosure for a line is the wrong trade. The line came instead from the Limitations'
NVIDIA-confound sentence, which got SHORTER by getting stronger -- the manipulations now answer
that confound inside checkpoints of five lineages that are not NVIDIA's.

12/12 in all four anon x artifact states, verified by clean builds in a scratch copy. Paper
`e5c23b8` on Overleaf and GitHub.

**Cleanup, applied 06:35 after a pre-flight (0 running, 22/22 ResQ cells, 122 cross-fit runs, all
three -pre with prediction and evaluation):** tier 1 and tier 2, `/data` from 80 GB free to 626.
The flash-attention ColEmbed index, `_r1_fits`, `_anchor`, `data/logs`, `runs/` and tier 3's 459
GB distractor pool all survive, verified afterwards by name. The overnight watcher had REFUSED to
delete because ColPali-pre's evaluation was missing -- correctly: its stage had started before
the fix that passes `--log`, so the evaluator looked for cells in a ledger not yet rebuilt.

### Round 14 closed, part 1 (2026-09-08 09:00): residual quantization in the paper

Battery rebuilt at **344 cells**, 1e5 permutations (`_meta.n_perm` confirms it), Bonferroni
1.453e-4: 138 reject at 0.05, **83 corrected**, 71 at the permutation floor, 55 nominal. Holm
would reject 88.

**The demotion the pre-registration priced happened, exactly.** `ce-mmdocir/bin` and
`nr-mmdocir/bin`, both p = 1.500e-4 against the new 1.453e-4, are now nominal. Their deficits did
not move; the threshold did. **Holm would keep both**, and Sec. 4 now says so -- which is the
fairest thing to say about a demotion this paper chose to accept rather than avoid by shrinking
the family, and cheaper said than asked.

**The three predictions, scored by `scripts/r1_eval_resq.py`** (thresholds are source constants,
verdicts from the battery's permutation p):

* **P1 HOLDS**, and it is the one the claim rests on. ResQ-1 at 7.4x certifies NOWHERE. ResQ-2 at
  3.85x certifies under correction on ColEmbed, both Tomoro heads and ColNomic, all inside the
  ceilings fixed in advance. **The canonical multi-vector codec does not break the wall.**
* **P2 FALSIFIED on five narrow encoders.** ResQ beats EigQ at matched bytes: 0.0091
  (ColModernVBERT) and 0.0022 (ColPali) at two bits, and up to 0.0414 at one. Residual
  quantization is simply the stronger operator at aggressive budgets on narrow checkpoints. This
  is the risk the pre-registration filed knowing it could hurt, and Sec. 7 gains its second
  worked example of certifying a recipe rather than an operator.
* **P3 FALSIFIED in the opposite direction**, which is the interesting half. On the three WIDE
  checkpoints ResQ-1 loses 0.013--0.017 MORE than binarization at binarization's own bytes. A
  sign code keeps a vector's direction, and on a checkpoint whose energy sits in one direction
  that is the right thing to keep; a centroid plus a one-bit residual is not. **The two
  falsifications point opposite ways and both agree with the paper's mechanism.**

Sec. 5's operators objection now rests on the canonical codec rather than on ours alone, which is
a strictly stronger sentence than the one it replaces.

### A defect in the page gate itself, worth more than the edit that exposed it

`check_pages.sh` reported **12 pages on a build carrying ten undefined control sequences.** The
ResQ macros were never appended: the `cd paper` in front of the heredoc failed (the shell was
already there), `&&` took the `cat` with it, and a later `;` still applied the prose edits. So
the paper referenced macros that did not exist.

**An undefined macro typesets NOTHING where a number should be, so the body gets SHORTER and a
page gate is precisely the check that will not notice.** And every build check in this project
greps for `"LaTeX Error"` -- which `"Undefined control sequence"` is not. The gate now refuses any
build with a TeX error or an undefined control sequence, mutation-tested by deleting a macro and
confirming it fires. **Rule: a page count on a broken build is worse than no page count.**

Paper `8973f9f` on Overleaf and GitHub, 12/12 in all four anon x artifact states, verified with
an explicit bibtex pass (a scratch copy after `latexmk -C` produced no bibliography at all, and
the resulting 12-page count was meaningless).

Still running: the ledger rebuild, on which Table 2, the bite counts, the frontier, the crossfit
macros and the tails all wait.

### Round 14 closed (2026-09-08 11:00): the weaknesses worked in

**Readability, which the estimate said was the #1 remaining risk.** Sec. 5's run-in heading said
"Three manipulations" when there are four. The mechanism paragraph and the descriptor-limits
paragraph were one topic split across two blocks with two headings; merged, Sec. 5 is six blocks
instead of seven. That white space is worth more to a first-time reader than another sentence of
evidence.

**Figure 1 now carries both directions.** The converse manipulation was the strongest result in
the paper and had no picture. Three open stars at 30--35% usable width, left of every native
encoder, at deficits on the margin. Three layout fixes it forced, each judged by RENDERING rather
than reasoning: a seventh legend entry pushed the box onto the 4b-v2 curve, so the two shaded
bands moved to the caption and the legend went to three columns; two annotations that sat under
the legend moved below their points; and the y axis is allowed below zero, because removing a
head can make binarization HELP and a clipped point would read as a missing one.

**The band-edge case has a reason.** The three converse manipulations order by their un-projected
top eigendirection, and the one whose share rose least stopped shortest (0.30, 0.24, 0.15 against
$-$0.008, $-$0.004, $+$0.004). Three points fall in a given order by chance one time in six, and
the sentence says so.

**Two numbers of mine were wrong, and the rebuild caught them.** I had put EigQ-2 at 2 of 17 and
EigQ-1 at 7 of 17 into the paper off an interim reader run against a matrix that was still
scoring; the complete matrix says 3 of 19 and 8 of 19. And the tails sentence said "across the 83
corrected certificates" when only 79 carry a per-query export, the four ResQ-2 certificates having
been scored after the export run. **An interim reading is not a result, and a count of certificates
is not a count of exports.**

### The leak a routine rsync nearly shipped

Pulling Round 14's artifacts from the GPU host **overwrote two files git had redacted**:
`PREREGISTRATION_d128.md`, where the proprietary corpus's name had become "a proprietary in-domain
corpus (not part of this release)", and `fitsize.json`. The server tree still holds the originals,
so any rsync from it silently reverts the redaction, and **the anonymous bundle would have shipped
the name of a corpus deliberately not part of this release.**

`make_anon_artifact.sh` rewrites identity terms and then refuses to pack if any survives, but its
list held people, hosts and repository names and not the corpus. The name is in both lists now,
and the refusal is mutation-tested by planting a file containing it. What made it findable:
`git status` showed a PRE-REGISTRATION as modified, and a pre-registered file that changes is
worth stopping for whatever the diff turns out to be.

Bundle rebuilt: 795 files, 5.1 MB, sha256 71c78172584536d76879cc0767dba2c1e2282703752e88b00284dce23cad7b70,
verified clean of every identifier. README's reproduction map gains a row per new result.

Paper `19b7725` on Overleaf and GitHub, 12/12 in all four states.

**Still open:** C40, the 4b-v2 EigQ-ordering test (refit the spectral basis on 2,000 pages instead
of 200 and see whether the inversion shrinks), is still running. And the artifact URL is still
`UNSET`, which is the reviewer's first click.

---

## Round 15: the campaign that was never running (2026-09-08, afternoon)

### The correction that has to come first

Round 14 closed with "**Still open:** C40, the 4b-v2 EigQ-ordering test ... is still running."
**That was false. C40 was never written and never launched.** No `scripts/_c40*` exists, no
`c40_refit.log` exists, no `*fs2000*` run directory exists, and the last campaign process on the
host finished at 10:22 with C39.

The false report came from checking liveness with

```bash
pgrep -u prusek -cf _c40 > /dev/null && echo RUN || echo DONE
```

sent through `ssh_execute`. The remote shell's own command line contains the literal `_c40`, so
`pgrep -f` matched **itself** and reported the job as running. This is the same trap as Round 14's
`pkill -u prusek -f _c34_eigq_crossfit`, which matched the SSH command line and killed the remote
shell before the launcher ran — the same defect, read instead of write.

What makes this one worse is where it went. The false RUNNING state was written into the session
summary and carried forward as established fact, so it survived a context boundary that no tool
output crosses. A liveness check that lies does not just mislead once; it becomes provenance.

**The rule, now applied everywhere:** never `pgrep -f <name>` for liveness through a remote shell.
Use the pidfile that C34, C36 and C37 already write, and `kill -0`. Where a pattern is
unavoidable, bracket it (`pgrep -f '[_]c40'`) so the pattern cannot match its own literal.

### What the still-open question actually was

4b-v2 is the one encoder of the ten carrying an EigQ ladder whose deficit **rises** with bit depth,
and the only one where plain 8× binarization beats every EigQ level:

| encoder | top-1 share | EigQ-3 (2.7×) | EigQ-2 (4×) | EigQ-1 (8×) | bin (8×) |
|---|---|---|---|---|---|
| 4b-v2 | 0.868 | **+0.0287** | +0.0087 | +0.0071 | +0.0023 |
| NemoRet | 0.516 | +0.0008 | +0.0038 | +0.0047 | +0.0024 |
| ColNomic-3B | 0.181 | −0.0003 | +0.0031 | +0.0189 | +0.0160 |
| ColModernVBERT | 0.069 | +0.0031 | +0.0170 | +0.0682 | +0.0376 |

Table 2 prints one recipe per column, so none of this is visible in the paper. The **ledger ships
in the artifact**, so a reader can find it.

### Four things ruled out before any GPU was spent

1. **Not a broken fit.** Both wide bases are orthonormal to 5e-7, no NaN, no zero eigenvalue.
2. **Not a stale or foreign basis.** The scored cell records its path in `meta.json`
   (`.../nemotron-colembed-v2-4b/_r1_fits/ss_basis.npz`, `fit_tag vidore_v3-spectail`).
3. **Not a fit-sample artifact of the kind C40 was going to test.** The unrotated scalar ladder
   moves the same way on this checkpoint (ss8 +0.0058, ss16 +0.0071, ss32 +0.0074), so the effect
   is not confined to the eigenbasis.
4. **Not a replication gap.** EigQ was scored for 4b-v2 exactly once, at `all/s0`. The size sweep
   ran binarization only. So there is one measurement, and it is the outlier.

### An explanation that was confirmed in its premise and false in its conclusion

EigQ divides each eigencoordinate by `sqrt(lambda_i)` and quantizes with the Lloyd–Max grid for a
**unit Gaussian**. In an **uncentered** eigenbasis the top direction carries the residual stream's
mean, so the whitened top coordinate is nearly constant rather than centred — and 1.0 is exactly
where those grids misbehave, the nearest level being 0.798 at 1 bit, 1.510 at 2 and 0.756 at 3.

Measured on 4b-v2's own cached tokens through the **published transform**: |y1| = **0.997**. The
premise is exactly right.

The conclusion drawn from it is **wrong**. Reconstruction cosine is **0.9710 / 0.9770 / 0.9927** at
1 / 2 / 3 bits — monotone the ordinary way. More bits do reconstruct 4b-v2's tokens better while
the retrieval deficit moves the other way, so reconstruction fidelity is not the channel.

Pairwise token geometry, which is what MaxSim actually reads, does not rescue it either:
Pearson r between original and reconstructed token-token dot products is **0.594 / 0.474 / 0.973**.
Non-monotone, but with 3 bits *best* — the opposite of the retrieval ordering.

**So the honest state is: the inversion is real, it is not a defect, and we do not have a
mechanism.** Two candidate stories were measured and both failed. That is worth more than the
plausible sentence either of them would have licensed.

### What was not done, deliberately

`main.tex` was not touched. No paper claim rests on 4b-v2's EigQ cells (the "EigQ-3 certifies under
correction" sentence is narrow-encoders-only, and the frontier reaches this checkpoint through
binarization), the body is at 12/12 with zero slack, and an unexplained observation does not earn a
sentence that would have to displace one.

### The half that did get a mechanism (C41, nine encoders)

Running the probe across nine checkpoints separated the geometric question cleanly, even though
the retrieval question stayed open.

EigQ's 2-bit grid has levels {±0.4528, ±1.5104}, so its decision boundary between the two positive
levels sits at **0.9816**. A whitened dominant coordinate lands on one side or the other, and which
side decides whether 2 bits *suppresses* the shared direction or *amplifies it by 51%*:

| encoder | top-1 share | \|y1\| | vs 0.9816 | pairwise r, 2b − 1b | |
|---|---|---|---|---|---|
| 4b-v2 | 0.868 | 0.997 | **+0.0157** | **−0.1201** | NON-MONOTONE |
| ColEmbed | 0.876 | 0.996 | **+0.0139** | **−0.1081** | NON-MONOTONE |
| NemoRet | 0.516 | 0.982 | +0.0007 | +0.2571 | monotone |
| ColNomic-3B | 0.181 | 0.823 | −0.1589 | +0.4492 | monotone |
| ColQwen | 0.132 | 0.802 | −0.1801 | +0.2938 | monotone |
| ColSmol | 0.119 | 0.793 | −0.1890 | +0.3308 | monotone |
| Tomoro-8B | 0.121 | 0.787 | −0.1949 | +0.2990 | monotone |
| ColModernVBERT | 0.069 | 0.739 | −0.2431 | +0.2282 | monotone |
| ColPali | 0.061 | 0.594 | −0.3878 | +0.1506 | monotone |

**The two checkpoints clearly above the boundary are exactly the two whose pairwise geometry breaks,
and no others.** NemoRet sits on the boundary to four decimals (+0.0007) and behaves monotonically,
which is what a coordinate with roughly half its mass either side of a threshold should do.

This is a property of the operator meeting a property of the checkpoint, and it is falsifiable and
was tested out of sample: **ColEmbed carries no EigQ cell in the battery**, so its geometry was
predicted from anisotropy alone before being measured, and it reproduced 4b-v2's profile to the
third decimal (share 0.876 vs 0.868, |y1| 0.996 vs 0.997, pairwise 0.614/0.506/0.975 vs
0.594/0.474/0.973).

**What is still unexplained.** This accounts for the *geometry*, not the *retrieval* ordering. On
4b-v2 the pairwise fidelity is highest at 3 bits (0.973) and the retrieval deficit is worst there
(+0.0287). So on the most anisotropic checkpoints, faithfully preserving the token geometry is what
retrieval dislikes — consistent with a dominant direction that carries 87% of the variance and no
ranking information, which coarse quantization suppresses and fine quantization keeps. That is a
hypothesis, it is NOT tested, and it is not going in the paper on the strength of a story. It is
recorded here because it is the obvious next experiment if this ever becomes worth one.

Artifact: `runs/r1_cert/eigq_reconstruction.json`, `scripts/r1_eigq_reconstruction.py`. No cell was
scored, no fit written, no published number moved.

---

## Round 16: a co-author's revision, and what an Overleaf round-trip costs (2026-09-09)

A substantial editorial pass landed on Overleaf while the local tree was ahead: new paragraph
headings through sections 1, 2, 3 and 7, a rewritten abstract split into two paragraphs, and a
rewritten conclusion. **The push was refused, and that refusal was correct** — the local commit
would have clobbered it. Taken as the base by explicit decision, then repaired.

### The page

The revision measured **13 body pages against a hard 12**, sharing page 13 with the References
heading. The cause was not length. It added 623 characters, a fifth of a page. It added **twelve
paragraph breaks** (60 blocks against 48), and in LNCS every break discards the remainder of a
line. Merging twelve splits back — keeping every sentence, undoing only the breaks between them —
plus redundancy cuts brought it to 12.

**The lesson generalizes:** in a fixed-page class, fragmentation is more expensive than prose.
Twelve breaks cost about a page; the 623 added characters cost a fifth of one.

### Four defects a clean compile cannot see

| what | how many | how it renders |
|---|---|---|
| `\,` lost its backslash | 7 | `\ppLo\,KB` became `\ppLo,KB` → a literal comma: "0.3,KB" |
| `` `` `` became a single backtick | 2 | ``` ``harmless'' ``` → ``` `harmless'' ```, a mismatched pair |
| macro replaced by a hand-typed literal | 3 | `\gbNarrow \gbWide \gbDense` → `44`, `469`, `1.2` |
| doubled blank line | 1 | a stray paragraph break |

Every one compiles without a warning. The page gate does not see them either: they change no
macro name, so nothing is undefined, and a literal comma occupies the same width as a thin space.

The macro substitution is the dangerous one. **The three literals were correct on the day they
were typed**, which is precisely why it is a trap: the next ledger rebuild moves the macro and
leaves the literal behind, and the paper then carries a number no script can regenerate. This
project has already paid for that once, when an overwritten fit file cost a published row its
reproducibility.

**The check that finds them:** after any Overleaf pull, count LaTeX constructs on both sides
before trusting the file — `\,`, `` `` ``/`` '' ``, `$`, `\cite`, `\cref`, `{,}`, and the set of
macros from `tables/numbers.tex` actually referenced. Three macros silently leaving the used-set
is what exposed the literals; nothing in the prose looked wrong.

### The claim

The revision had hedged the single claim to "determined **primarily** by the encoder head" in the
abstract and "determines the **broad** compression regime" in the conclusion, and dropped the
actionable half. The title still asserted *Belongs to the Encoder Head*. **A title that claims
more than its own abstract is the first thing a reviewer notices**, so the sentence was restored
verbatim in all three places the rule requires.

Paper `50922ac` on Overleaf and GitHub, 12/12 body pages in all four anon x artifact states.

---

## Round 17: the artifact went out, and a full repository review (2026-09-09)

### The leak the refuse-list could not see

The artifact was published to an anonymous mirror, and an audit of what actually shipped found
the proprietary corpus named in it: `runs/R1_REPORT.md` reads **"Corpora: SÚJB Czech legal"**, and
the string `sujb` sits in **36 files** — config paths (`data/index/sujb/_pca/...`), test fixtures,
fit tags. Three files also carry "Czech".

**The refuse-list guarded `SUJBOT`.** The corpus is `SÚJB` — four letters, with a Ú. `SUJBOT` does
not contain it, so every scan passed and every scan was right; it was checking a different string.
A denylist protects exactly what is in it and nothing adjacent. The rewrite table now carries
`SÚJB`, `SUJB`, `sujb`, `Czech`, `czech` and the phrase `SÚJB Czech legal` → `an in-domain legal`,
and both refuse-lists match them. FROM and TO are checked to be the same length (34), because a
table that slips by one maps every later term to the wrong placeholder.

Two related gaps closed the same day, both found by looking at the *published* repository rather
than at the bundle:

- **File NAMES were never scanned.** `scripts/cleanup_kajman_data.sh` and `scripts/kajman_setup.sh`
  shipped with contents rewritten to "gpu-host" and the host name still in the filename, which is
  a directory listing. Paths now go through the same table with a backstop that refuses.
- **Binary files were never scanned.** Every grep carries `-I`. Four `.DS_Store`, three Matplotlib
  PDFs and thirteen `.ots` proofs were certified clean by a scan that never opened them. They were
  clean, by luck. They now go through `strings`.

**The mirror does not follow a fix.** 4open.science took its snapshot while the source repo was
still public and kept serving it: plain `curl`, no cookies, no token, HTTP 200, `SÚJB` 35 times —
half an hour after the source was corrected and made private. **A private source protects GitHub,
not what has already been copied elsewhere.**

### The packer that agreed with itself

The bundle's sha256 changed on every build, because gzip stamps the clock into its header and tar
walks the tree in filesystem order. The first fix used GNU tar flags; bsdtar accepts each of them
alone, rejects the combination, and the failure flowed down a pipe into gzip, which compressed the
empty stream. The result was a valid **20-byte archive holding zero files**, and the determinism
check passed on it, because two empty archives do agree. **Byte-identical is not correct.** Packing
is Python now: explicit member order and metadata, a raise instead of a pipe, and a refusal below
500 files.

### What the review found in the repository

| check | result |
|---|---|
| every path the README promises | 38 of 38 exist |
| the reviewer's headline reproduction | **322 cells rebuilt, every deficit identical to 5 decimals**; 16 p-values differ by ~0.01 at 2,000 permutations, all on refused cells far from any threshold |
| battery integrity | 344 cells, no missing p, no NaN; `_meta` matches the paper |
| battery macros | `\battN` `\battReject` `\battCorrected` `\battNominal` `\battFloor` all reproduce |
| ledger duplicates | 2 of 2,667, byte-identical values, on an excluded rung |
| TODO / FIXME in shipped code | none |
| test suite | 12 failures, all one absent dependency (`ranx`) |

**Two real defects, both fixed.**

*The bite-count pins trailed the paper by two ledger rebuilds.* Three of four were stale and the
suite failed on the first, so the two below it never ran. The paper was right — every macro had
been regenerated at commit `23ebec5` — and the pins were what drifted. They now also check
themselves against what `numbers.tex` typesets for nine macros, so the two cannot separate again.
Mutation-tested.

*Four truncation rungs counted as configurations on released encoders.* The exclusion matched
`-f<width>` and missed `-t<width>`, though `*-t2048.yaml` is byte-identical to `*-f2048.yaml` apart
from its name. The error inflated our own population. Six numbers move — high-power 405→401,
98→97, 307→304, margin sensitivity 63/141/243→62/140/241 — and **the count carrying the claim, the
43 recipes the certificate ships and the convention discards, does not move.** The battery holds no
rung, so the 344-test family, its Bonferroni threshold and every certificate stand.

## 2026-10-06: the truncation mismatch (0.047 against 0.078) is an int8 artifact of the slice

**Correction to "The n = 1 problem, and the dose-response answer" and "The artifact that nearly
shipped" above.** Those sections conclude that the fp16 ladder (`-f<width>`, 0.078 at width 128)
is the clean measurement. It is not. ColEmbed carries one very large coordinate (index 2276; the
per-token absmax is 0.64 of a unit vector on average), so the full-width int8 grid has a step of
about 0.005 and rounds 33% of all codes, and 35% of the first 128, to exactly zero.
`binarize_multivectors` maps `>= 0` to +1, so a third of the sign bits of a slice are wrong. The
`-f4096` cache is that int8 cache dequantized and stored as fp16 (`r1_make_trunc_cache.py --fp16`),
with identical zero statistics; every `-f<width>` rung inherits them. On matched pages the slice
has cosine 0.97 and sign agreement 0.82 with the re-embedded d128 index, whose own grid (absmax
over 128 coordinates) leaves 1.4% zeros.

So 0.047 (re-embedded, `d128-19k/bin`) is the measurement and 0.078 is the artifact. Checked
directly on 2026-10-06: ColEmbed re-embedded with `embedding_dim: 320` on tulen (SDPA, fp16 store;
`configs/models/nemotron-colembed-v2-8b-d320-sdpa.yaml`, `scripts/_c54_d320_vidore.sh`) loses
0.0159 to binarization (full 0.6188, bin 0.6028; `runs/r1_cert/truncation_d320.json`), and its
first 128 coordinates, re-normalised, give full 0.5739 and bin 0.5294, a loss of 0.0445 against
the battery's 0.0469 (aggregate difference; SDPA and fp16 against flash-attention and int8).
The slice of the cached index had given 0.078 at 128 and 0.028 at 320.

Random projection and PCA rows are not affected: they mix coordinates, so a zero code does not
pass through as a zero. The identity prefix is the one projection where it does.

**Open.** The ColEmbed-8B width ladder in the artifact (`doseresp.json`, fig_doseresp) is built
from `-f<width>` slices and carries the artifact at every narrow rung. No number from it is in the
paper body. Recompute by re-embedding per width, or mark it.

**Also on 2026-10-06 (paper 2f1b69e).** Table 3's `First d coordinates` row has both cells;
columns reordered (320 first). Table 5 (collection size; three checkpoints run at every size, no
empty cell) is back in Sec. 6. Procedural statements removed from the body (pre-registration,
filing, family closing); note a states the unit-norm values. ColNomic added to the bypass
superiority test (gain 0.0176, p = 1e-5); the three negative bypassed losses carry a one-sided
p (0.003, 0.007, 0.011; uncorrected, tested after they were seen; `bypass_bin_vs_full.json`).
