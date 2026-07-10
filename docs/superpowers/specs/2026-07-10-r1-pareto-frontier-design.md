# R1 — Quantization–Quality Pareto Frontier for Late-Interaction Retrieval on Small Corpora

**Status:** approved design (2026-07-10) · **Target:** ECIR 2027 full paper (deadline ~Oct 2026)
**Fallback chain:** ECIR reproducibility track → ReNeuIR / SIGIR short.

## 1. Problem & novelty claim

**(Reframed 2026-07-10 after the novelty check — see
`docs/research/2026-07-r1-novelty-check.md`.)** Text-side late-interaction compression
(ColBERTv2 residuals, PLAID, MUVERA) is calibrated on 100k–8.8M-doc corpora; ColPali-family
compression work evaluates on ViDoRe (500–26k pages) — *incidentally* small, never treating
scale as a variable. The precise gap this paper fills, differentiated from the three closest
works: (a) **corpus scale as a swept variable** (500 → 150k, fixed queries) — no prior work
sweeps it; (b) **joint 3-axis measurement** {index bytes, query latency, nDCG} — HAKARI-Bench
(arXiv:2606.22778) maps a small-corpus Pareto frontier but text/code-only and explicitly
without latency; (c) **composed recipes** (pool × PCA × PQ × binary × FDE), not single
methods — "Multi-Vector Index Compression in Any Modality" (arXiv:2602.21202) compares 4
methods on ViDoRe but singly, at one scale, no latency; (d) **MUVERA in the exact-scan
regime** where its ANN advantage is void; HPC-ColPali (arXiv:2506.21601) reports
storage+latency+quality jointly but one corpus, one recipe family, no scale sweep. Our T241
spike (pool-50% + PCA-256 + PQ-64 = 0.836 nDCG@10 at 128× on 517 pages) is one point on this
unmapped surface. Timing note: the LIR workshop at ECIR 2026 (arXiv:2511.00444) signals
fast-forming competition in exactly this niche — speed to submission matters.

## 2. Research questions

- **RQ1 (frontier):** What is the Pareto frontier {index bytes, query latency} × nDCG@10
  for late-interaction retrieval on 500–150k-page corpora, and where is the knee?
- **RQ2 (scale, headline):** Is the knee position a function of corpus size (distractor
  density)? Hypothesis: compression tolerance shrinks as the corpus grows — high
  compressibility is a *small-corpus* property invisible to MS-MARCO-calibrated literature.
- **RQ3 (methods):** Which compression families dominate which byte-budget classes, and do
  they compose (pooling × PCA × PQ known to compose; does binary? does FDE)?
- **RQ4 (break-even):** At what compression does late interaction drop below single-vector
  dense, and below dense + reranker? (The production-relevant number: "when is late
  interaction still worth it".)
- **RQ5 (secondary, cheap):**
  (a) Does the unsupervised fit (PCA basis, PQ codebooks) transfer across scale and domain?
  (b) Born-small vs slimmed-down: native 128-d models (ColNomic, ColQwen2.5) vs post-hoc
  compressed 4096-d (ColEmbed → 128).

**Pre-registered knee definition:** the largest compression whose nDCG@10 is statistically
indistinguishable from full precision (paired Fisher randomization test, ranx, α = 0.05;
Holm correction within method families), with the kneedle algorithm on the frontier as a
geometric cross-check. Defined before results are in, to avoid post-hoc threshold fishing.

## 3. Experimental matrix

### Models (3)

| model | dim/token | license | status |
|---|---|---|---|
| ColEmbed v2 8B (`nemotron-colembed-vl-8b-v2`) | 4096 | CC-BY-NC | SÚJB grid measured; adapter done |
| ColNomic-7b (`colnomic-embed-multimodal-7b`) | 128 | Apache-2.0 | adapter in progress (`src/bench/adapters/colnomic.py`) |
| ColQwen2.5 3B | 128 | non-commercial adapter | new |

The 4096-d vs native-128-d contrast carries RQ5b. For 128-d models the compression axes
scale down proportionally (PCA → 64/32-d; binary = 16 B/patch).

### Corpus points (7)

1. **SÚJB 517** (Czech nuclear-safety decrees) — domain anchor; 1,010 synthetic queries.
2. **ViDoRe v3 ladder 500 / 2k / 8k / 19k** (pooled corpus, EN queries): **fixed query set**
   (~150–300 queries chosen so their gold pages total ≤ ~300), golds always present,
   distractors grow. 3 subsample seeds at 500/2k (cheap), 1 seed at 8k, 19k = full pooled.
3. **Extended ladder ~50k / ~150k**: distractor-only pages appended from external document
   sources (DocVQA / CCpdf / public PDF renders) — distractors need no annotations. Embedded
   with ColEmbed + ColNomic at minimum (ColQwen optional, first to drop under time pressure).
   This insures RQ2 against a null on the narrow 500→19k range: either the knee moves and we
   measure where, or the frontier is scale-invariant up to 150k — both are headlines.

Exact query counts / gold-overlap statistics determined by a week-1 spike before freezing
the ladder.

### Method grid (~28 configs per model × corpus point)

- **Baselines:** full fp16, full int8; dense single-vector (Qwen3-VL-Embedding image);
  dense + Qwen3-VL-Reranker d20 (horizontal reference lines answering RQ4).
- **Dim reduction:** uncentered PCA at {1/8, 1/16, 1/32} of native dim.
- **Byte reduction:** PQ-on-PCA {128, 64, 32 B/patch}; binary (sign) on raw dims;
  binary-on-PCA {256, 128}; asymmetric scoring (query fp16 × doc binary) vs symmetric
  Hamming.
- **Count reduction:** agglomerative token pooling {50, 33, 25, 12.5 %} + 2-level
  hierarchical variant.
- **Stacks:** pool × PCA × PQ (current recipe + more aggressive), pool × binary.
- **MUVERA/FDE:** 3–4 FDE dimensionalities; FDE-only vs FDE → exact-MaxSim rescore of
  top-20. Framed fairly: MUVERA's selling point is ANN at millions of docs; at this scale we
  test what remains (storage + single-dot-product scoring simplicity, pgvector
  deployability).

All method cells are post-processing of cached int8 multi-vector embeddings; the expensive
operations are the 3 model × corpus embedding passes and full-corpus rescoring at ≥19k.

## 4. Latency axis

Scoring-time-only protocol on fixed hardware, both **GPU (1× L40S)** and **CPU (fixed
thread count)** — the CPU number carries the pgvector/no-GPU deployment story. batch = 1,
median + p95 over the query set, warm cache. Query encoding excluded (identical across
doc-side methods); MUVERA's query-FDE construction *is* counted (it is method-specific).
All scorers implemented in one framework (torch): batched MaxSim, ADC/LUT scan for PQ,
Hamming/dot for binary, single matvec for FDE. Implementation-dependence acknowledged in
Limitations; relative ordering is the claim, not absolute ms.

## 5. Protocols

- **Fit protocol:** PCA bases / PQ codebooks / pooling fit on doc-side patches of the given
  corpus point only (no query leakage). Fit-transfer ablation (RQ5a): SÚJB-fit → ViDoRe;
  500-fit → 19k/150k.
- **Subsampling:** stratified distractor sampling (by source subset), golds pinned, seeds
  as above; nDCG on the identical query set across the whole ladder → paired tests across
  scale points.
- **Metrics:** nDCG@10 primary; recall@10, MRR@10 secondary; bytes/page; ms/query
  (GPU + CPU).
- **Significance:** paired Fisher randomization vs the full-precision run of the same model
  × corpus; Holm within method families.

## 6. Execution order (graceful degradation built in)

- **Phase 0 (wk 1):** novelty deep-research sweep (MUVERA follow-ups, ReNeuIR 2025/26,
  Vespa/Qdrant, PLAID reproductions); ladder spike (gold stats, query selection); MUVERA
  implementation validated against the reference on toy data.
- **Phase 1 (wk 2–4):** implement binary, FDE, hierarchical pooling, latency harness; **full
  grid on SÚJB from cached embeddings** — this alone extends the existing report into the
  minimal publishable core.
- **Phase 2 (wk 5–8):** ColNomic + ColQwen embedding passes; ladder 500/2k/8k/19k for all
  models; extended 50k/150k for ColEmbed + ColNomic.
- **Phase 3 (wk 9–10):** fit-transfer, stack completion, final latency runs on pinned
  configs.
- **Phase 4 (wk 11–13):** analysis, figures, writing, internal review, submission.
- **Gates:** end-wk4 = SÚJB grid complete; end-wk8 = ladder core complete. Slippage order:
  drop ColQwen from extended ladder → drop 8k seed variance → reduce MUVERA configs.
  ECIR abstract registered regardless of state.

## 7. Paper skeleton (ECIR LNCS, 12 pp)

Intro (small-corpus RAG reality; latency + deployment motivation, not bytes alone) ·
Related work · Compression families · Setup · Results: frontier per scale (fig 1 bytes,
fig 2 latency) → **knee vs scale (headline fig 3)** → break-even vs dense(+rerank) →
**foregrounded micro-findings** (PCA centering trap; PQ decode+renorm collapse fix; OPQ
redundancy after PCA; born-small vs slimmed-down; pooling losslessness) → fit transfer ·
Practical guidance (recipe box) · Limitations (implementation-dependent latency, synthetic
SÚJB queries, distractor-only extension has no new golds) · Conclusion.

## 8. Deliverables

- Code in this repo: generalized multi-vector compression lib (binary, FDE, hierarchical
  pooling alongside existing PCA/PQ/pool), ladder builder, latency bench, frontier
  plotting/analysis scripts.
- All runs cached on kajman (`/data`, int8 multi-vector caches, tmux conventions).
- Paper (Overleaf) from Phase 4.

## 9. Risks

| risk | mitigation |
|---|---|
| RQ2 null on 500→19k | extended 150k ladder makes either outcome a finding |
| MUVERA reads as strawman | fair framing (ANN is its regime; we test the remainder) |
| compute overrun on 2× L40S | anchor-first ordering; caches; gates with pre-agreed drops |
| ECIR deadline (~13 wks) | Phase-1 output alone is workshop-publishable; abstract always registered |
| latency numbers implementation-specific | single-framework scorers, relative claims, limitation stated |

## 10. Non-goals

No supervised/learned compression (Matryoshka fine-tuning), no model training, no ANN index
study (exact scan *is* the small-corpus regime; ANN noted as future work), no MMDocIR
(appendix only if time allows), no generation-stage evaluation.
