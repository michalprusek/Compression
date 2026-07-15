# SUJBOT benchmark — extensions beyond Experiment 1

Hand-maintained (the auto-generated `REPORT.md` only covers the core retrieval arms).
All on ViDoRe v3 unless noted; significance = paired Fisher randomization (ranx).

## 1. Best dedicated text encoder vs the multimodal model

Question: is the image>text gap just a weak text tower in Qwen3-VL? No.

| encoder (text arm) | vidore macro nDCG@10 | mmdocir nDCG@10 |
|---|---|---|
| Qwen3-VL-Embedding-8B (text mode of the multimodal model) | 0.538 | 0.555 |
| **Qwen3-Embedding-8B** (dedicated MTEB-multilingual SOTA) | **0.489** | **0.505** |

The dedicated text SOTA is *worse* than the multimodal model's text mode (Fisher-significant).
Image superiority is a property of the task, not a weak encoder. (No Qwen3.5-Embedding exists.)

## 2. Hybrid BM25 + dense (RRF) — NEGATIVE on this corpus

| config | vidore subset nDCG@10 | EN | ES |
|---|---|---|---|
| dense (VL-image) alone | **0.580** | 0.599 | 0.583 |
| BM25 alone | 0.185 | 0.376 | 0.085 |
| RRF 50/50 | 0.395 | 0.506 | 0.347 |
| RRF weighted (dense 0.85) | 0.553 | 0.580 | — |

BM25 collapses cross-lingually (lexical) and never lifts dense. Do NOT add BM25 here. Revisit for
Czech statutes with exact § citations (lexical match may matter for a monolingual legal corpus).

## 3. Reranker (Qwen3-VL-Reranker-8B over VL-image top-20) — BIGGEST gain

2419 EN queries, Fisher-significant on all metrics:

| pipeline | nDCG@10 | nDCG@5 | Recall@10 | MRR@10 |
|---|---|---|---|---|
| VL-image (single-stage) | 0.599 | 0.574 | 0.647 | 0.707 |
| **VL-image + rerank (reranker reads images)** | **0.653** | 0.634 | 0.683 | 0.758 |
| **VL-image + rerank (reranker reads text)** | **0.654** | 0.637 | 0.682 | 0.757 |

- +5.4 nDCG@10 (+9%), the largest single improvement in the whole benchmark.
- Reranker-reads-text == reranker-reads-images → rerank over parsed text in production (~3x cheaper).
- Two-stage Qwen+reranker (0.653) BEATS single-stage ColEmbed (EN 0.639), and is Apache-2.0.

## 3b. Parser comparison — Docling vs MinerU vs Unstructured (finance_en, table-heavy)

Deep research (OHR-Bench) hypothesized MinerU's VLM backend would win on table/chart-heavy pages.
Empirically tested on ViDoRe v3 finance_en (2942 pages, 1854 EN-multilingual queries, all parsers
on identical pages, newest tool versions: Docling 2.102.1, MinerU 3.3.1, Unstructured 0.23.1).
nDCG@10, Qwen3-VL text mode, Fisher significance.

> **Status (full-corpus run complete, 2026-06-14):** the finance_en lead does **NOT** generalize.
> On the full 8-subset / 6-language corpus NV-Ingest reclaims best-text-parser and unstructured drops
> to a (Fisher-significant) 2nd. The finance_en numbers below are kept for the record; the full-corpus
> comparison is in §3c.

| text parser config | nDCG@10 | Recall@10 | notes |
|---|---|---|---|
| **unstructured (hi_res + infer_table_structure)** | **0.563** | 0.625 | **best, significant over ALL** |
| NV-Ingest (text-provided) | 0.550 | 0.609 | sig. over docling/mineru |
| docling-accurate (TableFormer ACCURATE) | 0.508 | 0.561 | |
| docling-fast (TableFormer FAST) | 0.508 | 0.559 | **identical to ACCURATE** |
| mineru-hybrid | 0.490 | 0.548 | |
| mineru-vlm (vlm-engine) | 0.489 | 0.559 | **≈ hybrid, VLM no help** |
| *image (reference, not a parser)* | *0.614* | | best overall |

**Findings (3 of them refute the research hypotheses):**
1. **Unstructured hi_res is the best text parser** — significantly beats NV-Ingest, Docling, MinerU.
   It also had the best page coverage (15 empty / 2942 vs docling 23, mineru-vlm 78). Refutes the
   "MinerU VLM wins retrieval" hypothesis.
2. **Docling ACCURATE == FAST for retrieval** (0.508 = 0.508). The research's "use ACCURATE table
   mode" advice doesn't move retrieval — TableFormer mode is a fidelity knob, not a retrieval one.
3. **MinerU VLM == hybrid** (0.489 ≈ 0.490). The VLM backend doesn't help retrieval here, contra
   the OHR-Bench-based hypothesis. MinerU is the worst text parser on this corpus regardless.
4. Even the best text parser (0.563) loses to image embedding (0.614) — consistent with the core
   benchmark: image > all text representations.

Practical caveat: unstructured hi_res is SLOW (~0.15 pages/sec, ~35h for full ViDoRe v3 vs Docling
~1.5 pages/sec) — best quality but highest cost. For the production text arm: **Unstructured hi_res
if extraction latency is acceptable, else Docling (FAST mode is fine — no quality loss vs ACCURATE).**

## 3c. Parser comparison — FULL CORPUS (all 8 subsets, 6 languages)

The §3b finance_en winner was re-run over the entire ViDoRe v3 corpus (~19k pages, 2419 queries/lang),
embedded with Qwen3-VL text mode, official MTEB subset-macro aggregation, vs the existing full-corpus
text arms. Parse took ~8.5h across 2× L40S shards (faster than the 0.15 pages/s estimate). Fisher
significance from `bench compare`.

| text parser (full corpus) | macro nDCG@10 | overall nDCG@10 | pairwise (Fisher) |
|---|---|---|---|
| NV-Ingest (text-provided) | **0.538** | 0.532 | **best text parser** — sig. > unstructured |
| **unstructured (hi_res)** | **0.530** | 0.524 | sig. < NV-Ingest, sig. > docling-accurate |
| docling-accurate | 0.509 | 0.502 | sig. < unstructured |
| mineru-hybrid | 0.466 | 0.459 | worst (from REPORT.md) |
| *image (reference, not a parser)* | *0.585* | *0.580* | above all text |

**Revised verdict:** unstructured's finance_en lead was **domain-specific**. At corpus scale the order
is **NV-Ingest > unstructured > docling > mineru**, each gap Fisher-significant for the tested pairs
(NV-Ingest > unstructured; unstructured > docling-accurate). Unstructured stays the best parser *you
run yourself* (+2.1 macro over docling, significant) but no longer beats the dataset-provided NV-Ingest
extraction, and it is by far the slowest. Production text-arm guidance is unchanged (unstructured
hi_res if latency allows, else docling-fast); every text arm still sits well below image (0.585).

## 4. Generation eval (agent reads the retrieved context)

Qwen3.5-35B-A3B-FP8, fixed top-5 context from the SAME retrieval run (ColEmbed-v2 image) — every arm
sees identical pages — EN queries, graded vs ViDoRe v3 reference answers (0/1/2) by a reference-anchored
LLM judge; paired sign-flip permutation test (20k).

| context representation | mean grade | ~context tokens |
|---|---|---|
| **hybrid (page images + NV-Ingest text)** | **1.348** | ~11k |
| text (NV-Ingest markdown) | 1.287 | ~3.2k |
| page images (1.5 Mpx) | 1.182 | ~7.8k |

Pairwise (n=399–401 common queries):
- **text > image: +0.105, p=0.022** (significant) — the headline result.
- **hybrid > image: +0.165, p<0.0001** (significant).
- **hybrid > text: +0.058, p=0.066** (NOT significant) — adding images on top of text gives only a
  small, non-significant bump at ~3.5x the token cost.

Takeaway: text and hybrid both significantly beat images; hybrid is numerically best but does **not**
significantly beat text-only. **Production stays text-only for generation** — the marginal hybrid gain
doesn't justify ~3.5x more tokens. This matches the literature (OHR-Bench, ViDoRe v3 also find hybrid
best); our edge of hybrid over text is just smaller and below significance. 2 of 401 hybrid queries
failed (400 Bad Request — over-length prompts on dense pages) and were excluded. Text > image is 2.4x
cheaper. (Hybrid arm added 2026-06-14: `bench generate --context hybrid`.)

## Production pipeline recommendation

```
visual retrieval (VL-image, Apache-2.0)
  → rerank top-20 over PARSED TEXT (Qwen3-VL-Reranker, +5.4 nDCG, cheap)
  → feed parsed TEXT context to the agent (Qwen3.5-35B-A3B; better answers + 2.4x cheaper)
```
Every stage favors: image for *retrieval*, text for *reranking & generation*. Hybrid (image+text) at
generation is numerically best (1.348) but **not** significantly > text-only (p=0.066) at ~3.5x tokens —
not worth it (§4). Parser for the text arms: **unstructured hi_res** if extraction latency is acceptable,
else **docling-fast** (FAST==ACCURATE); NV-Ingest scores best but is the dataset-provided baseline (§3c).
No BM25, no sub-page chunking (except long-page corpora: +2.1 on MMDocIR). ColEmbed only if CC-BY-NC is
acceptable (not production).

## 5. R1 study — late-interaction compression × latency × scale frontier → `runs/R1_REPORT.md`

Full findings report for the R1 experiment (ECIR 2027 target): the {index bytes, query
latency} × nDCG@10 Pareto frontier for ColPali-family late interaction, with **corpus scale
swept 500→150k** and composed recipes (pool × PCA × PQ × binary × FDE) on 3 models. Headlines:

- **Conventional compression is scale-invariant** (500→150k): no method has a robust
  positive scale×compression slope. pool50's lone significant permutation p is a
  nested-dependence artifact — n.s. once the query is the unit of inference (t p=0.13); the
  claim is scale-*invariance*, not "improves with scale". Kills the "high compressibility is a
  small-corpus artifact" worry.
- **Production pick = ColNomic-7b (Apache-2.0)**: full 0.866 SÚJB beats ColEmbed (0.848) and
  dense+reranker (0.824) *on the domain corpus* (ColEmbed leads on generic ViDoRe); token-pool-50%
  free (2×, lossless), binary 8× (−2.2pt). Native-128-d models have little headroom below 8×
  (RQ5b); 4096-d ColEmbed certifies **binary 8× non-inferior on SÚJB, MMDocIR *and* ViDoRe-wide
  (2419q)**, and at wide (2419q) power **pool50 2× certifies on both encoders** (CN @19k/40k/150k);
  PCA-256→PQ-64 near-lossless at 62×.
- **FDE/MUVERA collapses under exact scan at scale, model-dependently** (CE 0.82→0.07@19k
  catastrophic; CN 0.86→0.60@150k graceful); bigger budgets don't rescue the reps/ksim axis —
  but **CN FDE→deep-rescore-100 is near-lossless across the ladder incl. 99.6%@150k**, so FDE is
  a viable candidate generator for 128-d models at the cost of 100 exact rescores. Negative for
  high-token-dim (4096-d) encoders only.
- **Compression basis is encoder-intrinsic / corpus-invariant**: cross-corpus fit −0.2..−0.7pt,
  1000 patches (≈1.3 pages) saturates the fit → ship the basis with the checkpoint. Cross-model
  ColNomic↔ColQwen transfer (−0.4/−1.1pt) is *preliminary* evidence of backbone-family transfer
  (n=2 sibling fine-tunes), a hypothesis not yet a law.
- **Domain flip vs ViDoRe**: SÚJB single-stage CN (0.866) > dense+reranker (0.824); ViDoRe
  dense+reranker (0.7045) ties full ColEmbed (0.7034, Δ0.001, MDE 2–3pt) — LI matches reranker
  quality at ~670–4700× (two-to-three orders) less latency.
- **Validity**: transformers-5.x silently voids ColNomic/ColQwen LoRA (fix 1acca07, upstream
  unfixed → community numbers on that stack suspect); offline engine parity-gated (0.8482 vs 0.849).
