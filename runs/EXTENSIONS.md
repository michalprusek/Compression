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

> **Status:** finance_en results below are final. A **full-corpus (8-subset) unstructured run is in
> progress** (~20h; unstructured hi_res ≈0.15 pages/sec) to confirm whether its lead holds beyond
> the finance domain. This section updates with the full-corpus macro nDCG@10 when that completes.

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

## 4. Generation eval (agent reads the retrieved context)

Qwen3.5-35B-A3B-FP8, fixed top-5 context from VL-image retrieval, 401 EN queries, graded vs
ViDoRe v3 reference answers (0/1/2):

| context representation | mean grade | ~context tokens |
|---|---|---|
| **text (NV-Ingest markdown)** | **1.287** | ~3.2k |
| page images (1.5 Mpx) | 1.182 | ~7.8k |

Text beats images for the agent (p=0.022) — mirror of retrieval. 2.4x cheaper.

## Production pipeline recommendation

```
visual retrieval (VL-image, Apache-2.0)
  → rerank top-20 over PARSED TEXT (Qwen3-VL-Reranker, +5.4 nDCG, cheap)
  → feed parsed TEXT context to the agent (Qwen3.5-35B-A3B; better answers + 2.4x cheaper)
```
Every stage favors: image for *retrieval*, text for *reranking & generation*.
Parser for the text arms: Docling (NV-Ingest-class, no hallucination). No BM25, no sub-page chunking
(except long-page corpora: +2.1 on MMDocIR). ColEmbed only if CC-BY-NC is acceptable (not production).
