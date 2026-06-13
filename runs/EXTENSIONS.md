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
