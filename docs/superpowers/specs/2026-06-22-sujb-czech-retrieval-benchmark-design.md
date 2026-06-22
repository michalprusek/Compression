# SÚJB (Czech legal) retrieval benchmark vs ViDoRe v3 — design

**Date:** 2026-06-22
**Status:** approved (design); pending implementation plan

## Goal

Confirm that the three retrieval configurations behave on Czech nuclear-safety
legal text the same way they do on ViDoRe v3: same ordering between models, similar
absolute magnitudes, and the same reranker gain. This validates the production
SÚJBOT retrieval choices (made on ViDoRe v3 evidence) on the actual target domain.

Concretely, answer: **"are the Czech-legal retrieval results similar to ViDoRe?"**
for (1) the production image bi-encoder, (2) the production two-stage
image→reranker pipeline, and (3) the ColEmbed v2 late-interaction reference.

## Source data (what exists)

`sujbot_dev` = `prusemic@147.32.8.168` (SSH alias `sujbot_dev`), reachable from the
MacBook and from kajman. The bundle `/home/prusemic/SUJBOT_benchmark/` is the
reproducibility artefact for the TSD 2026 paper *"Your Retriever Already Knows:
Distribution-Shape QPP for RAG Retrieval Sufficiency"*, §5.3 SÚJB case study.

SÚJB = Státní úřad pro jadernou bezpečnost (Czech State Office for Nuclear Safety).
The corpus is **5 public decrees / safety reports, 517 pages**; queries are a
**synthetic** GPT-4o set (not operational data).

Relevant files (`data_release_sujb/`):
- `queries.json` — 1,510 queries: `query_id`, `query_text` (Czech), `query_type`
  (standard / paraphrase / adversarial), `relevant_page_ids` (e.g.
  `Sb_2016_151_Castka_OZ_p045`), `source_document`, `is_answerable`.
  **1,010 answerable** (510 standard + 500 paraphrase), 500 adversarial
  (`source_document=None`, no relevant page — excluded from retrieval metrics).
- `relevance_matrix.npz` — `(1510, 517)` int8 binary qrels; `page_ids` array inside.
- `similarity_matrix_vision.npz` — `(1510, 517)` float32 cosine, **Qwen3-VL-Embedding-8B
  both sides = the production image arm (already computed)**.
- `similarity_matrix_text.npz` — `(1510, 517)` Qwen3-Embedding-8B query × Qwen3-VL page
  (a text/vision hybrid; bonus reference, not one of the three arms).
- `train_test_split.json` — fixed indices (paper uses for QPP, not needed for retrieval).
- `source_pdfs/*.pdf` — the 5 source PDFs (~61 MB), page IDs map 1:1 to PDF pages:
  `BZ_VR1.pdf` (410 q), `Sb_2016_263_2024-01-01_IZ.pdf` (324 q),
  `Sb_2016_151_Castka_OZ.pdf` (239 q), `Sb_2025_157_PZZ.pdf` (28 q),
  `Sb_1997_18_2017-01-01_IZ.pdf` (9 q).

**Not in the release:** raw page images and embeddings (stripped for privacy). The
PDFs in `source_pdfs/` are the reconstruction source (user-confirmed).

## Arms

| # | Arm | Model | License | ViDoRe v3 baseline (our runs) |
|---|---|---|---|---|
| 1 | Image bi-encoder | Qwen3-VL-Embedding-8B (image) | Apache-2.0 | 0.585 official macro nDCG@10 (0.599 on the EN-2419 subset) |
| 2 | Image → reranker | + Qwen3-VL-Reranker-8B, depth 20, image | Apache-2.0 | 0.653 EN-2419 = **+5.4** over arm 1 EN (0.599) |
| 3 | Late-interaction | ColEmbed v2 `nemotron-colembed-vl-8b-v2` (image) | CC-BY-NC (research ref only) | 0.636 official macro (**+5.1** over arm 1) |

Note the reranker gain (+5.4) and arm 2's 0.653 are measured on the EN-2419
matched subset (arm 1 there = 0.599), **not** the 0.585 official macro — the
two aggregations are not directly subtractable. SÚJB standard queries are
monolingual Czech, so the EN/monolingual reranker gain (+5.4) is the comparable
figure.

All three models are already on kajman
(`/data/prusek/SUJBOT_benchmarks/data/hf_cache/hub/`).

## Architecture / components

Reuse the existing `bench` harness unchanged for embedding, search, rerank, and
metrics. The only new code is a dataset preparer + config.

1. **`src/bench/datasets/sujb.py`** (new) — `prepare()` that:
   - reads the authoritative ordered `page_ids` from `relevance_matrix.npz`;
   - renders each `page_ids[j]` = `<doc>_pNNN` → page N of `<doc>.pdf` at 150 DPI
     (poppler `pdftoppm`, present at `/usr/bin/pdfinfo`), writing
     `data/datasets/sujb/images/sujb/<doc>_pNNN.jpg`;
   - writes `corpus.parquet` (517 rows: `doc_id`=page_id, `subset="sujb"`,
     `image_path`, `source_doc`, `page_num`; `text_provided` left empty);
   - writes `queries.parquet` (1,010 answerable rows: `query_uid`, `query_id`,
     `subset="sujb"`, `language` (cs for standard; per-variant for paraphrase),
     `text`, plus a `query_type` column for the by-type cut);
   - writes `qrels.parquet` from each query's `relevant_page_ids` (relevance=1).
2. **`configs/datasets/sujb.yaml`** (new) — `name: sujb`, `hf_ids: []` (local source),
   `languages: [...]`, `arms: [image]` (text arms optional later).
3. **Register** `sujb` in `src/bench/datasets/__init__.py` `PREPARERS`.

The preparer reads raw inputs staged at
`data/datasets/sujb/_release/{queries.json,*.npz}` and
`data/datasets/sujb/_source_pdfs/*.pdf` (kajman-local; `data/` is excluded from
the code sync).

## Data flow

1. **MacBook** pulls the ~75 MB subset from `sujbot_dev` (rsync over the alias).
2. Write preparer + config (MacBook), `scripts/sync_to_kajman.sh` to push **code**
   (excludes `data/`, `runs/`, `.venv`).
3. **rsync raw inputs** MacBook → `kajman:/data/prusek/SUJBOT_benchmarks/data/datasets/sujb/_release/`
   and `.../_source_pdfs/` (data must move separately from code).
4. **kajman** (tmux): `bench prepare-data --dataset sujb` → renders 517 pages +
   writes the three parquets + images.
5. **kajman** (tmux), GPU:
   - `bench run --model qwen3-vl-embedding-8b --dataset sujb --arm image --scope pooled`
   - `bench run --model nemotron-colembed-v2-8b --dataset sujb --arm image --scope pooled`
   - `bench rerank --base-run <qwen-image-run> --arm image --depth 20`
6. **Analysis** (CPU): compute the precomputed-matrix metrics + the comparison table.

Compute: **kajman** (2× L40S 46 GB, idle) primary; **tulen** (A100 80 GB, idle) fallback.

## Validation gate (must pass before trusting arms 2 & 3)

The bundle already contains Qwen-VL-image scores. Compute nDCG@10 / recall@10 /
Hit@5 / Hit@10 from `similarity_matrix_vision.npz × relevance_matrix.npz` (no GPU)
**and** from the fresh `bench run` (arm 1) on the reconstructed pages.

- **Match within ±~0.01** → reconstruction is faithful; arms 2 & 3 on the same
  pages are trustworthy.
- **Diverge** → likely render resolution or query instruction mismatch; align the
  instruction / DPI to close the gap and document it. The precomputed matrix is the
  authoritative "production" number; the fresh run establishes the equal-footing
  basis for rerank/ColEmbed.

## Metrics & deliverable

Report nDCG@10 + recall@10 (ViDoRe-comparable) and Hit@5 / Hit@10 + MRR@10
(paper- and reranker-comparable). Evaluate on the **1,010 answerable** queries;
report **overall** and **by query_type** (standard vs paraphrase).

Deliverable = a table of SÚJB vs ViDoRe for each arm, plus the three deltas that
operationalise "similarity":
- **reranker gain** (arm 2 − arm 1): expect ≈ +5 nDCG@10 (ViDoRe: +5.4).
- **ColEmbed − Qwen** (arm 3 − arm 1): expect ≈ +5 (ViDoRe: +5.1).
- **cross-lingual drop** (standard Czech vs paraphrase variants): expect small
  (ViDoRe EN→other ≈ 2–3.5 pts).

A short written summary states whether Czech-legal behaviour matches ViDoRe and
flags any arm that deviates.

## Decisions (locked)

- Reconstruct pages by **rendering `source_pdfs/`** (user-confirmed location).
- **Image-rerank** for the headline (we have the pages, faithful); parsed-**text**
  rerank is an optional follow-up (cheaper tokens, matches production recommendation,
  adds a parser pass).
- **ColEmbed v2 kept** as a research reference despite CC-BY-NC (not deployable for a
  government system — known finding; included only for the ViDoRe reference point).
- Compute on **kajman** (primary) / **tulen** (fallback).

## Risks

- **Render fidelity vs the production matrix** — caught by the validation gate.
- **Paraphrase cross-lingual labelling** — confirm the field once `queries.json` is
  local; if no explicit language tag, treat paraphrase as one robustness bucket.
- **7 of 517 pages are never relevant** — kept as indexed distractors (correct).
- **Synthetic queries** — these are GPT-4o-generated, not operational SÚJB queries;
  the comparison tests retrieval behaviour, not real user-query difficulty. State
  this caveat in the writeup.

## Out of scope

- The QPP / confidence (C1) study from the paper.
- Text/OCR retrieval arms and the `similarity_matrix_text` hybrid (optional later).
- Generation / RAG-answer evaluation.
