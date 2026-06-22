# SÚJB Czech-legal retrieval benchmark — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans (inline). Steps use checkbox (`- [ ]`) syntax.

**Goal:** Benchmark Qwen3-VL-Embedding (image), Qwen3-VL-Embedding+Reranker, and ColEmbed v2 on the 517-page SÚJB Czech nuclear-safety corpus and compare to ViDoRe v3.

**Architecture:** Add a `sujb` dataset preparer that reconstructs the page corpus by rendering `source_pdfs/` (the public release ships only precomputed matrices), then reuse the unchanged `bench` harness for embedding/search/rerank/metrics on kajman. A validation gate cross-checks the fresh Qwen-VL-image run against the bundle's precomputed `similarity_matrix_vision.npz`.

**Tech Stack:** Python `bench` package (typer CLI, pandas/pyarrow, numpy, ranx metrics), poppler `pdftoppm` for rendering, vLLM for the reranker, kajman 2× L40S.

## Global Constraints

- Data lives under `data/` which is **excluded** from `scripts/sync_to_kajman.sh` — raw inputs and prepared datasets transfer to kajman separately (rsync into `/data/prusek/SUJBOT_benchmarks/data/...`).
- doc_id namespacing: `sujb/<page_id>`; query_uid: `sujb/<query_id>/<language>` (matches `src/bench/schema.py`).
- Compute on **kajman** (primary), **tulen** A100 (fallback). Long jobs in `tmux`; `HF_HOME` auto-set by `bench.paths`.
- ColEmbed v2 is **CC-BY-NC** — research reference only, never a deployment recommendation.
- Evaluate the **1,010 answerable** queries (drop 500 adversarial). Headline metric nDCG@10; also recall@10, Hit@5/Hit@10 (= recall@k here, binary qrels), MRR@10.

---

### Task 1: `sujb` dataset preparer + config + registration + test

**Files:**
- Create: `src/bench/datasets/sujb.py`
- Modify: `src/bench/datasets/__init__.py` (register `sujb`)
- Create: `configs/datasets/sujb.yaml`
- Create: `tests/datasets/test_sujb.py`

**Interfaces:**
- Produces: `sujb.DATASET_NAME = "sujb"`, `sujb.prepare()` writing `corpus.parquet` (517 rows), `queries.parquet` (1010 rows), `qrels.parquet`, and `images/sujb/<page_id>.jpg`.
- Consumes raw inputs (kajman-local): `data/datasets/sujb/_release/{queries.json, relevance_matrix.npz, similarity_matrix_vision.npz, similarity_matrix_text.npz}` and `data/datasets/sujb/_source_pdfs/<doc>.pdf`.

- [ ] **Step 1:** Write `src/bench/datasets/sujb.py` (renders pages via `pdftoppm -jpeg -r 150 -f N -l N -singlefile`, page_id `<doc>_pNNN` → page N (1-indexed) of `<doc>.pdf`; language = `czech` for standard, `czech_paraphrase` for paraphrase; reads ordered `page_ids` from `relevance_matrix.npz`).
- [ ] **Step 2:** Register in `src/bench/datasets/__init__.py`; add `configs/datasets/sujb.yaml` (`languages: [czech, czech_paraphrase]`, `arms: [image]`).
- [ ] **Step 3:** Write `tests/datasets/test_sujb.py` — a unit test for the page-id parsing + the language/qrels mapping (pure-function level, no PDFs needed).
- [ ] **Step 4:** Run the test on kajman: `cd /data/prusek/SUJBOT_benchmarks && .venv/bin/pytest tests/datasets/test_sujb.py -q` → PASS.
- [ ] **Step 5:** Commit code (preparer + config + registration + test).

### Task 2: Transfer raw inputs + sync code to kajman

- [ ] **Step 1:** Pull the ~75 MB subset from `sujbot_dev` (queries.json, 3 npz, source_pdfs) → kajman `data/datasets/sujb/_release/` + `_source_pdfs/` (direct `kajman → sujbot_dev` rsync if kajman has the key, else via MacBook).
- [ ] **Step 2:** `scripts/sync_to_kajman.sh` to push the new code.
- [ ] **Step 3:** Verify on kajman: 5 PDFs present, page counts sum to 517 (`pdfinfo`), 3 npz + queries.json present.

### Task 3: Prepare the dataset on kajman

- [ ] **Step 1:** `tmux`, then `.venv/bin/bench prepare-data --dataset sujb` → renders 517 page images, writes 3 parquets.
- [ ] **Step 2:** `.venv/bin/bench inspect --dataset sujb` → expect `corpus: 517 pages`, `queries: 1010 rows, languages: [czech, czech_paraphrase]`, qrels judged queries == 1010.

### Task 4: Validation gate (precomputed matrix vs fresh run)

- [ ] **Step 1:** Write `scripts/sujb_matrix_metrics.py` — compute nDCG@10/recall@10/Hit@5/Hit@10/MRR@10 from `similarity_matrix_vision.npz × relevance_matrix.npz` over the 1010 answerable queries (using the same ranx metric definitions), overall + by type.
- [ ] **Step 2:** `.venv/bin/bench run --model qwen3-vl-embedding-8b --dataset sujb --arm image --scope pooled` (fresh image arm on rendered pages).
- [ ] **Step 3:** Compare fresh nDCG@10 vs matrix nDCG@10. **Gate: |Δ| ≤ ~0.01.** If larger, try the MTEB query instruction (`--query-instruction "Find a screenshot that is relevant to the user's question."`) and/or check render DPI; document the resolved cause.

### Task 5: ColEmbed v2 + reranker runs

- [ ] **Step 1:** `.venv/bin/bench run --model nemotron-colembed-v2-8b --dataset sujb --arm image --scope pooled`.
- [ ] **Step 2:** `.venv/bin/bench rerank --base-run <qwen-image-run> --arm image --depth 20 --languages czech,czech_paraphrase` (vLLM pooling runner; per the memory note, the run dir is written before vLLM's exit-hang — kill tmux if it hangs).

### Task 6: Comparison vs ViDoRe + writeup

- [ ] **Step 1:** Assemble a table: SÚJB nDCG@10 / recall@10 / Hit@5 / Hit@10 for each arm (overall + czech-only) vs ViDoRe v3 (Qwen image 0.585; +reranker +5.4 EN; ColEmbed 0.636).
- [ ] **Step 2:** Compute the three "similarity" deltas: reranker gain, ColEmbed−Qwen, cross-lingual/paraphrase drop. Write `runs/SUJB_REPORT.md` and update memory.

## Self-Review

- **Spec coverage:** arms (Task 5), reconstruction (Task 1–3), validation gate (Task 4), metrics+comparison (Task 6), compute on kajman (all). ✓
- **Placeholders:** `<qwen-image-run>` is a runtime value resolved in Task 5. No others.
- **Type consistency:** `DATASET_NAME="sujb"`, doc_id `sujb/<page_id>`, query_uid `sujb/<qid>/<lang>`, languages `czech`/`czech_paraphrase` used consistently across preparer, config, and rerank flags.
