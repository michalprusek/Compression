# Compression benchmarks for visual late-interaction retrieval

Benchmark harness behind *Compression Tolerance Belongs to the Encoder Head, Not to the Corpus*.
It composes post-hoc compression recipes (token pooling, PCA, product quantization, binarization
and a transform-coding operator) over multi-vector page-image indexes, and certifies each with a
pre-registered one-sided non-inferiority test rather than a failure-to-reject.

Everything heavy runs on a 2× L40S host (`$BENCH_ROOT`, by default
`/data/prusek/compression-bench`); this repo is the single source of code, synced with
`scripts/sync_to_kajman.sh`.

The harness grew out of an earlier study for a proprietary in-domain corpus. That corpus, its
runs and its reports are **not** part of this release and none of the results here depend on it.

## Datasets (verified labeled benchmarks)

| name | pages | queries | qrels | languages | note |
|---|---|---|---|---|---|
| `vidore_v3` | ~19k | 2.4k unique ×6 langs | human, graded | en fr es de it pt | page images + provided markdown + original PDFs |
| `mmdocir` | ~20k | 1,658 | expert | en | 10 domains incl. Law & Government, Apache-2.0 |

Both are public. Every number in the paper and in `runs/r1_frontier.csv` comes from these two
plus the BEIR text ladder used for the out-of-modality check.

## Reproducing the paper from this bundle

The run directories and the int8 caches (terabytes) and the model weights are not shipped; what
is shipped is enough to check every number in the paper:

| Paper item | Artifact | Regenerate with |
|---|---|---|
| Table 2, every corrected / nominal mark, the 344-test family | `runs/r1_cert/noninferiority.json` (p per cell, `_meta` = permutations) and `runs/r1_cert/per_query/<cell>__<method>.csv.gz` (paired per-query nDCG@10, uncompressed vs compressed) | `BENCH_CERT_NPERM=100000 python scripts/r1_recert_from_export.py` rebuilds every p from the per-query files and diffs against the shipped battery; `python scripts/r1_gen_cert_table.py` writes Table 2 |
| Sec. 4 counts (convention vs certificate, margin sensitivity) | `runs/r1_frontier.csv` (the ledger) | `python scripts/r1_bite_counts.py` (pinned by `tests/test_bite_counts.py`) |
| Table 1 descriptors | `runs/r1_cert/usable_width.json`, `runs/r1_cert/spectrum.json` | `scripts/r1_usable_width.py` (needs a cache) |
| Figure 1: the four truncation ladders and the three heads-removed points | `runs/r1_cert/doseresp*.json`, `trunc_ladders_eval.json` | `python scripts/r1_gen_doseresp_fig.py`; `python scripts/r1_eval_trunc_ladders.py` |
| The drift bounds | `runs/r1_cert/interaction_wide.json`, `interaction_deep.json` | `scripts/_c22_wide_slopes.py` (needs run dirs) |
| Pre-registered predictions and their verdicts | `runs/r1_cert/PREREGISTRATION_*.md` with `.ots` OpenTimestamps proofs; `*_prediction_eval.json` | `ots verify <file>.ots` (needs a Bitcoin node or a public explorer). **What the proof shows:** each `.ots` commits the prediction file's SHA-256 into a Bitcoin block, so the timestamp is checkable without trusting us and without this repository's history; a prediction edited after the fact fails verification. The file names carry no ordering claim, the proofs do; `python scripts/r1_eval_colsmol_prediction.py --label <checkpoint>`, `python scripts/r1_eval_slides_prediction.py` |
| Cross-fit of the fitted basis, now including EigQ | `runs/r1_cert/crossfit_slides.json` (three operator groups: rotation, rotation+scales, codebook) | `python scripts/r1_crossfit_slides.py` |
| Sec. 5, the converse manipulation (three checkpoints scored on their PRE-projection hidden states) | `runs/r1_cert/widening_eval_<label>.json`, and `PREREGISTRATION_widening_RULE.md` with the three predictions it licensed | `python scripts/r1_eval_widening.py --label <label>-pre --parent <label>` |
| Sec. 3 and 5, residual quantization as the sixth operator | `runs/r1_cert/resq_eval.json`; the codec is fitted by `scripts/r1_fit_resq.py` and every npz carries its own provenance | `python scripts/r1_eval_resq.py`; `python scripts/r1_check_resq_codec.py --model <m>` |
| Sec. 5, the converse manipulation certified | `runs/r1_cert/widening_certificates.json` (non-inferiority of the head-less binarized index, margin 0.01, 1e5 permutations, 2,419 queries; OUTSIDE the 344-test battery, so it moves no other test's threshold) | `BENCH_CERT_NPERM=100000 python scripts/r1_widening_certificates.py` |
| Sec. 7, head-less binarized against the shipped index | `runs/r1_cert/headless_vs_shipped.json` (one-sided paired sign-flip for SUPERIORITY, margin 0; bytes/token = backbone width / 8 against 128 for a 128-d int8 head) | `BENCH_CERT_NPERM=100000 python scripts/r1_headless_vs_shipped.py` |
| The head each encoder ships, read from published weights | `runs/r1_cert/head_taxonomy.json` | `python scripts/r1_head_taxonomy.py --cache <HF hub dir>` (safetensors headers only, no weights loaded, no network) |
| Sec. 7, the deployment frontier in bytes | `runs/r1_cert/pareto.json` | `python scripts/r1_pareto.py` |
| Sec. 4, the per-query tails | `runs/r1_cert/deficit_tails.json` | `python scripts/r1_deficit_tails.py` (asserts every export reproduces its battery cell) |
| int8 parity, latency | `runs/r1_int8_check_*.json`, `runs/r1_latency/*.json` | read directly |
| Environments | `env/colnomic.txt`, `env/nemoret.txt` (per-encoder venvs), `env/main-venv.txt` (scoring and statistics) | `pip install -r` |

Everything above the last row is CPU-only and runs in minutes, except the full battery rebuild
(344 cells at 100,000 sign flips, about forty minutes on 96 cores).

## Quickstart (on kajman)

```bash
cd /data/prusek/compression-bench
source .venv/bin/activate          # created by scripts/kajman_setup.sh

bench prepare-data --dataset vidore_v3
bench prepare-data --dataset mmdocir
bench prepare-ocr  --dataset vidore_v3 --mode pdf      # Docling text arm (resumable; shard across GPUs)
bench prepare-ocr  --dataset mmdocir   --mode image

# smoke test first:
bench run --model qwen3-vl-embedding-8b --dataset vidore_v3 --arm image --limit-queries 10 --limit-docs 50

# full arms:
bench run --model qwen3-vl-embedding-8b --dataset vidore_v3 --arm image
bench run --model qwen3-vl-embedding-8b --dataset vidore_v3 --arm text-docling
bench run --model qwen3-vl-embedding-8b --dataset vidore_v3 --arm text-provided

bench report                         # datasets × arms pivot
bench compare <run_a> <run_b>        # paired significance test
```

## Results — Experiment 1 (2026-06-12, final)

Full tables incl. Fisher significance: regenerate with `python scripts/final_report.py`.

- **Page-image embeddings beat every OCR/parser text arm, significantly, on both datasets and both
  models** — ViDoRe v3 (official protocol): image 0.585 (Qwen) / 0.636 (ColEmbed) vs best text
  0.538; MMDocIR: image 0.618 / 0.718 vs best text 0.576.
- **render-provided (same text, rendered to a plain synthetic image, vision-path embedding): 0.571**
  — significantly beats every text arm and recovers ~70% of the image-text gap with zero layout
  information. The vision encoder itself is the stronger retrieval representation.
- **Chunk+MaxP** (≤512-token chunks, max-pool): no effect on ViDoRe (±0.1 pt), **+2.1 pts
  significant on MMDocIR** (longer, denser pages) — worth it only for long-page corpora.
- Parser ranking for text arms: NV-Ingest > Docling > MinerU (cross-page table merge hurts
  page-level attribution despite SOTA parsing quality). Cross-lingual drop EN→{fr,es,de,it,pt}: ~2-3 pts.
- ColEmbed (late-interaction) > Qwen (dense) on images by +5 to +10 pts, significant.

## Adding a model

1. `configs/models/<name>.yaml` — set `adapter`, `hf_id`, batching, instructions.
2. If the model needs new plumbing, add an adapter in `src/bench/adapters/` (subclass
   `EmbeddingAdapter`: `embed_texts`, `embed_images`, `score`) and register it in `registry.py`.
3. `bench run --model <name> --dataset vidore_v3 --arm image`

Dense models persist a shard-checkpointed index under `data/index/`; late-interaction (MaxSim)
models are scored streaming (multi-vector embeddings are never persisted).

## Adding a dataset

Write a preparer in `src/bench/datasets/` producing the unified schema (see `schema.py`:
corpus/queries/qrels parquet + page images), register it in `datasets/__init__.py`, add
`configs/datasets/<name>.yaml`. This is the intended path for a future domain-specific set.
