# Artifact: Already Compressed

Code, result files and pre-registrations for the paper *Already Compressed: Projection Heads
Spend the Post-Hoc Compression Budget of Visual Late-Interaction Indexes*.

The paper compresses the page-image indexes of eleven late-interaction retrieval checkpoints
after encoding, without retraining, and tests each compressed index against the same
checkpoint's uncompressed index with a non-inferiority test. This bundle holds the code that
produced the indexes and scores, the per-query scores of every test, the files the tables and
figures are generated from, and the registration files with their timestamp proofs.

Two documents accompany this one:

* `SUPPLEMENT.md` is the statistical supplement. It defines the test and answers every claim
  the paper marks "(supplement)".
* `runs/r1_cert/REGISTRATION_NOTES.md` says what each pre-registration can and cannot show.

## Layout

| path | content |
|---|---|
| `src/bench/` | the harness: checkpoint adapters, dataset loaders, compression operators (`mvcomp/`), metrics and the tie-break (`eval/`) |
| `scripts/` | experiment drivers (`r1_*.py`), campaign scripts as they were run (`_c*.sh`, `_e*.sh`), table and figure generators (`r1_gen_*.py`) |
| `configs/` | one file per checkpoint configuration and per corpus |
| `env/` | pinned package lists of the three Python environments |
| `tests/` | unit tests of the harness and the statistics |
| `runs/r1_frontier.csv` | the run ledger: one row per scored index (checkpoint, corpus, collection size, recipe) with bytes per page, nDCG@10, recall@10, MRR@10 |
| `runs/r1_cert/noninferiority.json` | the 344-test family: per test `n`, `mean_deficit`, `hits`, `p`, verdicts |
| `runs/r1_cert/per_query/` | 344 files, one per test: per query, nDCG@10 of the uncompressed and of the compressed index |
| `runs/r1_cert/per_query_e123/`, `per_query_paired_pcabin/`, `per_query_fp16/`, `per_query_int8/` | per-query scores of the analyses outside the family |
| `runs/r1_cert/per_query_fill/` | per-query scores of the cells tested after the family was closed (`mmdocir_fill.json`, `probe_gapfill.json`; `SUPPLEMENT.md` 6.1) |
| `runs/r1_cert/*.json` | derived results; each is named in the map below or in `SUPPLEMENT.md` |
| `runs/r1_cert/PREREGISTRATION_*.md`, `*.ots` | registration files and their OpenTimestamps proofs |
| `runs/r1_cert/decision_ledger.csv`, `.md` | per test: the registration file that covers it, filing time, proof time, time of first scoring |
| `runs/r1_cert/cluster_maps/` | query-to-document and query-to-deck maps for the clustered test |
| `runs/r1_cert/checkpoints.csv` | repository, revision and licence of each checkpoint |
| `runs/meta/` | the metadata record of each run directory behind a test of the family or behind experiments E1 to E3 |
| `runs/r1_latency/`, `runs/r1_int8_check_*.json` | latency measurements; int8 against full-precision score agreement |
| `runs/figs/` | figures |
| `paper_tables/` | the paper's tables as written by the generators in `scripts/` |

## Environment

Python 3.12. `pyproject.toml` lists the dependencies of the scoring and statistics code
(`pip install -e .`); the optional group `gpu` adds what encoding needs. The exact package
versions used are in `env/main-venv.txt` (scoring, statistics), `env/colnomic.txt` and
`env/nemoret.txt` (two encoder environments). Every command below is run from the bundle root
with `PYTHONPATH=src:scripts`. None of them needs a GPU. The unit tests (`pytest tests`) import
`torch` and need the `gpu` group installed.

## Corpora

All three corpora are public and are downloaded from the Hugging Face Hub by
`bench prepare-data --dataset <name>`.

| name | source | pages | queries used |
|---|---|---|---|
| `vidore_v3` | the eight `vidore/vidore_v3_*` datasets listed in `configs/datasets/vidore_v3.yaml` | 19,252 | 2,419 English |
| `mmdocir` | `MMDocIR/MMDocIR_Evaluation_Dataset` | 20,395 | 1,658 |
| `realmmrag_slides` | `ibm-research/REAL-MM-RAG_FinSlides` and `ibm-research/REAL-MM-RAG_TechSlides`, test split | 4,243 | 2,406 |

The collections of 40k and 150k pages add distractor pages to ViDoRe
(`scripts/r1_distractors.py`). The bundle ships no corpus data.

## Checkpoints and licences

`runs/r1_cert/checkpoints.csv` lists the eleven checkpoints with their Hugging Face repository,
the revision where it was recorded, and the licence. Five revisions were not recorded (the
column says so). No weights are shipped. The licences differ: Apache-2.0 (Tomoro-8B, Tomoro-4B,
ColNomic, ColNomic-3B), MIT (ColModernVBERT, ColSmol), Gemma terms (ColPali), and
non-commercial licences (ColEmbed, ColEmbed-4B, NemoRet, ColQwen).

## Statistical method

For each query, the loss is nDCG@10 of the uncompressed int8 index minus nDCG@10 of the
compressed index. A recipe is certified when a one-sided sign-flip test rejects the hypothesis
that the mean loss is at least 0.01. The p-value is (hits + 1)/(B + 1) with B = 100,000 random
sign assignments. The 344 tests of the family are corrected jointly by Bonferroni. A test whose
hit count is within Monte-Carlo error of the corrected threshold is re-run with B = 10,000,000
by a rule filed in advance; 16 tests were. Rankings are ordered by score and then by document
identifier, so that duplicate pages are ranked the same way in both indexes. `SUPPLEMENT.md`
defines all of this precisely and reports the calibration of the test, its agreement with two
other tests, the confidence bounds and the clustered variant.

## Headline reproduction

```bash
BENCH_CERT_NPERM=100000 python scripts/r1_recert_from_export.py          # 344 tests
BENCH_CERT_NPERM=100000 python scripts/r1_recert_from_export.py --mc     # and the 16 at B = 1e7
```

The first command recomputes every test of the family from `runs/r1_cert/per_query/` and
compares deficit, hit count and p-value with `runs/r1_cert/noninferiority.json`. For the 16
tests decided at B = 10,000,000 it compares the B = 100,000 pass with the recorded first-pass
value. It exits 0 when everything agrees. It took 139 s on eight laptop cores. The second
command also re-runs those 16 tests at B = 10,000,000 with the recorded seed; it took 15
minutes in total on the same machine. `--only <cell>,<cell>` restricts either to a subset,
`--jobs N` sets the number of processes.

## Reproduction map

"From bundle" says whether the command runs on the shipped files alone and reproduces the
shipped output. For every command marked "yes" the output was regenerated from the bundle's
files and compared with the shipped file, except `r1_cert_calibration.py` and
`r1_probe_bounds.py`, whose shipped outputs were produced from these same files but not
re-run to completion on the final bundle. Runtimes were measured once on an eight-core laptop,
some while other jobs were running, and are indications only.

### Tables and figures

| paper item | generated file | read from | command | from bundle | runtime |
|---|---|---|---|---|---|
| Table 1 (checkpoints) | `paper_tables/spectrum_short.tex` (also `spectrum.tex`, the same table with the intervention rows, not typeset in the paper) | `runs/r1_cert/head_taxonomy.json`, `probe_three_outcome.json`, `probe_gapfill.json`, `widening_certificates.json`, `widening_eval_colnomic-multimodal-7b-pre.json`, `pareto.json`, `runs/r1_frontier.csv` | `python scripts/r1_gen_spectrum_table.py` | yes | <1 s |
| Table 2 (binarization, three corpora) | `paper_tables/probe.tex`, `probe_macros.tex`; bounds in `probe_bounds.tex` | `runs/r1_cert/probe_three_outcome.json`, `head_taxonomy.json`, `bounds_clustered.json` (marker b), `int8_renorm_check.json` and `int8_renorm_check_mmdocir.json` (marker a), `mmdocir_fill.json` and `probe_gapfill.json` (the seven cells outside the family, `SUPPLEMENT.md` 6.1), `runs/r1_frontier.csv` | `python scripts/r1_gen_probe_verdict_table.py` | yes | <1 s |
| Table 3 (fixed-width comparison) | typeset in the paper source | `runs/r1_cert/random_projection.json`, `truncation_d320.json` (first 320 coordinates; first 128: cell `d128-19k/bin` of `noninferiority.json`), `e2_head_vs_pca_vs_haar.json`, `matched_width_heads.json` | read directly | - | - |
| Table 4 (bytes per page) | `paper_tables/storage.tex`, `storage_macros.tex` | `runs/r1_cert/pareto.json`, `widening_certificates.json`, `widening_eval_colnomic-multimodal-7b-pre.json`, `pcabin_certificates.json`, `bounds_clustered.json`, `runs/r1_frontier.csv` | `python scripts/r1_gen_storage_table.py` | yes | <1 s |
| Table 5 (collection size, 19k to 150k pages; the paper typesets the Full and Loss columns of the three checkpoints run at every size; ColNomic at 19k is printed as Table 2's per-query value, 0.0114, where this table carries the ledger aggregate, 0.0113) | `paper_tables/scale_deficit.tex` | `runs/r1_cert/probe_three_outcome.json`, `scale_three_outcome.json`, `runs/r1_cert/per_query/` | `python scripts/r1_gen_scale_verdict_table.py` | yes | <1 s |
| extended checkpoint table (`tables/spectrum_full`) | `paper_tables/spectrum_full.tex` | as Table 1 | `python scripts/r1_gen_spectrum_table.py` | yes | <1 s |
| Figure 1 | a schematic drawn in TikZ in the paper source; no data | - | - | - | - |
| Figure 2 | `runs/figs/fig_claim.pdf` | `runs/r1_cert/doseresp*.json`, `noninferiority.json`, `widening_eval_*.json`, `runs/r1_frontier.csv` | `python scripts/r1_gen_claim_fig.py` | yes (the PNG is reproduced byte for byte; the PDF embeds a creation time, so its bytes differ between runs) | 2 s |
| Figure 3 (bytes-quality frontier) | `runs/figs/fig_frontier.pdf` | `runs/r1_cert/pareto.json`, `widening_certificates.json`, `widening_eval_colnomic-multimodal-7b-pre.json`, `pcabin_certificates.json`, `runs/r1_frontier.csv` | `python scripts/r1_gen_frontier_fig.py . runs/figs/fig_frontier.pdf` | yes (the PDF embeds a creation time) | 2 s |
| bounds behind Table 2 and the collection-size table | `runs/r1_cert/probe_three_outcome.json`, `scale_three_outcome.json` | `runs/r1_cert/per_query/` | `python scripts/r1_probe_bounds.py`, `python scripts/r1_scale_bounds.py` | yes | not timed to completion (over 15 min); 2 min |

The paper prints `nvidia/nemotron-colembed-vl-4b-v2` as ColEmbed-4B; result files, cell keys and
registration files keep the earlier short label 4b-v2.

The bodies of the files in `paper_tables/` are identical to the tables of the submitted paper;
`probe_bounds.tex` has no counterpart in the paper and holds the bounds of `SUPPLEMENT.md` 6.1.

### Claims marked "(supplement)"

| claim (paper section) | where | file | command | from bundle | runtime |
|---|---|---|---|---|---|
| calibration of the test (3) | `SUPPLEMENT.md` 8 | `runs/r1_cert/calibration.json` | `python scripts/r1_cert_calibration.py` | yes | not timed; the longest command (920,000 tests of 100,000 sign flips each) |
| agreement with a t-test and a bootstrap (3) | 9 | `runs/r1_cert/robustness.json` | `python scripts/r1_cert_robustness.py` | yes | 11 min |
| worst loss the conventional test passes (3) | 10 | `runs/r1_frontier.csv` | `python scripts/r1_bite_counts.py` | yes | <1 s |
| per-query tails of binarized ColEmbed (3) | 11 | `runs/r1_cert/deficit_tails.json` | `python scripts/r1_deficit_tails.py` | yes | 2 s |
| clustered sign flips (3, Tables 2 and 4) | 12 | `runs/r1_cert/bounds_clustered.json`, `cluster_maps/` | `python scripts/r1_cert_bounds.py` | yes | 3 min |
| 95% bounds (Table 2) | 6 | `runs/r1_cert/probe_three_outcome.json`, `paper_tables/probe_bounds.tex` | `python scripts/r1_probe_bounds.py` | yes | not timed to completion (over 15 min) |
| controls for the eigenbasis codec (5) | 13 | `runs/r1_cert/noninferiority.json`, cells `rq*`, `uq*`, `xb2` | `python scripts/r1_recert_from_export.py --only <cells>` | yes | seconds |
| EigQ-1 at 150k pages (6) | 14 | `runs/r1_cert/noninferiority.json`, `wide150k/eq1` | as above | yes | seconds |
| bound on growth with collection size (6) | 15 | `runs/r1_cert/interaction_wide.json` | `python scripts/_c22_wide_slopes.py` | no: the inputs are run directories | - |

The paper's Section 5 also points to the supplement for "codec selection". The bundle does not
document how the EigQ codec was chosen; `SUPPLEMENT.md` 13 covers the controls only.

### Claims marked "(artifact)"

| claim (paper section) | file and key | command | from bundle | runtime |
|---|---|---|---|---|
| default-resolution binarization loss 0.015 to 0.024 (3) | `runs/r1_cert/defres.json`, `<checkpoint>.default.bin.deficit`; `SUPPLEMENT.md` 16.7 | `python scripts/r1_defres_eval.py` | no | - |
| reranker time per query (3) | `runs/r1_latency/rerank_timing_*_see-image_d20.json`, `meta.rerank_ms_per_query`; quality: `runs/r1_frontier.csv`, model `qwen3-vl-embedding-8b` | read directly | - | - |
| scoring and query-encoding latency (3) | `runs/r1_latency/<checkpoint>_vidore_v3_<pages>_s0_<recipe>_gpu.json`, `median_ms`; `qenc_*.json` | read directly | - | - |
| how far each head was trained; ColSmol's head equals its initialization (3) | `runs/r1_cert/head_training.json`, `rel_update_norm`; `head_taxonomy.json` | `python scripts/r1_head_training.py` (downloads tensor headers from the Hub) | needs network | 40 s |
| basis fitted on another corpus (3) | `runs/r1_cert/crossfit_slides.json`, `rotation_only.max_abs_delta`, `all.max_abs_delta` | `python scripts/r1_crossfit_slides.py --out <file>` | yes | <1 s |
| rotation, no-rotation and random-projection controls (3) | `SUPPLEMENT.md` 13 | see above | yes | seconds |
| recall@10 and MRR@10 agree (3) | `runs/r1_cert/metric_agreement.json`; `SUPPLEMENT.md` 17.1 | `python scripts/r1_metric_agreement.py` | yes | <1 s |
| int8 against full-precision score correlation (3) | `runs/r1_int8_check_<checkpoint>.json`, `maxsim` | read directly | - | - |
| negative deficits (3) | `runs/r1_cert/negative_deficits.json`; `SUPPLEMENT.md` 11.1 | `python scripts/r1_negative_deficits.py` | yes | 40 s |
| int8 reference not re-normalized, up to 0.002 (3) | `runs/r1_cert/int8_renorm_check.json`; `SUPPLEMENT.md` 17.2 | `python scripts/r1_int8_renorm_check.py` | yes, except the token norms | <1 s |
| Monte-Carlo rule and tie-break (3) | `runs/r1_cert/noninferiority.json`, `_meta.mc_resolution`, `_meta.tie_break`; `mc_edge_cells.json`; `SUPPLEMENT.md` 4, 5 | `python scripts/r1_recert_from_export.py --mc`; `python scripts/r1_mc_edge_cells.py` | yes | 15 min; 4 min |
| "the artifact dates each" added test (3) | `runs/r1_cert/decision_ledger.csv`, `REGISTRATION_NOTES.md` | `python scripts/r1_decision_ledger.py` | yes | <1 s |
| paired differences between matched checkpoints and for the head bypass (4) | `runs/r1_cert/paired_differences.json`; `SUPPLEMENT.md` 16.1 | `python scripts/r1_paired_pcabin.py` | no | - |
| head-bypass certificates (4) | `runs/r1_cert/widening_certificates.json`, `widening_eval_*.json`; `SUPPLEMENT.md` 16.3, 16.6 | `python scripts/r1_widening_certificates.py`, `python scripts/_e12_analyse.py --e3` | no | - |
| trained heads against PCA and random projections, "controls pre-registered" (4) | `runs/r1_cert/matched_width_heads.json`, `e2_head_vs_pca_vs_haar.json`, `random_projection.json`; `SUPPLEMENT.md` 16.4, 16.5, 16.8 | `python scripts/_e12_analyse.py --e1`, `--e2`; `python scripts/r1_random_projection_eval.py` | no | - |
| PCA followed by binarization on ColEmbed (5) | `runs/r1_cert/pcabin_certificates.json`; `SUPPLEMENT.md` 16.2 | `python scripts/r1_paired_pcabin.py` | no | - |
| residual quantization against EigQ (5) | `runs/r1_cert/resq_eval.json` | `python scripts/r1_eval_resq.py` | yes | <1 s |
| bytes-quality frontier (5, Figure 3) | `runs/figs/fig_frontier.pdf`; `runs/r1_cert/pareto.json` | `python scripts/r1_pareto.py`; `python scripts/r1_gen_frontier_fig.py . runs/figs/fig_frontier.pdf` | yes (the PDF embeds a creation time, so its bytes differ between runs) | 2 s |
| the spectral descriptor did not separate the classes (7) | `runs/r1_cert/usable_width.json`; `<checkpoint>_prediction_eval.json`, `slides_prediction_eval.json`; `PREREGISTRATION_*_RULE.md` | `python scripts/r1_eval_colsmol_prediction.py --label <checkpoint>`; `python scripts/r1_eval_slides_prediction.py --json-out <file>` | yes | <1 s |
| ColNomic's EigQ-3 on translated queries (7) | `runs/r1_frontier.csv`, model `colnomic-multimodal-7b`, method `eq3`, `tag_suffix` `lfrench`, `litalian`, `lportuguese`, `lspanish`, `lgerman` | read directly | - | - |
| index sizes in GB (3) | `runs/r1_frontier.csv` | `python scripts/r1_index_footprint.py` | yes | <1 s |
| family counts: 344 tests, 86 certified under correction (3) | `runs/r1_cert/noninferiority.json`; `SUPPLEMENT.md` 3 | headline command | yes | 139 s |

`python scripts/r1_gen_supplement.py` rewrites `SUPPLEMENT.md` from these files (2 s).
`python scripts/r1_eval_slides_prediction.py` exits with status 1 by design when one of its
literal predictions fails; its output file is still reproduced.

## What this bundle cannot reproduce

* **Embeddings and run directories.** Model weights, page images, the int8 embedding caches
  (hundreds of gigabytes per checkpoint) and the run directories with their rankings are not
  shipped. Nothing that starts from a page image can be re-run from the bundle alone. With the
  corpora and checkpoints downloaded and a GPU, `scripts/r1_embed_corpus.py`,
  `scripts/r1_grid.py` and `scripts/r1_spectral.py` rebuild them; the campaign scripts
  `scripts/_c*.sh` record the order and arguments used, with the paths of the machine they
  ran on.
* **Scripts that read run directories.** These either stop with an error or overwrite their
  shipped output with an empty or altered result, so do not run them in the bundle:
  `scripts/r1_cert_tests.py`, `r1_recompute_ties.py`, `r1_frontier.py`,
  `r1_paired_pcabin.py`, `_e12_analyse.py`, `r1_widening_certificates.py`,
  `r1_headless_vs_shipped.py`, `r1_random_projection_eval.py`, `r1_mmdocir_fill_eval.py`,
  `r1_probe_gapfill_eval.py`, `r1_defres_eval.py`, `r1_d320_truncation_eval.py`,
  `r1_bypass_bin_vs_full.py`
  (overwrites), `r1_fitsize_tests.py` (overwrites). `_c22_wide_slopes.py` runs, cannot refit
  anything and leaves `interaction_wide.json` as shipped. The per-query scores they produced are shipped where they exist
  (`runs/r1_cert/per_query*/`). No per-query file exists for the random-projection runs, the
  default-resolution runs, or the 39k- and 75k-page rungs behind `interaction_wide.json`.
* **`scripts/r1_cert_tests.py`** is kept for the functions other scripts import (the test, the
  family's list of cells). Its own entry point, which built an earlier version of the family
  from run directories, refuses to run without them and is not maintained; the shipped
  family was built by `scripts/r1_recompute_ties.py`.
* **The E3 pipeline log** `runs/r1_cert/logs/e3_colnomic-7b-pre.log` contains one evaluator
  block that printed another checkpoint's scores. The block is marked in the log, and
  `runs/r1_cert/widening_eval_colnomic-multimodal-7b-pre.json` is the record the paper uses.
* **`scripts/r1_head_taxonomy.py` and `r1_usable_width.py`** need the checkpoints'
  weight files or an embedding cache. Without them `r1_head_taxonomy.py` overwrites
  `head_taxonomy.json` with error entries.
* **The run ledger predates the tie-break.** `runs/r1_frontier.csv` was built before rankings
  were ordered by document identifier. Its deficits differ from the tie-broken deficits in
  `noninferiority.json` by at most 0.0009 (`runs/r1_cert/metric_agreement.json`, `cells`,
  `deficit_ndcg10_ledger` against `deficit_ndcg10_battery`). Numbers the paper takes from the ledger (the
  92-query sweep, the "NT" cells, recall@10 and MRR@10, the translated queries) carry that
  difference. The ledger cannot be rebuilt from the bundle.
* **`interaction_wide.json` and `interaction_deep.json`** also predate the tie-break.
* **Token norms in `int8_renorm_check.json`** were measured on an embedding cache and are
  constants in the script.
* **Five checkpoint revisions** were not recorded (`runs/r1_cert/checkpoints.csv`).
* **Commit times.** `decision_ledger.csv` takes each registration's filing time from the
  repository history, which is not shipped. The proofs are the checkable evidence.
* **Legacy sub-commands.** `src/bench/cli.py` keeps sub-commands of an earlier text-retrieval
  harness (`prepare-ocr`, `prepare-render`, `bm25`, `fuse`, `prepare-answers`, `generate`,
  `judge`, `report`, `compare`, and the rendered-text and chunked arms of `run`). Their modules
  are not shipped and they fail on import. The paper uses none of them.
* **How EigQ was chosen** among candidate codecs is not documented here.

## Pre-registrations and their proofs

Each `runs/r1_cert/PREREGISTRATION_<name>.md` has a proof `PREREGISTRATION_<name>.md.ots`.

```bash
pip install opentimestamps-client
ots verify runs/r1_cert/PREREGISTRATION_resq.md.ots     # needs a Bitcoin node
ots info   runs/r1_cert/PREREGISTRATION_resq.md.ots     # prints the block height to look up
```

A proof commits the SHA-256 of the file to a Bitcoin block. It shows that the file existed,
with these bytes, when the block was mined. It orders a prediction before its result only when
the block precedes the first scoring run; `runs/r1_cert/REGISTRATION_NOTES.md` lists that for
every file and sorts the files into three tiers. One proof
(`PREREGISTRATION_mmdocir_fill.md.ots`) was still waiting for a block when the bundle was
built; `ots upgrade <file>.ots` completes it.

`runs/r1_cert/OTS_SCRUB_MANIFEST.txt` is written when the bundle is built. To keep the
submission anonymous, host and repository names in every text file are replaced by
placeholders. Where such a token stood inside a registration file, the shipped file no longer
matches its proof and `ots verify` fails on it. The manifest lists each such file with the
digest in the proof, the digest of the shipped file and the number of replaced tokens. The
original bytes are released with the de-anonymised repository.
