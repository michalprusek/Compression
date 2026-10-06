# Artifact for "Already Compressed"

This repository accompanies the paper *Already Compressed: A Study of Projection Heads and Index
Compression in Visual Late-Interaction Retrieval*.

The paper takes eleven released late-interaction retrievers for page images, compresses the index
each one produces (no retraining), and asks how much retrieval quality that costs. Every
compressed index is compared with the uncompressed index of the same checkpoint, on the same
queries, and a statistical test decides whether the loss stays below 0.01 nDCG@10.

We cannot ship the indexes themselves: they run to hundreds of gigabytes per checkpoint. What we
ship is everything downstream of them. For each of the 344 tests in the paper you get the score
of every query before and after compression, so you can recompute every p-value, every bound and
every table without a GPU. The code that built the indexes is here too, with the scripts in the
order we ran them, for anyone who wants to start from the page images.

## Start here

If you only have a few minutes, recompute the paper's main result:

```bash
pip install -e .
export PYTHONPATH=src:scripts
BENCH_CERT_NPERM=100000 python scripts/r1_recert_from_export.py
```

This reads the per-query scores of all 344 tests, reruns the test on each, and compares the loss,
the hit count and the p-value with the values we recorded. It exits with status 0 if everything
matches. On an eight-core laptop it took a little over two minutes.

Sixteen tests landed so close to the significance threshold that 100,000 random draws could not
settle them, so we reran those with ten million. Adding `--mc` repeats that step as well (about
15 minutes). `--only <cell>,<cell>` restricts the run to a few tests and `--jobs N` sets the
number of processes.

After that, the two documents worth reading are:

* `SUPPLEMENT.md`, the statistical supplement. It defines the test precisely and gives the
  evidence behind each statistical statement in the paper. It is generated from the result files
  (`python scripts/r1_gen_supplement.py`), so its numbers cannot drift from them.
* `runs/r1_cert/REGISTRATION_NOTES.md`, which explains what our registration files prove and,
  just as important, what they do not.

## What is in the repository

| path | what you find there |
|---|---|
| `src/bench/` | the library: one adapter per checkpoint, dataset loaders, the compression methods (`mvcomp/`), metrics and tie-breaking (`eval/`) |
| `scripts/` | experiment drivers (`r1_*.py`), the shell scripts of each campaign as they were run (`_c*.sh`, `_e*.sh`), and the table and figure generators (`r1_gen_*.py`) |
| `configs/` | one file per checkpoint configuration and per corpus |
| `env/` | the exact package versions of the three Python environments we used |
| `tests/` | unit tests of the library and of the statistics |
| `paper_tables/` | the paper's tables, exactly as the generators write them |
| `runs/figs/` | the paper's figures |
| `runs/r1_frontier.csv` | the run ledger: one row per scored index, with bytes per page, nDCG@10, recall@10 and MRR@10 |
| `runs/r1_cert/noninferiority.json` | the 344 tests: number of queries, mean loss, hit count, p-value and verdict for each |
| `runs/r1_cert/per_query/` | 344 files, one per test, holding each query's nDCG@10 before and after compression |
| `runs/r1_cert/per_query_*/` | the same kind of file for analyses outside the 344 tests |
| `runs/r1_cert/*.json` | every other result; the last section of this file says what each one is |
| `runs/r1_cert/PREREGISTRATION_*.md` and `.ots` | predictions we wrote down before running an experiment, each with a timestamp proof |
| `runs/r1_cert/checkpoints.csv` | Hugging Face repository, revision and licence of each checkpoint |
| `runs/r1_cert/cluster_maps/` | which queries share a source document or slide deck (used by the clustered test) |
| `runs/meta/` | the metadata record of each run behind a test |
| `runs/r1_latency/`, `runs/r1_int8_check_*.json` | timing measurements, and how closely int8 scores track full-precision scores |

## Setting up

You need Python 3.12. `pip install -e .` installs what the scoring and statistics code needs. The
optional group `gpu` (`pip install -e .[gpu]`) adds what encoding needs; the unit tests import
`torch`, so they need it as well. The exact versions we ran are listed in `env/main-venv.txt`
(scoring and statistics) and in `env/colnomic.txt` and `env/nemoret.txt` (two encoder
environments, because not all checkpoints load under the same library versions).

Run every command from the repository root with `PYTHONPATH=src:scripts`. None of the commands in
this file needs a GPU.

## Data and models

All corpora are public. `bench prepare-data --dataset <name>` downloads them from the Hugging
Face Hub. The repository contains no corpus data.

| name | source | pages | queries we use |
|---|---|---|---|
| `vidore_v3` | the eight `vidore/vidore_v3_*` datasets named in `configs/datasets/vidore_v3.yaml` | 19,252 | 2,419 (English) |
| `mmdocir` | `MMDocIR/MMDocIR_Evaluation_Dataset` | 20,395 | 1,658 |
| `realmmrag_slides` | `ibm-research/REAL-MM-RAG_FinSlides` and `REAL-MM-RAG_TechSlides`, test split | 4,243 | 2,406 |

For the larger collections we add pages that no query is judged against. The 40k collection is
ViDoRe plus all MMDocIR pages. The 150k collection adds pages rendered from GovDocs1, a
public-domain corpus of government documents; `scripts/r1_distractors.py` downloads and renders
them. The paper's remark on text retrieval uses Natural Questions passages.

The eleven checkpoints are listed in `runs/r1_cert/checkpoints.csv`. We ship no weights. For five
checkpoints we did not record the revision at the time, and the file says so rather than
guessing. Mind the licences: Tomoro-8B, Tomoro-4B, ColNomic and ColNomic-3B are Apache-2.0;
ColModernVBERT and ColSmol are MIT; ColPali is under the Gemma terms; ColEmbed, ColEmbed-4B,
NemoRet and ColQwen are released for non-commercial use only.

One naming note. The paper calls `nvidia/nemotron-colembed-vl-4b-v2` "ColEmbed-4B". We renamed it
late, so the tables and figures say ColEmbed-4B while the result files, the test names (`c4b-…`)
and the registration files still carry the earlier label "4b-v2". They are the same checkpoint.

## How the test works

For each query we take nDCG@10 on the uncompressed index and subtract nDCG@10 on the compressed
one. That difference is the query's loss, and the mean over all queries is what the paper
reports.

A small mean loss is not enough to call a compression safe, because with few queries almost any
loss looks insignificant. So the test runs the other way round. The hypothesis to reject is "this
compression loses at least 0.01". We subtract 0.01 from every query's loss, flip the signs at
random 100,000 times, and count how often the randomised mean is as low as the observed one
(a "hit"). The p-value is (hits + 1) / (100,000 + 1). If it is small enough we say the
compressed index is *certified*.

"Small enough" accounts for the fact that we run 344 such tests: the threshold is 0.05 / 344. A
test that clears 0.05 but not that stricter threshold is called *nominally* certified. Tests
whose hit count fell within Monte-Carlo error of the threshold were rerun with ten million flips,
under a rule we fixed beforehand.

One detail matters for reproducing the numbers. Some corpora contain duplicate pages, which tie
in score. We order rankings by score and then by document identifier, so that ties break the same
way in both indexes.

`SUPPLEMENT.md` states all of this formally, and also reports how well the test is calibrated,
how it compares with a t-test and a bootstrap, the confidence bounds, and a stricter variant that
treats queries from the same document as one unit.

## Where each table and figure comes from

Every generator below runs on the shipped files alone and takes a second or two. We regenerated
each output from this repository and compared it with the shipped copy.

| in the paper | file | command |
|---|---|---|
| Table 1, the checkpoints | `paper_tables/spectrum_short.tex` | `python scripts/r1_gen_spectrum_table.py` |
| Table 2, binarization on three corpora | `paper_tables/probe.tex` | `python scripts/r1_gen_probe_verdict_table.py` |
| Table 3, comparison at a fixed width | written by hand in the paper | see below |
| Table 4, bytes per page | `paper_tables/storage.tex` | `python scripts/r1_gen_storage_table.py` |
| Table 5, collection size | `paper_tables/scale_deficit.tex` | `python scripts/r1_gen_scale_verdict_table.py` |
| Figure 1 | a schematic drawn in the paper source | no data |
| Figure 2, loss against stored width | `runs/figs/fig_claim.pdf` | `python scripts/r1_gen_claim_fig.py` |
| Figure 3, bytes against quality | `runs/figs/fig_frontier.pdf` | `python scripts/r1_gen_frontier_fig.py . runs/figs/fig_frontier.pdf` |

Some notes that save you a search:

* **Table 2** draws on several files. Losses and bounds come from `probe_three_outcome.json`.
  Seven cells were tested after the other 344 and live in `mmdocir_fill.json` and
  `probe_gapfill.json` (`SUPPLEMENT.md`, Section 6.1, lists them). Note a of the table is backed
  by `int8_renorm_check.json` and `int8_renorm_check_mmdocir.json`, note b by
  `bounds_clustered.json`. The bounds themselves are recomputed by `scripts/r1_probe_bounds.py`,
  which takes well over a quarter of an hour.
* **Table 3** has no generator. Its rows are read from `random_projection.json` (random
  projection), `truncation_d320.json` and test `d128-19k/bin` (first coordinates), and
  `e2_head_vs_pca_vs_haar.json` and `matched_width_heads.json` (released heads against PCA).
* **Table 5** in the paper shows three checkpoints and two columns of `scale_deficit.tex`, the
  ones measured at every collection size. For ColNomic at 19k pages the paper prints 0.0114, the
  per-query value also used in Table 2; the shipped table has 0.0113, an aggregate of the same
  run taken before ties were broken deterministically.
* **`spectrum.tex` and `spectrum_full.tex`** are longer versions of Table 1 that the paper does
  not print, and `probe_bounds.tex` holds the bounds discussed in `SUPPLEMENT.md`.
* **The figure PDFs** embed their creation time, so regenerated PDFs differ in a few bytes. The
  PNG next to each one is reproduced exactly.

## Numbers quoted in the text

Not every number in the paper sits in a table. This is where the others come from. "Runs here"
means the command works on the shipped files; "needs runs" means it reads the original run
directories, which we could not ship, so you can inspect the result but not recompute it.

| statement in the paper | result file | command | |
|---|---|---|---|
| 344 tests, 86 certified under correction | `noninferiority.json` | `scripts/r1_recert_from_export.py` | runs here |
| the test agrees with a t-test and a bootstrap | `robustness.json` | `scripts/r1_cert_robustness.py` | runs here, 11 min |
| under certified binarized ColEmbed, 23% of queries score lower | `deficit_tails.json` | `scripts/r1_deficit_tails.py` | runs here |
| certificates under clustered sign flips | `bounds_clustered.json` | `scripts/r1_cert_bounds.py` | runs here, 3 min |
| recall@10 and MRR@10 move the same way as nDCG@10 | `metric_agreement.json` | `scripts/r1_metric_agreement.py` | runs here |
| int8 and full-precision scores agree | `runs/r1_int8_check_<checkpoint>.json` | read directly | |
| the conventional test on the 92-query pilot | `runs/r1_frontier.csv` | `scripts/r1_bite_counts.py` | runs here |
| how far each head was trained; ColSmol's is untrained | `head_training.json` | `scripts/r1_head_training.py` | needs network |
| a basis fitted on another corpus shifts losses | `crossfit_slides.json` | `scripts/r1_crossfit_slides.py --out <file>` | runs here |
| Qwen2.5-VL checkpoints at default resolution | `defres.json` | `scripts/r1_defres_eval.py` | needs runs |
| same-backbone pairs, ViDoRe and slides | `paired_differences.json` | `scripts/r1_paired_pcabin.py` | needs runs |
| same-backbone pairs, MMDocIR | `paired_differences_mmdocir.json` | `scripts/r1_paired_mmdocir.py` | runs here |
| bypassed heads lose less and are certified | `widening_certificates.json`, `widening_eval_*.json` | `scripts/r1_widening_certificates.py` | needs runs |
| bypassed, binarized index against the released one | `headless_vs_shipped.json` | `scripts/r1_headless_vs_shipped.py` | needs runs |
| bypassed index, binarized against unbinarized | `bypass_bin_vs_full.json` | `scripts/r1_bypass_bin_vs_full.py` | needs runs |
| PCA followed by binarization on ColEmbed | `pcabin_certificates.json` | `scripts/r1_paired_pcabin.py` | needs runs |
| residual quantization against EigQ | `resq_eval.json` | `scripts/r1_eval_resq.py` | runs here |
| which indexes are on the bytes–quality frontier | `pareto.json` | `scripts/r1_pareto.py` | runs here |
| EigQ-1 on ColNomic at 150k pages | `noninferiority.json`, test `wide150k/eq1` | `scripts/r1_recert_from_export.py --only wide150k/eq1` | runs here |
| bound on growth with collection size (0.32 points) | `interaction_wide.json` | `scripts/_c22_wide_slopes.py` | needs runs |
| predictions on the slides corpus | `slides_prediction_eval.json` | `scripts/r1_eval_slides_prediction.py --json-out <file>` | runs here |
| the spectral descriptor did not separate the two groups | `usable_width.json`, `*_prediction_eval.json` | `scripts/r1_eval_colsmol_prediction.py --label <checkpoint>` | runs here |
| index sizes in GB | `runs/r1_frontier.csv` | `scripts/r1_index_footprint.py` | runs here |
| reranker and scoring latency | `runs/r1_latency/*.json` | read directly | |
| ColBERTv2 on Natural Questions (Limitations) | `runs/r1_frontier.csv`, model `colbertv2`, dataset `beir_nq` | `scripts/r1_text_ladder.py` produced the runs | needs runs |

All result files are in `runs/r1_cert/` unless a path is given.

Two commands behave in a way that may surprise you. `r1_eval_slides_prediction.py` exits with
status 1 on purpose when one of our predictions did not hold; it still writes its output.
`r1_cert_calibration.py`, which estimates how often the test certifies something it should not,
runs 920,000 tests of 100,000 flips each. It is by far the slowest command here and we did not time it.

## Results added in the last days before submission

Four results were computed in the final days. None had a prediction written down beforehand and
none belongs to the 344 tests. `SUPPLEMENT.md`, Section 18, reports them in full.

* **ColEmbed cut to its first 320 coordinates** (`truncation_d320.json`), which completes Table 3.
  We re-embedded the corpus for this instead of slicing the stored vectors, and the reason is
  worth knowing if you reuse the code. One coordinate of ColEmbed is far larger than the rest.
  The int8 grid of the full-width index is scaled to it, so about a third of the other
  coordinates round to zero. Binarization then reads those zeros as +1. Slicing the stored index
  to 128 coordinates loses 0.078 to binarization; re-embedding with the truncation done before
  quantization loses 0.047. The second number is the right one.
* **The int8 reference on MMDocIR and slides** (`int8_renorm_check_mmdocir.json`). Vectors read
  back from int8 are slightly longer than unit length. Against a reference rescaled to unit
  length, ColEmbed's binarization on MMDocIR loses 0.0053 instead of 0.0022, and its certificate
  there holds only nominally. Note a of Table 2 reports this.
* **Bypassed heads** (`headless_vs_shipped.json`, `bypass_bin_vs_full.json`): ColNomic was added
  to the test against the released index, and we tested whether the bypassed indexes really
  score higher binarized than unbinarized. That second test was chosen after seeing the numbers,
  so read its p-values as descriptive.
* **Same-backbone pairs on MMDocIR** (`paired_differences_mmdocir.json`).

## What you cannot reproduce from this repository alone

We would rather tell you up front than have you find out.

**Anything that starts from a page image.** Model weights, page images, the stored embeddings and
the run directories with their rankings are not here. With the corpora and checkpoints downloaded
and a GPU, `scripts/r1_embed_corpus.py`, `scripts/r1_grid.py` and `scripts/r1_spectral.py`
rebuild them. The campaign scripts `scripts/_c*.sh` record the order and the arguments we used.
They still contain the directory layout of our machines, with host and user names replaced by
placeholders, so treat them as a record of what was run, not as something to execute unchanged.

**Scripts that read run directories.** Without those directories they either stop with an error
or, worse, overwrite a shipped result with an empty one. Do not run these here:
`r1_cert_tests.py`, `r1_recompute_ties.py`, `r1_frontier.py`, `r1_paired_pcabin.py`,
`_e12_analyse.py`, `r1_widening_certificates.py`, `r1_headless_vs_shipped.py`,
`r1_random_projection_eval.py`, `r1_mmdocir_fill_eval.py`, `r1_probe_gapfill_eval.py`,
`r1_defres_eval.py`, `r1_d320_truncation_eval.py`, `r1_bypass_bin_vs_full.py`,
`r1_fitsize_tests.py`, `r1_head_taxonomy.py`, `r1_usable_width.py`. Where these scripts produced
per-query scores, the scores are shipped under `runs/r1_cert/per_query*/`. There are none for the
random-projection runs, the default-resolution runs, or the 39k and 75k collections behind
`interaction_wide.json`.

**The run ledger is slightly older than the tests.** `runs/r1_frontier.csv` was written before we
introduced the deterministic tie-break. Its losses differ from those in `noninferiority.json` by
at most 0.0009 (`metric_agreement.json` lists both for every test). The few numbers the paper
takes from the ledger carry that difference: the 92-query pilot, recall@10 and MRR@10, and the
translated-query runs. `interaction_wide.json` and `interaction_deep.json` predate the tie-break
too.

**A few loose ends.**

* `scripts/r1_cert_tests.py` is kept because other scripts import its functions. Its own entry
  point built an earlier version of the test family and is no longer maintained; the shipped
  family was built by `r1_recompute_ties.py`.
* The log `runs/r1_cert/logs/e3_colnomic-7b-pre.log` contains one block that printed another
  checkpoint's scores. The block is marked in the log, and
  `widening_eval_colnomic-multimodal-7b-pre.json` is the record the paper uses.
* The token norms in `int8_renorm_check.json` were measured on stored embeddings and appear as
  constants in the script.
* How we came to choose EigQ among the codecs we tried is not documented here. Section 13 of the
  supplement covers the controls we ran on it, not the selection.
* `src/bench/cli.py` still lists sub-commands of an earlier text-retrieval project (`bm25`,
  `fuse`, `generate`, `judge` and others). Their modules are not included and they fail on
  import. The paper uses none of them.
* The width ladder for ColEmbed in `doseresp.json` was built by slicing the stored int8 index and
  therefore overstates the loss at narrow widths, for the reason given in the previous section.
  The paper does not use it.

## Registration files and their timestamps

Before most experiments we wrote down what we expected, in a file
`runs/r1_cert/PREREGISTRATION_<name>.md`. Each has a proof next to it, `<name>.md.ots`, made with
OpenTimestamps: the proof commits the file's SHA-256 hash to a Bitcoin block.

```bash
pip install opentimestamps-client
ots verify runs/r1_cert/PREREGISTRATION_resq.md.ots     # needs access to a Bitcoin node
ots info   runs/r1_cert/PREREGISTRATION_resq.md.ots     # prints the block height to look up
```

Be clear about what such a proof shows. It shows that the file existed, byte for byte, when that
block was mined. It puts a prediction before its result only if the block is older than the first
run that scored the experiment. That is true for some files and not for others, and
`REGISTRATION_NOTES.md` goes through them one by one and sorts them into three tiers.
`decision_ledger.csv` gives, for every test, the file that covers it, when it was filed, when the
proof was anchored, and when the test was first scored. The filing times come from our repository
history, which is not included here; the proofs are the part you can check yourself.

Two caveats. One proof (`PREREGISTRATION_mmdocir_fill.md.ots`) was still waiting for a block when
this repository was built; `ots upgrade <file>.ots` completes it. And anonymisation interferes
with a few proofs: host and repository names in every text file are replaced by placeholders, so
a registration file that contained such a name no longer matches its hash and `ots verify` fails
on it. `runs/r1_cert/OTS_SCRUB_MANIFEST.txt` lists each affected file with the hash in the proof,
the hash of the shipped file and the number of replaced tokens. The original files will be
released with the de-anonymised repository.

## Every result file

All in `runs/r1_cert/`.

**The 344 tests and what is derived from them**

| file | content |
|---|---|
| `noninferiority.json` | the 344 tests |
| `probe_three_outcome.json`, `scale_three_outcome.json` | upper and lower confidence bounds and the Pass / Nom. / ? / Fail verdicts behind Tables 2 and 5 |
| `bounds_clustered.json` | the same tests with one random sign per source document or deck |
| `calibration.json` | how often the test certifies when the true loss equals the margin |
| `robustness.json` | the same decisions under a t-test and a bootstrap |
| `mc_edge_cells.json` | the tests near the threshold that were rerun with more draws |
| `deficit_tails.json`, `negative_deficits.json` | per-query distribution of losses; tests where compression scored higher |
| `metric_agreement.json` | recall@10 and MRR@10 next to nDCG@10 for every test |
| `pareto.json` | every scored index with bytes and quality, and which lie on the frontier |
| `fitsize.json` | how the result changes with the number of pages a basis is fitted on |
| `by_domain_*_eq3.json` | EigQ-3 losses split by ViDoRe domain |

**Tests outside the 344**

| file | content |
|---|---|
| `mmdocir_fill.json`, `probe_gapfill.json` | seven cells of Table 2 tested later |
| `paired_differences.json`, `paired_differences_mmdocir.json` | matched checkpoints compared query by query |
| `pcabin_certificates.json` | PCA followed by binarization on ColEmbed (three tests) |
| `widening_certificates.json`, `widening_eval*.json` | the head-bypass experiments |
| `headless_vs_shipped.json`, `bypass_bin_vs_full.json` | bypassed indexes against the released ones, and binarized against unbinarized |
| `e2_head_vs_pca_vs_haar.json`, `e2_projections_*.json`, `matched_width_heads.json` | released heads against PCA and random projections at the same width |
| `random_projection.json`, `truncation_d320.json` | untrained ways of cutting ColEmbed to a fixed width |
| `resq_eval.json` | residual quantization against EigQ |
| `defres.json` | the Qwen2.5-VL checkpoints at their default image resolution |
| `crossfit_slides.json` | bases and codebooks fitted on one corpus and applied to another |
| `interaction_wide.json`, `interaction_deep.json`, `interaction_new_ops.json` | slope of the loss against collection size |
| `int8_renorm_check.json`, `int8_renorm_check_mmdocir.json` | what the unnormalised int8 reference costs |
| `external_baseline.json` | a pooling budget matched to a published one, and int8 against fp16 verdicts |

**Properties of the checkpoints**

| file | content |
|---|---|
| `head_taxonomy.json`, `head_training.json` | whether a checkpoint has a projection head, and how far the head moved from its initialisation |
| `spectrum.json`, `spectrum_trunc.json`, `spectrum_trunc_fp16.json`, `usable_width.json`, `width_stability.json`, `spectral_measures.json`, `descriptor_vs_d.json` | spectra of the stored vectors and the descriptor derived from them, which in the end did not separate the two groups |
| `doseresp*.json`, `trunc_ladders_eval.json` | loss against width when a head-less checkpoint is truncated (see the caveat above for ColEmbed) |
| `eigq_reconstruction.json` | reconstruction error of the EigQ codec; no retrieval involved |
| `env_equivalence_colembed8b.json` | ColEmbed embedded under two attention implementations, compared token by token |
| `anchor_nemoret-colembed-3b-v1.json` | our NemoRet setup reproduces its published ViDoRe scores |

**Predictions and bookkeeping**

| file | content |
|---|---|
| `*_prediction_eval.json`, `slides_prediction_eval.json` | each filed prediction checked against the outcome |
| `registration_evidence.json`, `decision_ledger.csv`, `host_push_log.csv` | when each registration was filed, anchored and first scored |
| `checkpoints.csv` | repository, revision and licence per checkpoint |
