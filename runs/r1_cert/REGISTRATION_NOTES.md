# Registration notes

What the pre-registration files in this directory can and cannot show. These notes are not part
of any registration. The registration files are shipped as they were filed, except for the
substitutions listed in `OTS_SCRUB_MANIFEST.txt` (Section 9). All times are UTC.

## 1. How to read a proof

Each `PREREGISTRATION_<name>.md.ots` is an OpenTimestamps proof. It commits the SHA-256 of the
registration file to a Bitcoin block. It shows that a file with exactly these bytes existed when
that block was mined, and nothing more. The block time is the only filing time a reader of this
bundle can check. To check one, run `ots verify PREREGISTRATION_<name>.md.ots` (it needs a
Bitcoin node or a block explorer), or run `ots info` and look up the block height it prints.

A registration is evidence that a prediction preceded its result only if the block precedes the
first run that scored the predicted cells. "First run" below is the UTC stamp in the name of the
earliest run directory of that experiment; the run directories are not shipped, their metadata
for the cells of the test family is in `runs/meta/`.

Some files also state "Filed <time>" in their own text, and the repository history holds a
commit time for each. Neither can be checked from this bundle, and neither is used below to
assign a tier.

## 2. Three tiers

* **Tier 1: the proof precedes the first run.** The bundle shows that the prediction came first.
* **Tier 2: the proof follows the first run by minutes to a few hours.** A calendar server
  aggregates submissions before a block confirms them, so a file stamped immediately before a
  run can receive a block after the run started. The bundle cannot show which came first.
* **Tier 3: the proof shows nothing about the order.** The block is a day or more after the
  first run, or the stamped file contains its own results, or the file was first stamped on
  2026-10-02 (block 969574).

| registration file | what it covers | proof block | first run | proof minus first run | tier |
|---|---|---|---|---|---|
| `tomoro_RULE` | Tomoro-8B and Tomoro-4B cells (28 family cells) | 2026-09-05 11:35:45 | 2026-09-05 13:26:07 | -1 h 50 min | 1 |
| `trunc_ladder_nemoret1b` | prefix ladder of NemoRet-1B | 2026-09-05 11:35:45 | 2026-09-05 13:41:05 | -2 h 05 min | 1 |
| `unrotated_control` | 4 family cells (`uq2`, `uq3` on two corpora) | 2026-09-05 11:35:45 | 2026-09-05 18:54:59 | -7 h 19 min | 1 |
| `colnomic3b_RULE` | ColNomic-3B cells (14 family cells) | 2026-09-06 10:08:01 | 2026-09-06 13:17:43 | -3 h 10 min | 1 |
| `resq` | residual quantization (22 family cells) | 2026-09-07 10:25:09 | 2026-09-07 14:11:49 | -3 h 47 min | 1 |
| `widening_RULE` | the rule for head-bypass tests, as first filed | 2026-09-07 10:52:19 | 2026-09-07 12:32:11 | -1 h 40 min | 1 |
| `random_projection` | random orthonormal bottleneck against PCA | 2026-09-30 20:58:53 | 2026-09-30 20:59:59 | -66 s | 1 |
| `defres` | default image resolution | 2026-10-01 06:46:25 | 2026-10-01 09:15:05 | -2 h 29 min | 1 |
| `colsmol_RULE` | ColSmol cells (14 family cells) | 2026-09-04 18:37:21 | 2026-09-04 18:24:16 | +13 min | 2 |
| `colsmol` | ColSmol's per-checkpoint prediction | 2026-09-04 18:37:21 | 2026-09-04 18:24:16 | +13 min | 2 |
| `trunc_ladders` | prefix ladders of NemoRet and 4b-v2 | 2026-09-04 18:37:21 | 2026-09-04 16:41:01 | +1 h 56 min | 2 |
| `tomoro_8b` | Tomoro-8B's per-checkpoint prediction | 2026-09-05 13:38:09 | 2026-09-05 13:26:07 | +12 min | 2 |
| `tomoro_4b` | Tomoro-4B's per-checkpoint prediction | 2026-09-05 16:51:42 | 2026-09-05 16:36:25 | +15 min | 2 |
| `colnomic3b` | ColNomic-3B's per-checkpoint prediction | 2026-09-06 17:30:17 | 2026-09-06 13:17:43 | +4 h 13 min | 2 |
| `eigq_crossfit` | EigQ fitted on one corpus, applied to another | 2026-09-07 10:25:09 | 2026-09-07 10:07:07 | +18 min | 2 |
| `widening_colmodernvbert-pre` | first head-bypass prediction | 2026-09-07 12:48:10 | 2026-09-07 12:32:11 | +16 min | 2 |
| `matched_width_heads` (E1) | trained 320-d heads against PCA-320 | 2026-09-30 15:37:49 | 2026-09-30 13:39:24 | +1 h 58 min | 2 |
| `head_vs_untrained_128` (E2) | shipped 128-d heads against PCA-128 and a random projection | 2026-09-30 15:37:49 | 2026-09-30 13:46:37 | +1 h 51 min | 2 |
| `nemoret_RULE` | NemoRet's regime rule | 2026-09-04 18:37:21 | 2026-08-21 13:07:03 | +14 days | 3 |
| `nemoret` | NemoRet's campaign (27 family cells); the stamped file contains its results | 2026-09-04 18:37:21 | 2026-08-21 13:07:03 | +14 days | 3 |
| `colpali` | ColPali's prediction (18 family cells); written after the cells were scored; contains results | 2026-09-04 18:37:21 | 2026-07-27 15:03:31 | +39 days | 3 |
| `colembed4b_RULE` | 4b-v2's regime rule (27 family cells) | 2026-09-04 18:37:21 | 2026-09-03 10:26:26 | +32 h | 3 |
| `colmodernvbert_RULE` | ColModernVBERT's regime rule (18 family cells) | 2026-09-04 18:37:21 | 2026-09-03 14:15:04 | +28 h | 3 |
| `slides_corpus` | the slide corpus (83 family cells) | 2026-09-04 18:37:21 | 2026-09-03 19:01:04 | +23 h 36 min | 3 |
| `paired_and_pcabin` | families P and C | 2026-10-01 22:59:15 | the runs it compares are dated 2026-07-15 to 2026-09-30 | weeks | 3, see Section 6 |
| `colembed4b` | 4b-v2's per-checkpoint prediction | 2026-10-02 10:40:43 | 2026-09-03 10:26:26 | after | 3 |
| `colmodernvbert` | ColModernVBERT's per-checkpoint prediction | 2026-10-02 10:40:43 | 2026-09-03 14:15:04 | after | 3 |
| `widening_colsmol-500m-pre` | head-bypass prediction, ColSmol | 2026-10-02 10:40:43 | 2026-09-07 16:16:22 | after | 3 |
| `widening_colpali-v1.3-pre` | head-bypass prediction, ColPali | 2026-10-02 10:40:43 | 2026-09-07 17:43:16 | after | 3 |
| `widening_colnomic-multimodal-7b-pre` (E3) | head-bypass prediction, ColNomic-7B | 2026-10-02 10:40:43 | 2026-10-01 15:36:01 | after | 3 |
| `widening_RULE_amendment` | amendment to the head-bypass rule | 2026-10-02 10:40:43 | written after the first bypass result | after | 3 |
| `mc_resolution` | tie-break and Monte-Carlo rule | 2026-10-01 06:46:25 | re-evaluation dated 2026-10-01, time not recorded | not known | not determinable, see Section 7 |
| `mmdocir_fill` | MMDocIR cells for three projected checkpoints | stamped 2026-10-02 11:06:51, pending | not yet run when stamped | see Section 8 | see Section 8 |

File names are abbreviated: `tomoro_RULE` is `PREREGISTRATION_tomoro_RULE.md`. "Pending" means
the calendar servers had accepted the stamp and no Bitcoin block had confirmed it when the
bundle was built; `ots upgrade <file>.ots` completes such a proof once a block exists. Six
files were first stamped on 2026-10-02, long after their runs; their block is 969574.

Block times: block 965508 is 2026-09-04 18:37:21, 965608 is 2026-09-05 11:35:45, 965621 is
2026-09-05 13:38:09, 965636 is 2026-09-05 16:51:42, 965748 is 2026-09-06 10:08:01, 965813 is
2026-09-06 17:30:17, 965917 is 2026-09-07 10:25:09, 965919 is 2026-09-07 10:52:19, 965931 is
2026-09-07 12:48:10, 969313 is 2026-09-30 15:37:49, 969349 is 2026-09-30 20:58:53, 969408 is
2026-10-01 06:46:25, 969499 is 2026-10-01 22:59:15 and 969574 is 2026-10-02 10:40:43.

Files first stamped on 2026-09-04 (block 965508) had been written on earlier days. Their proof
attests the file as it stood on 2026-09-04, results sections included.

## 3. The test family

`decision_ledger.csv` has one row per test of the 344-test family, and `decision_ledger.md`
summarises it (`python scripts/r1_decision_ledger.py`).

* 192 tests are covered by a registration file that lists them and that the repository history
  dates before their first run (`filed_before_run`); 51 of these are certified under correction.
  The commit times behind this count (`git_add_utc`) are constants in the script. The bundle
  ships no repository history, so a reader cannot check them.
* 73 tests have a Bitcoin-attested proof that precedes their first run (`proof_before_run`);
  17 of these are certified under correction. This is the count a reader can check.
* 152 tests were not filed before their first run. They include the cells of the first three
  checkpoints, the 128-dimensional prefix of ColEmbed, the pooling ladders, the EigQ cells
  scored before any registration existed, ColPali's cells, and the cells of 4b-v2 and
  ColModernVBERT, whose rule files fixed a regime prediction but not a list of tests.

The 128-dimensional prefix of ColEmbed (`d128-19k/*`, `d128-mmdocir/*`) has no registration file
in this bundle. Its 18 cells count as not registered.

## 4. ColSmol's MMDocIR cells are outside the family, and why

`PREREGISTRATION_colsmol_RULE.md` keeps MMDocIR out of ColSmol's test family. The reason it
gives is not statistical: adding the nine cells "would push N to 285 and demote `slides-4b/bin`
by family growth alone". The boundary was chosen to avoid demoting one certificate. That cell
was demoted later anyway, when further tests entered the family: in the shipped family
`slides-4b/bin` has p = 1.9e-4 (10,000,000 sign flips) and is certified only nominally.

## 5. The head-bypass tests

There are four head-bypass tests: ColModernVBERT, ColSmol, ColPali and ColNomic-7B.

* `PREREGISTRATION_widening_RULE.md`, as first filed (tier 1), names two checkpoints:
  ColModernVBERT first, and ColNomic-7B second, "run only if" the first is informative. It
  calls ColNomic-7B the decisive instance.
* ColModernVBERT was scored first. Its own prediction file is tier 2.
* After that result, an amendment replaced ColNomic-7B as the next checkpoint by ColSmol and
  ColPali. It is shipped separately as `PREREGISTRATION_widening_RULE_amendment.md`, because
  the proof of the rule covers the rule without it. The amendment's stated reason is that
  ColModernVBERT's 768-dimensional bypassed state already tolerates binarization, so "nominal
  width therefore cannot be what put it there". That inference does not follow: an account in
  which tolerance needs more than a few hundred stored dimensions predicts the same result.
  ColSmol and ColPali therefore entered by a decision taken after the first result was known.
* The prediction files of ColSmol and ColPali were first stamped on 2026-10-02 (tier 3). Each
  states a filing time one to three minutes before its first run; the bundle cannot confirm it.
* ColNomic-7B was run last, as experiment E3. Its prediction file was first stamped on
  2026-10-02, after its results. The only evidence of order is the pipeline log
  `logs/e3_colnomic-7b-pre.log`, which records the filing of the prediction (line 2635, local
  time, two hours ahead of UTC) before the first scoring run. A log is not a proof. The filed
  prediction, that the bypassed state stays in the projected checkpoints' regime, was falsified
  (`SUPPLEMENT.md`, Section 16.6).

The paper should therefore be read as follows. The direction of the head-bypass effect was
registered, with a checkable proof, for ColModernVBERT and ColNomic-7B. It was extended to
ColSmol and ColPali after the first result. All four are tested outside the 344-test family.

## 6. Family P fixed a procedure, not a prediction

`PREREGISTRATION_paired_and_pcabin.md` defines the nine paired tests of family P and the three
tests of family C. When it was written, the two binarization deficits of every pair in family P
were already known: they are cells of the test family and the head-bypass certificates, whose
runs are dated 2026-07-15 to 2026-09-30 (`run_dir` in `noninferiority.json`,
`pcabin_certificates.json` and `runs/meta/`), and the proof block is 2026-10-01 22:59:15. So the
direction of each difference was known when the file was written. The file fixed the
statistic, the test and the correction; the bundle cannot show whether the paired p-values
were computed before or after its block. It should not be read as a registered prediction.

## 7. Experiments E1, E2 and the tie-break rule

* E1 and E2 (`matched_width_heads`, `head_vs_untrained_128`) are tier 2. Both files state that
  they were stamped before their runs; the proof block, 969313 at 2026-09-30 15:37:49, follows
  the first runs by about two hours. The shipped output of E2 is `e2_head_vs_pca_vs_haar.json`;
  the registration names it `head_vs_untrained_128.json`.
* The registered verdicts are reported in `SUPPLEMENT.md`, Sections 16.4 and 16.5: E1 is
  inconclusive on both pairs; in E2, PCA-128 binarizes better than the shipped head on two
  checkpoints and the third is inconclusive.
* `mc_resolution` was filed before the family was re-evaluated with the tie-break, and its proof
  block is 2026-10-01 06:46:25. The re-evaluated family is dated 2026-10-01 without a time
  (`noninferiority.json`, `_meta.rebuilt`), so the bundle cannot order the two. The p-values
  before the tie-break were known when the rule was filed; which cells the rule would select
  depended on the re-evaluated hit counts.

## 8. MMDocIR cells for Tomoro-8B, Tomoro-4B and ColNomic-3B

`PREREGISTRATION_mmdocir_fill.md` registers 8x binarization, and the recipe grid these three
checkpoints received elsewhere, on MMDocIR. The cells are tested outside the 344-test family
and compared with the family's corrected threshold. The file was stamped on 2026-10-02 at
11:06:51, before any of the three checkpoints was embedded on MMDocIR; the stamp was pending
when the bundle was built. It is run by `scripts/_c52_mmdocir_fill.sh`.

results (runs/r1_cert/mmdocir_fill.json, scripts/r1_mmdocir_fill_eval.py; 1,658 queries, tie-aware,
B = 1e5): 8x binarization loses 0.0125 (Tomoro-8B, adjusted bound 0.0232, verdict "?"), 0.0143
(Tomoro-4B, 0.0241, "?") and 0.0241 (ColNomic-3B, 0.0372, "Fail"). P1 (loss at least 0.0068) and
P2 (not certified under correction) hold for all three; nothing is falsified. EigQ-3 is certified
at the family's corrected level on all three (losses -0.0013, 0.0006, -0.0018), reported as
measured, with no prediction filed.

Four further cells of Table 2 were tested after the family was closed, with the same test and
level and without a registration file (runs/r1_cert/probe_gapfill.json,
scripts/r1_probe_gapfill_eval.py; B = 1e5, tie-aware). Three had a loss in the run ledger and
no per-query test: ColNomic on ViDoRe (2,419 queries, loss 0.0114, adjusted bound 0.0186, "?")
and on MMDocIR (1,658 queries, 0.0211, 0.0326, "?"), and ColSmol on MMDocIR (0.0338, 0.0480,
"Fail"). The fourth, ColEmbed-d128 on slides (2,406 queries, 0.0646, 0.0803, "Fail"), had not
been run; it is run by `scripts/_c53_d128_slides.sh`. No prediction was filed for any of the
four; they are reported as measured.

## 9. Files whose proof does not verify in this bundle

The bundle replaces host and repository names by placeholders in every text file, and the word
that these files use for "fitted on the corpus it is applied to" by `same-corpus`. Four
registration files contained such a token, so their shipped bytes no longer match their proof:
`PREREGISTRATION_colembed4b_RULE.md`, `PREREGISTRATION_slides_corpus.md`,
`PREREGISTRATION_paired_and_pcabin.md` and `PREREGISTRATION_eigq_crossfit.md`.
`OTS_SCRUB_MANIFEST.txt` lists, for each, the digest in the proof, the digest of the shipped
file and the number of substituted tokens. Every other proof verifies against its shipped file.

Three registration files cite an internal audit or review document by path (`defres`,
`matched_width_heads`, `mc_resolution`). Those documents are not shipped.

## Third-party records of the order "filed, then scored"

Two records exist that the authors cannot back-date: the push log of the repository's hosting
service (`runs/r1_cert/host_push_log.csv`, exported from its activity API) and the Bitcoin block
of each prediction file's OpenTimestamps proof. `scripts/r1_registration_evidence.py` joins both
with the decision ledger and writes `runs/r1_cert/registration_evidence.json`.

| | tests |
|---|---|
| prediction filed before scoring (decision ledger) | 192 |
| of those, host push or Bitcoin block precedes the first run | 165 (41 certified under correction) |
| - host push precedes the run | 143 |
| - Bitcoin block precedes the run | 73 |
| of those, our own commit record only (NemoRet: committed 2026-08-21, scored from 2026-08-23, pushed 2026-09-03) | 27 |

The margin (0.01 nDCG@10) and the one-sided non-inferiority test were committed on
2026-07-12 13:31 UTC, after the pilot was first scored (09:17 UTC the same day) and before the
first test of the family was scored (2026-07-15 07:47 UTC). The hosting service received a tree
containing both on 2026-07-16 12:19 UTC; 332 of the 344 tests were scored after that push, and
the other 12 on 2026-07-15. Commit hashes in the push log refer to the private history, which is
released on de-anonymisation.
