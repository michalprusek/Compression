# Pre-registration: MMDocIR cells for the three projected checkpoints not yet run there

Filed 2026-10-02, before any of these checkpoints is embedded on MMDocIR.

## What is run
Tomoro-8B (`tomoro-colqwen3-8b`, 320-d head), Tomoro-4B (`tomoro-colqwen3-4b`, 320-d head) and
ColNomic-3B (`colnomic-multimodal-3b`, 128-d head) on MMDocIR (20,395 pages, 1,658 English
queries), with the pipeline, checkpoint configurations and int8 storage used for their ViDoRe and
slides cells. Cells: the uncompressed int8 index (`full`), 8x binarization (`bin`), then the same
recipe grid the checkpoint received on the other corpora (pooling, PCA/PQ, EigQ-3/2/1).

## Why now, and where it is reported
Table 2 of the paper has no MMDocIR entry for these three checkpoints. The cells are added to
complete that column. They are tested OUTSIDE the 344-test family (adding them would tighten the
threshold for every filed test); each is compared against the family's corrected threshold
0.05/344 so that the verdict codes read as in the rest of the table.

## Analysis (fixed)
Paired per-query nDCG@10 difference against the checkpoint's own uncompressed int8 index on the
same corpus; deterministic tie-break (score descending, then doc_id); one-sided non-inferiority
sign-flip test at margin 0.01, p = (hits+1)/(B+1), B = 1e5, seed as in the battery; a cell within
3 Monte-Carlo standard errors of the threshold is re-run at B = 1e7 (PREREGISTRATION_mc_resolution).
Bounds by inverting the same test, as in `r1_probe_bounds.py`.

## Predictions (8x binarization)
P1. Each of the three loses at least 0.0068 nDCG@10, i.e. more than every head-less checkpoint
    loses on MMDocIR (largest head-less loss there: 0.0029).
P2. None of the three is certified under correction (p < 0.05/344).
Falsified if any of the three loses 0.004 or less, or is certified under correction. A loss
between 0.004 and 0.0068, or a merely nominal certificate (p < 0.05), is reported as a partial
miss of P1 and is not a falsification of P2.

No prediction is filed for the other recipes; they are reported as measured.
