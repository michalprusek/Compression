# Pre-registration: does EigQ's fitted basis transfer between corpora?

Filed 2026-09-07, before a single cross-corpus EigQ cell is scored. Timestamped with
OpenTimestamps alongside the other pre-registrations in this directory.

## The gap this closes

Section 7 of the paper tells a practitioner to "certify per checkpoint, and ship the recipe and
its fitted basis with the weights". Section 6 shows that claim is not uniform: a pure PCA
*rotation* transfers between corpora (1 of 10 pairs leaves a pre-registered +-0.006 band), while
anything with a *codebook* fitted after the projection does not (8 of 17 pairs leave it, by up
to 0.014, seven of them against us).

**EigQ was never in that test.** It is the operator that sets the largest corrected ratio for
most narrow encoders, so the paper's shipping advice rests hardest on exactly the operator whose
transfer was never measured. This experiment measures it.

## What is fitted, and why the prediction goes the way it does

EigQ-$b$ needs two things fitted on documents: the uncentered eigenbasis $V$ and the
per-coordinate scales $\sqrt{\lambda_i}$. Both come from one eigendecomposition of the token
second-moment matrix (`fit_spectral_basis` in `scripts/r1_spectral.py`, 200 pages, seed 0).
There is **no codebook**: the quantization grid is the fixed Lloyd--Max grid for a unit Gaussian,
identical for every corpus and every checkpoint. EigQ therefore belongs with the rotation, not
with PQ.

That is the reason the prediction below is what it is, and it is also what makes the experiment
worth running: if the *scales* turn out to be corpus-specific even though the *rotation* is not,
this is the only place it would show, and Section 7's advice would need a caveat.

## Predictions (filed before scoring)

**P1 (primary).** Every EigQ cross-fit pair falls inside the same +-0.006 band the slides
cross-fit pre-registered, i.e. EigQ behaves like the rotation-only group and not like the
codebook group. Falsified if more than 1 of the pairs in either direction leaves the band --
that is, if EigQ's out-of-band rate is closer to the codebook group's 8/17 than to the
rotation group's 1/10.

**P2.** The out-of-band rate for EigQ is strictly lower than the codebook group's on the same
encoders and the same two directions. This is the comparison that carries the paper's sentence;
P1 is the absolute version of it.

**P3 (ordering).** Within each encoder the cross-fit deficits keep the in-domain ordering
EigQ-3 < EigQ-2 < EigQ-1, up to 0.002. A basis that fails to transfer should degrade the
coarsest code most, so a broken ordering is evidence about *how* it fails, not just whether.

## Design, fixed in advance

* **Encoders (10).** Every checkpoint carrying in-domain EigQ cells on BOTH corpora:
  ColNomic-7B, ColNomic-3B, ColQwen, ColPali, ColModernVBERT, ColSmol, Tomoro-8B, Tomoro-4B,
  NemoRet, 4b-v2. ColEmbed 8B is excluded for the reason the slides cross-fit already gives:
  its ViDoRe basis was fitted on flash-attention embeddings while its slides index is an SDPA
  re-embed, so a cross-fit there would confound basis transfer with the environment change.
* **Directions (2).** ViDoRe-19k basis scored on slides (`--tag-suffix ft-vid19k`), and slides
  basis scored on ViDoRe at 19k (`--tag-suffix ft-slides`). Both are already the ledger's
  convention, so `tag_suffix == ""` filters keep excluding these rows and no count the paper
  quotes can move.
* **Methods (3).** EigQ-3, EigQ-2, EigQ-1. Up to 60 pairs.
* **Comparison.** For each (encoder, direction, method): `delta = crossfit_deficit -
  in_domain_deficit`, both against the same corpus's own uncompressed index, exactly as
  `scripts/r1_crossfit_slides.py` already computes it for PCA. In-domain values come from the
  existing ledger rows; nothing is re-scored.
* **Nothing enters the certification battery.** These are transfer measurements, not
  certificates. `noninferiority.json` is untouched, the battery stays at 322 cells, and no
  Bonferroni threshold moves. The slides corpus is outside the high-power set, so the bite
  counts do not move either.
* **Provenance.** `r1_spectral.py` recorded `fit_tag` as `<dataset>-spectail`, naming where a
  run was *scored*. It now takes `--fit-tag`, and every cross-fit run below records where its
  basis was *fitted*. The default is unchanged, so no existing row is affected.

## Optional extension, declared now so it cannot be added post hoc

If P1--P3 are cheap to score, the same two directions are run for **uq-$b$**, the unrotated
control (diagonal basis, per-coordinate scales, no rotation). uq isolates the scales from the
rotation: it has the second half of EigQ's fit and none of the first. Its in-domain slides cells
do not exist yet and would be scored as part of this, **outside the pre-registered battery
family**, exactly as ColSmol's MMDocIR check was. Prediction, filed here: uq's out-of-band rate
is no worse than EigQ's, because per-coordinate scales of an uncentered second moment are a
checkpoint property in the same way the eigenbasis is.

## What we will report either way

The pair counts and the out-of-band rate per group, in the same sentence of Section 6 that
already reports the rotation and codebook groups, with EigQ named. If P1 fails, Section 7's
operating rule gains "re-fit EigQ's basis on a new corpus" and the paper says the ceiling
recipes for most narrow encoders do not ship with the weights unchanged. That would weaken the
practitioner advice and is exactly why the test is worth running before a reviewer asks.
