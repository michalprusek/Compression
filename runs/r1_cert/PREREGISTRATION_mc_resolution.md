# Pre-registration: deterministic ties and Monte-Carlo resolution (2026-10-01)

Filed BEFORE any re-evaluation below is run. Both changes answer the 2026-09-30 audit
(docs/research/benchmark_audit_2026-09-30/README.md, findings A-F1 and D-MAJOR).

## 1. Deterministic tie-breaking (all cells)

Every ranking is re-evaluated with ties broken by score descending, then doc_id ascending
(`bench.eval.ties.deterministic_run`), for every cell of the 344-test family and every cell
the paper reports outside it (head-bypass non-inferiority and superiority tests, and the
Table 4 scale cells). The family, margin (0.01), test (shifted sign flips, one-sided),
estimator p = (hits + 1)/(B + 1), B = 100,000 and flip seed 0 are unchanged; only the order
among byte-identical duplicate pages changes. The re-evaluated battery replaces the old one
whatever it shows; every verdict or printed number that moves is reported.

## 2. Monte-Carlo resolution rule (applied after step 1)

Let t = 0.05/344 = 1.4535e-4. A cell is *within Monte-Carlo error of the threshold* when its
B = 1e5 estimate satisfies |hits/B - t| <= 3 * sqrt(t (1 - t) / B), i.e. hits in [3, 26].
Every such cell is re-run at B = 10,000,000 sign flips with an independent stream
(numpy default_rng seed 20261001, chunked), and that high-resolution p decides its corrected
verdict. Cells outside the window keep their B = 1e5 verdict. No cell is selected by any other
criterion, and no seed is re-picked.
