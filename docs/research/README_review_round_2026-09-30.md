# How to read the 2026-09-30 review records

These files are historical records of the review round before the ECIR 2027 submission (2026-10-06). They are kept as written. They are not instructions: do not apply their replacement wordings or bibliography additions without checking the current paper on Overleaf. The manuscript line and reference numbers refer to the Overleaf state of that day, and the `/private/tmp` paths in them no longer exist.

Known problems, from the review of PR #26 on 2026-11-02:

| File | Problem | Use instead |
|---|---|---|
| `paper-proposals/refs_add.bib` | Five of the seven entries are already in `paper/refs.bib`; appending the file creates duplicate keys. `shakir2024binaryquant` and `akram2026jinav5` are in the bib but not cited. `zhang2026smart` and `bordes2023guillotine` are not in the bib. | `paper/refs.bib` |
| `review_2026-09-30_synthesis.md`, lines 54-55 | "Vespa ColPali −0.8 nDCG@5" is wrong: 51.6 includes float re-ranking and pure binary is 49.5. BGE-M3 needs a qualifier. | `paper-proposals/literature_I.md`, rows 7 and 8 |
| `final_review_2026-09-30_meta.md` | Several must-do wordings were later rejected. Its line ledger and the one in `readability_review_2026-09-30.md` do not add up, and the readability plan cites cuts C1-C25 that it does not define. | `review_round3_2026-10-01.md` for the wordings |
| `review_round3_2026-10-01.md`, item 34 | "More than eightfold" is wrong: 150k / 19k = 7.9. The submitted paper says "the eightfold we tested", which is correct. Item 37: 469 GB is 436.8 GiB, not 436. | the paper |

`final_review_2026-09-30_meta.md` is a copy of the `metaReview` field of `final_review_2026-09-30.json`, kept for reading. The JSON is the source.
