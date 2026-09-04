# PRE-REGISTRATION: prefix-truncation ladders on NemoRet and 4b-v2

Filed 2026-09-04, before any truncated slice of either checkpoint was scored. The git commit
that adds this file precedes every run directory the ladders produce; `scripts/_c23_trunc_ladders.sh`
refuses to start unless this file exists.

## Why

Figure 1's crossing band, 59--67% usable width, is calibrated on prefix truncations of ONE
checkpoint (ColEmbed 8B, Qwen3-VL backbone). The Limitations section says so, and the adversarial
review of 2026-09-04 named it as the mechanism's exposed flank: a band read off one checkpoint's
truncations may be a property of that checkpoint. Two further natively wide checkpoints exist in
the study, NemoRet (3,072-d, Llama-3.2 backbone) and 4b-v2 (2,560-d, Qwen3-VL-4B backbone). Reading
each at six widths tests the band where it is weakest.

## Protocol (identical to the ColEmbed ladder, scripts/_c17_fp16_ladder.sh)

* Source: each checkpoint's int8 ViDoRe cache at 19,252 pages (point `all`, seed s0), the same
  cache every certificate in Table 2 uses.
* Slice: keep the first W coordinates of every token, L2-renormalise, store fp16
  (`scripts/r1_make_trunc_cache.py --fp16`). The query dump is sliced identically. Deficits are
  therefore "on fp16 slices of the int8 cache", exactly as Figure 1's caption states for ColEmbed.
* Score: `r1_grid.py --only full,bin` at point `all`, seed s0, all 2,419 English queries. The
  deficit at a width is that width's own full minus its own 8x binarization (binarization applied
  WITHIN the representation), never a comparison across widths.
* Usable width per rung: measured on the int8 substrate (`r1_usable_width.py --prefix-width W`,
  200 pages, seed 0), which slices, renormalises and re-quantises per token before the spectrum;
  validated before use on ColEmbed's cache, where it must reproduce the shipped f128 = 78.7%
  (k90 = 100) and f4096 = 40.1% (k90 = 1641). Widths are "on the int8 cache", as in Figure 1.
* Widths: NemoRet 3072, 1536, 768, 384, 192, 128; 4b-v2 2560, 1280, 640, 320, 160, 128. Halvings
  from the native width plus the 128 rung the native narrow encoders occupy. Six rungs each, as
  for ColEmbed.
* Order: 4b-v2 first (smaller cache), then NemoRet, one width at a time; each fp16 slice is
  deleted after scoring (disk: 336 GB free, NemoRet's full-width fp16 slice alone is ~200 GB).

## Predictions

The paper's rule, applied unchanged:

* **P1 (monotone).** Within each checkpoint the binarization deficit is non-decreasing as the
  width shrinks, up to +-0.002 between adjacent rungs (the seed-redraw scale of Sec. 3).
* **P2 (the band).** Every rung whose int8 usable width is below 59% has a deficit below 0.01, and
  every rung above 67% has a deficit above 0.01. Equivalently, the margin is crossed between two
  adjacent rungs whose usable widths bracket a value inside 59--67%.
* **P3 (the 128 rung is narrow).** At width 128 both checkpoints lose more than 0.01 to
  binarization, as ColEmbed's d128 does (0.047).

## Falsifiers

* A rung below 59% usable width with a deficit of 0.01 or more, or a rung above 67% with a deficit
  below 0.01 (P2 fails: the band is checkpoint-specific).
* A deficit that falls by more than 0.002 as the width shrinks (P1 fails).
* A 128 rung inside the margin (P3 fails).

## Not predicted

* The width in d at which the margin is crossed: it differs per checkpoint by construction
  (usable width, not d, is the claimed axis).
* The mean-direction share along the ladder: on ColEmbed it is non-monotone under truncation
  (0.87 at 4096, 0.50 at 1024, 0.37 at 128) and the paper already says it does not order
  manipulated representations.
* Any certificate: the ladder is descriptive (aggregate deficits at 2,419 queries), as Figure 1 is.

## What each outcome does to the paper

* P2 holds on both: Limitations change from "its boundary is read only off truncations [of one
  checkpoint]" to "off truncations of three checkpoints from two backbone lineages", and Figure 1
  gains two curves (or a sentence, if the page budget refuses the curves).
* P2 fails on either: the paper says the band is checkpoint-specific and drops the 59--67% figure
  from the ColModernVBERT paragraph's framing. The split claim (Sec. 5's opening) does not rest on
  the band and is untouched either way.
