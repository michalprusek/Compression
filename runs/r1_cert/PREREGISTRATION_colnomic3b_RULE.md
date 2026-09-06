# PRE-REGISTRATION RULE: colnomic-multimodal-3b (nomic-ai/colnomic-embed-multimodal-3b)

Filed 2026-09-06, before the checkpoint's index existed. `scripts/_c33_colnomic3b.sh` refuses to
score until `scripts/_c24_file_prediction.py` has turned the measured spectrum into
`PREREGISTRATION_colnomic3b.md` by the rules below.

## Why this checkpoint

The study has manipulated head width (prefix truncation inside ColEmbed) and backbone (the
Tomoro heads on the NVIDIA backbones). It has not manipulated MODEL SIZE alone. ColNomic 3B is
ColNomic 7B's sibling from the same vendor and training recipe: the same 128-d head, the same
Qwen2.5-VL lineage, a 2.3x smaller backbone (Qwen2.5-VL-3B against 7B), Apache-2.0. The pair
varies size and nothing else the paper's descriptor reads.

## The reading and the rules (verbatim from PREREGISTRATION_colsmol_RULE.md)

`scripts/r1_usable_width.py`, 200 int8 ViDoRe pages, seed 0: usable width u and top-eigendirection
share s. R1: u < 59% WIDE, u > 67% NARROW, else BAND. R2: s >= 0.50 WIDE, s <= 0.15 NARROW, else
UNDETERMINED. Primary prediction = R2. Falsifier: R2 WIDE and 8x binarization fails to certify
under correction on ViDoRe 19k, or R2 NARROW and it certifies under correction. Side
predictions: deficit(EigQ-3) < deficit(EigQ-2) < deficit(EigQ-1); the slides regime equals the
ViDoRe regime, pooling and margin-sitters allowed to lapse.

## The size-specific prediction

ColNomic 7B reads 80.3% / 0.118 and is narrow (8x binarization 0.011). The paper claims the
regime is the checkpoint's geometry, not its size; the descriptor is read from the 3B's own
cache, so the prediction is whatever R2 says of it. The side prediction that makes the pair
informative: the 3B's descriptors land within the narrow band beside the 7B's (u within 10
points of 80.3%, s within 0.05 of 0.118), and its regime is the 7B's. If the 3B's reading
differs and its regime follows its own reading rather than the 7B's, that is the paper's claim
holding under a size change; if its reading matches the 7B's and its regime differs, the
descriptor has missed a size effect and the paper says so.

## The test family, fixed here

ViDoRe 19k: eq1, eq2, eq3, ss8, ss16, ss32, bin, pool50, pcapq64m16 (9); slides: bin, eq3,
pool50, pool33, pool25 (5). Battery 308 -> 322, Bonferroni 1.62e-4 -> 1.55e-4. **Checked against
the committed battery: no corrected cell demotes** (the closest, slides-ts4/eq3, sits at 8e-5).
MMDocIR outside the family.
