# PRE-REGISTRATION: prefix-truncation ladder on NemoRet 1B (llama-nemoretriever-colembed-1b-v1)

Filed 2026-09-05, before the checkpoint's index existed. Same protocol, predictions and
falsifiers as PREREGISTRATION_trunc_ladders.md (fp16 slices of the int8 ViDoRe cache, full and 8x
binarization within each rung, usable width on the int8 substrate via --prefix-width). Widths:
2048, 1024, 512, 256, 192, 128.

Why a fourth ladder: NemoRet 3B (Llama-3.2-3B) crossed the margin inside ColEmbed's 59-67% band,
4b-v2 (Qwen3-VL-4B) at 45-50%. The 1B is the Llama family's second wide member; if it crosses
inside the band the band follows the lineage, if not it is ColEmbed's and NemoRet 3B's
coincidence.

Predictions: P1 monotone in width (+-0.002 between adjacent rungs), P2 crossed inside 59-67%
usable width, P3 the 128 rung is narrow. Descriptive only (aggregate deficits at 2,419 queries),
no certificate; scored by scripts/r1_eval_trunc_ladders.py.
