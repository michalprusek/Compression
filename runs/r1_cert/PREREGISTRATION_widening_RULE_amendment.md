# Amendment to PREREGISTRATION_widening_RULE.md

This text was appended to `PREREGISTRATION_widening_RULE.md` on 2026-09-07, after the first
bypass result (ColModernVBERT) had been scored. The OpenTimestamps proof of the RULE covers the
RULE as first filed, without it, so on 2026-10-02 the amendment was moved into this file,
unchanged below the line, to let `PREREGISTRATION_widening_RULE.md` verify against its proof
again. This file's own proof was created on 2026-10-02 and shows only that the text existed by
then.

---

## Amendment, 2026-09-07 16:20 — what to run second, and why it changed

Filed after ColModernVBERT's result and before any second pre-projection index exists.
**No prediction, threshold or falsifier above is altered.** What changes is which checkpoint
comes next, and the reason is a fact the first result established rather than a preference.

The RULE ordered ColNomic 7B second because its 3,584-dimensional backbone is wider than every
checkpoint the paper calls wide, which was the natural answer to a skeptic reading the claim as
"wide widths tolerate more". **ColModernVBERT's result answers that skeptic more cheaply and more
directly.** Its pre-projection index is 768-dimensional, which is *narrower* than all three wide
checkpoints (2,560 / 3,072 / 4,096) and only six times its own 128, and it lands squarely in the
wide bin at a $-$0.0075 deficit. Nominal width therefore cannot be what put it there. Running a
3,584-dimensional instance would add an example, not an argument.

What the evidence does still lack is **families**: one manipulated checkpoint is one lineage.
The next runs are therefore ColSmol (960-d backbone, SmolVLM/Idefics3, ~19 GB) and ColPali
(2,048-d, PaliGemma, ~40 GB), which together cost less than a third of ColNomic 7B's ~156 GB and
~12 GPU-hours and give three lineages instead of one.

ColNomic 7B is **not withdrawn**. It remains the decisive width instance, it goes on `/data2`
(668 GB free against `/data`'s 136), and it runs if the two cheaper families leave any doubt or
if time allows. Predictions for every one of them come from the same
`scripts/_c24_file_prediction.py`, filed after the index exists and before any compression cell
is scored, exactly as ColModernVBERT's was at 12:30:24Z.
