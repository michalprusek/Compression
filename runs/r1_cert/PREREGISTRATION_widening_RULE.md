# RULE: the converse manipulation — remove a narrow checkpoint's projection

Filed 2026-09-07, **before any pre-projection index exists**, and OpenTimestamped. Nothing in
this file is editable once a cell is scored; the per-checkpoint prediction it licenses is
written mechanically by `scripts/_c24_file_prediction.py`, which was committed long before this
experiment and whose thresholds are constants in its source.

## What is manipulated, and why it is the exact inverse of the one the paper already has

`runs/r1_cert/head_taxonomy.json`, read from the published weights, establishes that the split
between the paper's two regimes is structural: the four wide checkpoints carry **no output
projection at all** and store their backbone's last hidden states, while all eight narrow ones
carry a trained projection onto 128 or 320 dimensions. "No projection" is therefore not an
analogy for the wide condition; it **is** the wide condition.

The paper already runs that manipulation forwards: prefix-truncating a wide checkpoint's output
gives it a (trivial) projection, and it becomes narrow on all four checkpoints truncated. This
runs it backwards. A forward hook on the trained head captures the hidden states it reads, and
those are stored, L2-normalized and masked exactly as the library normalizes and masks the
projection. **Nothing else changes**: same weights, same processor, same resolution, same
attention implementation, same batch geometry, same int8 cache substrate. Three guards in
`ColNomicAdapter._forward_preproj`, each mutation-tested on the GPU against the real checkpoint,
make a hook on the wrong module fail loudly rather than produce a manipulation that is not one.

## Checkpoints, in this order

1. **ColModernVBERT** (`colmodernvbert-pre`), 768-d backbone. The cheap screen: 250M parameters,
   ~13 GB of int8 cache for ViDoRe at 19k. It is also the one checkpoint with no language-model
   decoder, so if a hidden state's compression tolerance is a property of decoder residual
   streams specifically, this is where that shows.
2. **ColNomic 7B** (`colnomic-multimodal-7b-pre`), 3,584-d backbone, run only if (1) is
   informative under the floor below. This is the decisive instance: 3,584 is **wider than every
   checkpoint the paper calls wide** (4,096 / 3,072 / 2,560 are the three; 3,584 sits among
   them), so it tests the claim at the width where the claim lives.

Corpus: ViDoRe v3 at 19k (19,252 pages, 2,419 English queries), the tier every regime verdict in
the paper rests on. Descriptors are measured by `scripts/r1_usable_width.py` on 200 int8 pages,
seed 0 — the same script, sample, seed and substrate as every row of the encoder table.

## The quality floor, fixed now

Only the row space of the trained projection was optimized for retrieval; the rest of the
backbone's hidden space is pretrained residual that no retrieval objective ever touched. The
un-projected index may therefore be a much worse retriever, and a regime reading taken on a
broken retriever means little.

**Floor: if the pre-projection index's uncompressed nDCG@10 falls below 70% of its projected
parent's, the reading is declared UNINFORMATIVE and reported as such, not as evidence either
way.** Concretely, the parent scores are 0.4264 (ColModernVBERT) and 0.6107 (ColNomic 7B) on
ViDoRe at 19k, so the floors are **0.2985** and **0.4275**. For calibration, the paper's forward
manipulation lost far less than this: ColEmbed's 128-d truncation scores 0.5744 against its
parent's 0.6349, or 90%.

A result above the floor is reported whatever it says. A result below it is reported as a
failed manipulation, with the number, and the paper's Limitations keeps its current sentence
that the converse has not been run — it will then say it was attempted and why it did not read.

## The predictions

**Filed mechanically, after the index exists and before any compression cell is scored**, by
`scripts/_c24_file_prediction.py --rule <this file>`, which applies both descriptors with the
thresholds fixed in its source: usable width (WIDE below 59%, NARROW above 67%, otherwise the
crossing band) and mean-direction share (WIDE at or above 0.50, NARROW at or below 0.15,
otherwise undetermined). The share is primary, as in every rule since ColSmol's.

**P1 (the regime).** Whatever the two descriptors read on the pre-projection embeddings is the
regime we predict, share primary. The verdict is 8× binarization on ViDoRe at 19k:

| deficit | verdict |
|---|---|
| ≤ 0.002 | WIDE (the three wide checkpoints span −0.001 to +0.002) |
| ≥ 0.011 | NARROW (the eight narrow ones span 0.007 to 0.038) |
| between | band edge, as the two Tomoro heads read |

**P2 (the structural prediction, and the one this experiment exists for).** Removing the
projection moves the checkpoint **towards** the wide regime: the pre-projection index's 8×
binarization deficit is smaller than its projected parent's. Parent values on ViDoRe at 19k:
ColModernVBERT 0.038, ColNomic 7B 0.016. Falsified if the deficit is larger, i.e. if removing
the head makes the checkpoint *less* tolerant.

**P3 (the honest alternative, stated now so it cannot be presented as a discovery).** If P2
fails while quality clears the floor, the conclusion the paper will draw is that the wide regime
requires a head **trained at full width**, not merely the absence of one — that the untrained
directions of a backbone's hidden space carry energy but not the concentrated, retrieval-aligned
kind that makes a sign code cheap. That is a weaker version of the paper's claim and it will be
stated as such, in Section 5, in place of the current "we have not run the converse
manipulation" sentence in the Limitations.

## Cost to the existing battery, priced in advance

The pre-projection checkpoints are **manipulations, not releases**: `-pre` joins `-f<width>` and
`-fp16` in `r1_bite_counts.py`'s exclusion regex, so they never enter the configuration
population. Battery cells: **2 per checkpoint** (8× binarization and EigQ-3 on ViDoRe at 19k),
so at most 4. Whether those enter the certification family is decided by the same rule the
truncation control follows — it is in the battery as `d128-19k` — and the growth is priced
against `scripts/r1_battery_sensitivity.py` before the battery is rebuilt, together with the
residual-quantization cells of `PREREGISTRATION_resq.md`. No existing certificate is allowed to
change verdict without that change being named in the paper.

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
