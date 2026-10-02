#!/usr/bin/env python3
"""Cross-fit between ViDoRe and the slides corpus, both directions, from the ledger.

The pre-registration (PREREGISTRATION_slides_corpus.md) predicted that a basis fitted on one
corpus and applied to the other lands within +-0.006 of the same-corpus fit. This reads every
such pair out of runs/r1_frontier.csv, scores the band, splits the pairs by operator -- a pure
rotation (PCA-k) against anything carrying a learned codebook (PCA->PQ, the stack,
binary-after-PCA) -- and writes an artifact plus the LaTeX macros the paper quotes.

Two filters that the first quick tally got wrong, recorded so they are not got wrong again:
the ledger also holds the July ViDoRe->MMDocIR cross-fits under the same ft-vid19k suffix, so
the forward direction must be selected by dataset == realmmrag_slides, not by suffix alone;
and ColQwen's native ViDoRe runs live under the wide19k point label, not "all", so the
same-corpus counterpart of a reverse pair is looked up under either label.

    python scripts/r1_crossfit_slides.py --out runs/r1_cert/crossfit_slides.json
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

BAND = 0.006
SHORT = {"colnomic-multimodal-7b": "ColNomic", "colmodernvbert": "ColModernVBERT",
         "colqwen25-3b": "ColQwen", "colpali-v1.3": "ColPali",
         "nemotron-colembed-v2-4b": "4b-v2", "nemoret-colembed-3b-v1": "NemoRet"}


# Three groups, not two, because the operators differ in WHAT they carry across a corpus:
#
#   rotation   -- PCA-k. A basis and nothing else.
#   rot+scale  -- EigQ-b (eigenbasis + per-coordinate scales sqrt(lambda_i)) and uq-b (the same
#                 scales with NO rotation). Both come from one eigendecomposition; neither has a
#                 codebook, the quantization grid being the fixed Lloyd-Max grid for a unit
#                 Gaussian. Adding EigQ here is the point of PREREGISTRATION_eigq_crossfit.md:
#                 it is the operator that sets most narrow encoders' largest corrected ratio, so
#                 Section 7's "ship the fitted basis with the weights" rests hardest on it, and
#                 until 2026-09-07 its transfer had never been measured. Splitting uq out inside
#                 this group separates the rotation from the scales: uq has the second half of
#                 EigQ's fit and none of the first.
#   codebook   -- PCA->PQ, the stack, binarization after PCA. Parameters fitted to the corpus
#                 that was seen.
def operator_group(method: str) -> str:
    if method.startswith(("eq", "uq")):
        return "rot_scale"
    if method.startswith("pca") and "pq" not in method:
        return "rotation"
    return "codebook"


def is_rotation_only(method: str) -> bool:
    return operator_group(method) == "rotation"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ledger", default="runs/r1_frontier.csv")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.ledger)))
    native = {(r["model"], r["dataset"], r["point"], r["method"]): float(r["ndcg10"])
              for r in rows if r["tag_suffix"] == "" and r["seed"] == "s0"}

    def same_corpus(model, ds, method):
        for pt in ("all", "wide19k"):
            f, v = native.get((model, ds, pt, "full")), native.get((model, ds, pt, method))
            if f is not None and v is not None:
                return f - v, f
        return None, None

    pairs = []
    for r in rows:
        if r["seed"] != "s0":
            continue
        if r["tag_suffix"] == "ft-vid19k" and r["dataset"] == "realmmrag_slides":
            direction = "vidore_basis_on_slides"
        elif r["tag_suffix"] == "ft-slides" and r["dataset"] == "vidore_v3":
            direction = "slides_basis_on_vidore"
        else:
            continue
        d_in, full = same_corpus(r["model"], r["dataset"], r["method"])
        if d_in is None:
            pairs.append({"direction": direction, "model": r["model"], "method": r["method"],
                          "delta": None, "note": "no same-corpus counterpart in ledger"})
            continue
        d_x = full - float(r["ndcg10"])
        pairs.append({"direction": direction, "model": r["model"], "method": r["method"],
                      "same_corpus_deficit": d_in, "crossfit_deficit": d_x, "delta": d_x - d_in,
                      "group": operator_group(r["method"]),
                      "rotation_only": is_rotation_only(r["method"])})

    scored = [p for p in pairs if p["delta"] is not None]
    rot = [p for p in scored if p["group"] == "rotation"]
    rs = [p for p in scored if p["group"] == "rot_scale"]
    cb = [p for p in scored if p["group"] == "codebook"]
    # The paper's existing sentence contrasts "a pure rotation" with "anything carrying a learned
    # codebook", so the historical two-way split is kept alongside the three-way one: the old
    # macros keep their meaning and the new group is reported beside them, rather than silently
    # changing what \xfitRotN counts.
    eq_only = [p for p in rs if p["method"].startswith("eq")]
    uq_only = [p for p in rs if p["method"].startswith("uq")]

    def summ(ps):
        return {"n": len(ps), "outside_band": sum(abs(p["delta"]) > BAND for p in ps),
                "max_abs_delta": max((abs(p["delta"]) for p in ps), default=0.0),
                "max_delta": max((p["delta"] for p in ps), default=0.0),
                "min_delta": min((p["delta"] for p in ps), default=0.0)}
    out = {"band": BAND, "all": summ(scored), "rotation_only": summ(rot), "with_codebook": summ(cb),
           "rotation_and_scales": summ(rs), "eigq_only": summ(eq_only), "unrotated_only": summ(uq_only),
           "pairs": pairs}

    print(f"{'direction':24s} {'encoder':15s} {'method':26s} {'in-dom':>8s} {'x-fit':>8s} {'delta':>8s}")
    for p in sorted(scored, key=lambda p: (p["direction"], p["model"], p["method"])):
        flag = "  OUT" if abs(p["delta"]) > BAND else ""
        print(f"{p['direction']:24s} {SHORT.get(p['model'], p['model']):15s} {p['method']:26s} "
              f"{p['same_corpus_deficit']:+8.4f} {p['crossfit_deficit']:+8.4f} {p['delta']:+8.4f}{flag}")
    for p in pairs:
        if p["delta"] is None:
            print(f"{p['direction']:24s} {SHORT.get(p['model'], p['model']):15s} {p['method']:26s}   ({p['note']})")
    for k in ("all", "rotation_only", "rotation_and_scales", "eigq_only", "unrotated_only",
              "with_codebook"):
        s = out[k]
        print(f"\n{k:14s} n={s['n']:2d} outside +-{BAND}: {s['outside_band']:2d}  "
              f"delta range [{s['min_delta']:+.4f}, {s['max_delta']:+.4f}]")
    print("\nLaTeX macros:")
    print(f"\\newcommand{{\\xfitN}}{{{out['all']['n']}}}")
    print(f"\\newcommand{{\\xfitOut}}{{{out['all']['outside_band']}}}")
    print(f"\\newcommand{{\\xfitRotN}}{{{out['rotation_only']['n']}}}")
    print(f"\\newcommand{{\\xfitRotOut}}{{{out['rotation_only']['outside_band']}}}")
    print(f"\\newcommand{{\\xfitCbN}}{{{out['with_codebook']['n']}}}")
    print(f"\\newcommand{{\\xfitCbOut}}{{{out['with_codebook']['outside_band']}}}")
    print(f"\\newcommand{{\\xfitEqN}}{{{out['eigq_only']['n']}}}")
    print(f"\\newcommand{{\\xfitEqOut}}{{{out['eigq_only']['outside_band']}}}")
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
        print(f"-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
