"""The deployment frontier: what a certified index costs per page, and what it buys.

Why this exists. The paper argues that the compression REGIME belongs to the encoder head, and
reports regimes as ratios. A ratio is relative to the encoder's own uncompressed index, so a
reviewer can fairly object that the comparison is rigged: a 4,096-dimensional sign code spends
more bits per page than a 128-dimensional int8 one, and "wide tolerates 8x" might be nothing
more than that. The answer is to drop the ratio and use the unit a deployment actually pays,
BYTES PER PAGE, and to plot quality against it across every certified recipe. Nothing here is
new measurement: every number is already in the ledger and the battery.

Two authorities, deliberately kept apart:
  * runs/r1_frontier.csv    -- bytes_page and nDCG@10 for every (model, point, method).
  * runs/r1_cert/noninferiority.json -- the permutation battery's p per cell, which is what
    "certified" means in the paper. The ledger's own `noninferior` column is a normal
    approximation and is NOT used to award a certificate here.
A recipe therefore enters the frontier only when the battery tested it AND its p clears the
Bonferroni threshold 0.05/|family|; cells that clear only the nominal level are carried
separately, so a reader can see the frontier with and without them.

Populations excluded, and why:
  * truncation-ladder rungs (<model>-f<width>) and the d128 slice   -- manipulations, not releases;
  * fp16 twins (<model>-fp16) and the SDPA re-embed                 -- substrate controls;
  * the control operators (rq-b, xb2, uq-b, FDE)                    -- they attribute the
    mechanism, they are not recipes anyone would ship.

Writes runs/r1_cert/pareto.json and prints the matched-byte comparison the prose quotes.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

LEDGER = Path("runs/r1_frontier.csv")
BATTERY = Path("runs/r1_cert/noninferiority.json")
OUT = Path("runs/r1_cert/pareto.json")

# Released checkpoints only: label -> ledger model name. Order is wide first, then the two
# 320-d heads, then the 128-d ones, so the printed table reads as the paper's two regimes.
RELEASED = [
    ("ColEmbed", "nemotron-colembed-v2-8b", 4096),
    ("NemoRet", "nemoret-colembed-3b-v1", 3072),
    ("4b-v2", "nemotron-colembed-v2-4b", 2560),
    ("Tomoro-8B", "tomoro-colqwen3-8b", 320),
    ("Tomoro-4B", "tomoro-colqwen3-4b", 320),
    ("ColNomic", "colnomic-multimodal-7b", 128),
    ("ColNomic-3B", "colnomic-multimodal-3b", 128),
    ("ColQwen", "colqwen25-3b", 128),
    ("ColPali", "colpali-v1.3", 128),
    ("ColModernVBERT", "colmodernvbert", 128),
    ("ColSmol", "colsmol-500m", 128),
]

# Battery family prefixes for the ViDoRe 19k cell of each released encoder, copied from
# r1_gen_cert_table.py so the two tables cannot disagree about which family a cell belongs to.
VIDORE_19K_FAMILIES = {
    "nemotron-colembed-v2-8b": ("ce-19k", "pool-ce-vidore"),
    "nemoret-colembed-3b-v1": ("nr-19k",),
    "nemotron-colembed-v2-4b": ("c4b-19k",),
    "tomoro-colqwen3-8b": ("ts8-19k",),
    "tomoro-colqwen3-4b": ("ts4-19k",),
    "colnomic-multimodal-7b": ("wide19k", "pool-cn-vidore"),
    "colnomic-multimodal-3b": ("cn3b-19k",),
    "colqwen25-3b": ("cq-19k",),
    "colpali-v1.3": ("colpali19k",),
    "colmodernvbert": ("cmvb-19k",),
    "colsmol-500m": ("cs-19k",),
}

CONTROL_PREFIXES = ("rq", "sba", "xb", "fde", "uq")

PRETTY = {"bin": "binarization", "eq1": "EigQ-1", "eq2": "EigQ-2", "eq3": "EigQ-3",
          "ss8": "EigQ-h8", "ss16": "EigQ-h16", "ss32": "EigQ-h32",
          "pool50": "pool50", "pool33": "pool33", "pool25": "pool25", "pool12": "pool12",
          "pca64": "PCA-64", "pca128": "PCA-128", "pca160": "PCA-160", "pca192": "PCA-192",
          "pca256": "PCA-256", "pca320": "PCA-320", "pca384": "PCA-384", "pca512": "PCA-512",
          "pca1641": "PCA-1641", "bin-pca1641": "PCA-1641$\\to$bin",
          "bin-pca128": "PCA-128$\\to$bin", "bin-pca160": "PCA-160$\\to$bin",
          "bin-pca192": "PCA-192$\\to$bin", "bin-pca256": "PCA-256$\\to$bin",
          "pcapq64m16": "PCA-64$\\to$PQ16", "pcapq64m32": "PCA-64$\\to$PQ32",
          "pcapq128m32": "PCA-128$\\to$PQ32", "pcapq256m64": "PCA-256$\\to$PQ64",
          # residual quantization (ColBERTv2/PLAID codec). NOT "rq": that prefix is the
          # Haar-random-basis control and CONTROL_PREFIXES filters it out.
          "resq1": "ResQ-1", "resq2": "ResQ-2", "resq3": "ResQ-3",
          "stack-pool50-pca256-m64": "stack", "stack-pool50-pca64-m16": "stack"}


def is_control(method):
    return any(method.startswith(p) for p in CONTROL_PREFIXES)


def load_battery():
    """cell key -> record, plus the Bonferroni threshold the paper applies to this family."""
    batt = json.load(open(BATTERY))
    cells = {k: v for k, v in batt.items() if not k.startswith("_")}
    return cells, 0.05 / len(cells)


def load_ledger():
    """(model, dataset, point, method) -> {bytes, ndcg} at seed s0, untagged rows only.

    Seed s0 only: the wide tiers are single-seed by construction, and mixing a 3-seed mean into
    a frontier whose other points are single-seed would compare two different estimators.
    """
    out = {}
    for r in csv.DictReader(open(LEDGER)):
        if r["tag_suffix"] or r["seed"] != "s0":
            continue
        try:
            b, n = float(r["bytes_page"]), float(r["ndcg10"])
        except ValueError:
            continue
        out[(r["model"], r["dataset"], r["point"], r["method"])] = {"bytes": b, "ndcg": n}
    return out


def full_reference(ledger, model):
    """ColNomic's uncompressed ViDoRe row sits at point 'all' while its compressed rows sit at
    'wide19k' (the ledger's point alias, see PAPER_LOG). Try both, in that order."""
    for point in ("all", "wide19k"):
        hit = ledger.get((model, "vidore_v3", point, "full"))
        if hit:
            return hit, point
    return None, None


def main():
    ledger = load_ledger()
    cells, bonf = load_battery()
    rows = []
    for label, model, d in RELEASED:
        full, full_point = full_reference(ledger, model)
        if full is None:
            print(f"!! no uncompressed ViDoRe row for {label} ({model})")
            continue
        fams = VIDORE_19K_FAMILIES[model]
        for key, rec in cells.items():
            fam, _, method = key.rpartition("/")
            if fam not in fams or is_control(method) or method == "full":
                continue
            # the measurement: try the compressed row at either point spelling
            meas = (ledger.get((model, "vidore_v3", "wide19k", method))
                    or ledger.get((model, "vidore_v3", "all", method)))
            if meas is None or meas["bytes"] <= 0:
                print(f"!! battery cell {key} has no ledger row for {label}")
                continue
            rows.append({
                "encoder": label, "model": model, "d": d, "method": method,
                "pretty": PRETTY.get(method, method),
                "kb_page": meas["bytes"] / 1024.0, "ndcg": meas["ndcg"],
                "full_kb": full["bytes"] / 1024.0, "full_ndcg": full["ndcg"],
                "ratio": full["bytes"] / meas["bytes"],
                "deficit": rec["mean_deficit"], "p": rec["p"],
                "certified": rec["p"] < bonf, "nominal": bonf <= rec["p"] < 0.05,
                "full_point": full_point,
            })

    # The frontier: among CORRECTED certificates, the recipes no other certified recipe beats
    # on both axes (fewer bytes AND higher nDCG@10).
    cert = [r for r in rows if r["certified"]]
    frontier = [a for a in cert
                if not any(b["kb_page"] <= a["kb_page"] and b["ndcg"] >= a["ndcg"]
                           and (b["kb_page"], -b["ndcg"]) != (a["kb_page"], -a["ndcg"])
                           for b in cert)]
    frontier.sort(key=lambda r: r["kb_page"])

    # Uncompressed points, for the "what does the encoder cost before any compression" column.
    uncompressed = []
    for label, model, d in RELEASED:
        full, point = full_reference(ledger, model)
        if full:
            uncompressed.append({"encoder": label, "d": d, "kb_page": full["bytes"] / 1024.0,
                                 "ndcg": full["ndcg"], "point": point})

    payload = {"_meta": {"bonferroni": bonf, "battery_cells": len(cells),
                         "corpus": "vidore_v3 19,252 pages / 2,419 queries",
                         "note": "certified = battery p < 0.05/|family|; nominal = p < 0.05 only"},
               "uncompressed": uncompressed, "recipes": rows, "frontier": frontier}
    OUT.write_text(json.dumps(payload, indent=1))

    print(f"battery family {len(cells)} cells, Bonferroni {bonf:.3g}\n")
    print("=== uncompressed ===")
    for u in sorted(uncompressed, key=lambda r: -r["d"]):
        print(f"  {u['encoder']:16s} d={u['d']:5d}  {u['kb_page']:8.1f} KB  {u['ndcg']:.4f}")
    print("\n=== every corrected certificate, cheapest first ===")
    for r in sorted(cert, key=lambda r: r["kb_page"]):
        print(f"  {r['kb_page']:8.1f} KB  {r['ndcg']:.4f}  {r['encoder']:16s} "
              f"{r['pretty']:18s} {r['ratio']:6.1f}x  p={r['p']:.2g}")
    print("\n=== Pareto frontier (corrected certificates only) ===")
    for r in frontier:
        print(f"  {r['kb_page']:8.1f} KB  {r['ndcg']:.4f}  {r['encoder']:16s} "
              f"{r['pretty']:18s} {r['ratio']:6.1f}x")
    print("\n=== nominal-only certificates (not on the frontier above) ===")
    for r in sorted((r for r in rows if r["nominal"]), key=lambda r: r["kb_page"]):
        print(f"  {r['kb_page']:8.1f} KB  {r['ndcg']:.4f}  {r['encoder']:16s} "
              f"{r['pretty']:18s} {r['ratio']:6.1f}x  p={r['p']:.2g}")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
