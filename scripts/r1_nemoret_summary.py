"""Emit the second wide checkpoint's results as a markdown block, from the artifacts.

The pre-registration's RESULTS section is compared against predictions nobody may edit, so the
numbers in it must not be typed by hand off a terminal. This reads the same three artifacts
every other reported number comes from -- the ledger, the certification battery, and the
usable-width record -- and prints the block.

    PYTHONPATH=src:scripts python scripts/r1_nemoret_summary.py >> \\
        runs/r1_cert/PREREGISTRATION_nemoret.md

Prints what it could NOT find as well as what it found: a missing cell has to be a named
missing cell, never a silent gap that reads as "we did not test that".
"""

import argparse
import csv
import json
from pathlib import Path

MODEL = "nemoret-colembed-3b-v1"
BATTERY_KEYS = {"nr-19k": "ViDoRe 19k (2,419 q)",
                "nr-mmdocir": "MMDocIR (1,658 q)",
                "nr-wide40k": "ViDoRe 40k (2,419 q)"}
# Names only, no ratios. The ratio has its own column, computed from the ledger's bytes; a
# nominal ratio baked into the label would sit beside it and win in a reader's memory the one
# time the two disagree -- and this block is pasted into a file nobody may edit afterwards.
PRETTY = {"bin": "binarization", "pca384": "PCA-384", "pool50": "pool50",
          "eq1": "EigQ-1", "eq2": "EigQ-2", "eq3": "EigQ-3",
          "pcapq256m64": "PCA256->PQ64", "stack-pool50-pca256-m64": "full stack",
          "ss8": "spectral head 8", "ss16": "spectral head 16", "ss32": "spectral head 32"}


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs")
    a = ap.parse_args()
    runs = Path(a.runs)
    missing = []

    width = load(runs / "r1_cert" / "usable_width.json") or {}
    cert = load(runs / "r1_cert" / "noninferiority.json") or {}
    if not cert:
        missing.append("runs/r1_cert/noninferiority.json (the battery has not been rebuilt)")

    print("## Measured\n")
    for label, note in ((MODEL, "int8, the substrate every table row uses"),
                        (f"{MODEL}-fp16", "fp16, same pages and same forward pass")):
        w = width.get(label)
        if not w:
            missing.append(f"usable width for {label}")
            continue
        print(f"* usable width **{w['usable_width_pct']}%** "
              f"(k90 = {w['k90_no_top1']} of {w['d_nominal'] - 1}, "
              f"{w['n_tokens']:,} tokens from {w['n_pages_fit']} pages) — {note}")

    rows = []
    ledger = runs / "r1_frontier.csv"
    if ledger.exists():
        rows = [r for r in csv.DictReader(ledger.open()) if r["model"] == MODEL]
    if not rows:
        missing.append("nemoret rows in runs/r1_frontier.csv (the ledger has not been rebuilt)")

    full_by = {}
    for r in rows:
        if r["method"] == "full":
            full_by[(r["dataset"], r["point"], r["seed"])] = float(r["bytes_page"])

    alpha_bonf = 0.05 / len(cert) if cert else float("nan")
    print(f"\n## Certificates (margin 0.01 nDCG@10, Bonferroni {0.05:.2f}/{len(cert)} "
          f"= {alpha_bonf:.2e})\n")
    for key, title in BATTERY_KEYS.items():
        hits = {k.split("/", 1)[1]: v for k, v in cert.items() if k.startswith(key + "/")}
        if not hits:
            missing.append(f"battery entry {key}")
            continue
        print(f"**{title}**\n")
        print("| recipe | ratio | nDCG@10 | deficit | p | certified |")
        print("|---|---|---|---|---|---|")
        for m, rec in sorted(hits.items(), key=lambda kv: kv[1]["mean_deficit"]):
            ds = "mmdocir" if "mmdocir" in key else "vidore_v3"
            pt = "wide40k" if "40k" in key else "all"
            row = next((r for r in rows if r["method"] == m and r["dataset"] == ds
                        and r["point"] == pt), None)
            ratio = ndcg = "--"
            if row:
                fb = full_by.get((ds, pt, row["seed"]))
                if fb:
                    ratio = f"{fb / float(row['bytes_page']):.1f}x"
                ndcg = f"{float(row['ndcg10']):.4f}"
            verdict = ("**yes**" if rec["p"] <= alpha_bonf
                       else ("yes (nominal only)" if rec["certified"] else "no"))
            print(f"| {PRETTY.get(m, m)} | {ratio} | {ndcg} | {rec['mean_deficit']:+.4f} "
                  f"| {rec['p']:.4f} | {verdict} |")
        print()

    if missing:
        print("## NOT AVAILABLE\n")
        for m in missing:
            print(f"* {m}")
        print("\nThese are named gaps, not results. Nothing above should be read as covering "
              "them.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
