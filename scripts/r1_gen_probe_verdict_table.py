"""Emit probe.tex, probe_macros.tex and probe_bounds.tex: the fixed-probe table (8x binarization
on every checkpoint and corpus) with its three-outcome verdicts, the ranges the prose quotes
from it, and the supplementary bounds the main table has no room for.

Sources:
  runs/r1_cert/probe_three_outcome.json  -- per cell: n, mean deficit, upper and lower
      confidence bounds at 95% and Bonferroni-adjusted over the 344-test family, obtained by
      inverting the battery's sign-flip test (scripts/r1_probe_bounds.py; p = (hits+1)/(B+1),
      seed 0, 10^5 flips, 10^6 for the cells on the pre-registered Monte-Carlo re-run list).
  runs/r1_frontier.csv                   -- the NT cells: ledger aggregates (full minus
      binarized nDCG@10) for checkpoint/corpus pairs that were logged but have no per-query
      export and therefore no test.

Columns per corpus. Loss: mean per-query nDCG@10 deficit. Bound: the adjusted one-sided upper
bound. Verdict at delta = 0.01:

    Pass   adjusted upper bound below delta
    Nom.   only the 95% upper bound below delta
    Fail   adjusted LOWER bound above delta (positive evidence of a loss above the margin)
    ?      neither bound clears delta after correction
    NT     ledger aggregate, not tested
    --     not run

    python scripts/r1_gen_probe_verdict_table.py [--root .] [--out paper_tables]
"""
import argparse
import csv
import json
from pathlib import Path

DELTA = 0.01
CORPORA = ("vidore", "mmdocir", "slides")
LEDGER_DATASET = {"vidore": "vidore_v3", "mmdocir": "mmdocir", "slides": "realmmrag_slides"}
# (table label, head width or None, ledger model label), None = rule between groups
ROWS = [
    "No projection head",
    ("ColEmbed", None, "nemotron-colembed-v2-8b"),
    ("NemoRet", None, "nemoret-colembed-3b-v1"),
    ("4b-v2", None, "nemotron-colembed-v2-4b"),
    "Projection head",
    ("Tomoro-8B", 320, "tomoro-colqwen3-8b"),
    ("Tomoro-4B", 320, "tomoro-colqwen3-4b"),
    ("ColNomic", 128, "colnomic-multimodal-7b"),
    ("ColNomic-3B", 128, "colnomic-multimodal-3b"),
    ("ColQwen", 128, "colqwen25-3b"),
    ("ColPali", 128, "colpali-v1.3"),
    ("ColModernVBERT", 128, "colmodernvbert"),
    ("ColSmol", 128, "colsmol-500m"),
    "Truncation control",
    ("ColEmbed-d128", 128, "nemotron-colembed-v2-8b-d128"),
]
WIDE = {"ColEmbed", "NemoRet", "4b-v2"}
NARROW = {"Tomoro-8B", "Tomoro-4B", "ColNomic", "ColNomic-3B", "ColQwen", "ColPali",
          "ColModernVBERT", "ColSmol"}


def num(x, places=4):
    """Fixed-point with a text-mode minus; a value that rounds to zero prints unsigned."""
    s = f"{abs(x):.{places}f}"
    return ("$-$" if x < 0 and float(s) != 0 else "") + s


def verdict(rec):
    """Three-outcome verdict of a bounds record (probe_three_outcome.json's keys)."""
    if rec["ub_adj_exact"] < DELTA:
        v = "Pass"
    elif rec["ub_95_exact"] < DELTA:
        v = "Nom."
    elif rec["lb_adj_exact"] > DELTA:
        v = "Fail"
    else:
        v = "?"
    # the outcomes stored next to the bounds must say the same thing
    assert (v == "Pass") == (rec["outcome_adj"] == "non-inferior"), rec
    assert (v == "Fail") == (rec["outcome_adj"] == "inferior"), rec
    assert (v in ("Pass", "Nom.")) == (rec["outcome_95"] == "non-inferior"), rec
    return v


def load_bounds(path):
    js = json.loads(Path(path).read_text())
    return {k: r for k, r in js.items() if not k.startswith("_")}, js["_design"]


def load_ledger(root):
    """Untagged seed-s0 ledger rows keyed by (model, dataset, point, method)."""
    led = {}
    with open(Path(root) / "runs" / "r1_frontier.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["seed"] == "s0" and not r["tag_suffix"].strip():
                led[(r["model"], r["dataset"], r["point"], r["method"])] = r
    return led


def ledger_loss(led, model, dataset, point):
    """(full nDCG@10, full minus binarized) from the ledger, or None if the pair was not run."""
    full, binr = led.get((model, dataset, point, "full")), led.get((model, dataset, point, "bin"))
    if full is None or binr is None:
        return None
    loss = float(full["ndcg10"]) - float(binr["ndcg10"])
    assert abs(loss - float(binr["mean_diff"])) < 1e-9, (model, dataset, point)
    return float(full["ndcg10"]), loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="directory holding runs/")
    ap.add_argument("--out", default="paper_tables", help="directory the .tex files are written to")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    recs, design = load_bounds(root / "runs" / "r1_cert" / "probe_three_outcome.json")
    assert design["delta"] == DELTA and design["n_tests"] == 344, design
    by = {(r["encoder"], r["corpus"]): r for r in recs.values()}
    led = load_ledger(root)

    # every cell as (kind, loss, record): tested / NT / missing
    cells = {}
    for row in ROWS:
        if isinstance(row, str):
            continue
        enc, _, model = row
        for c in CORPORA:
            if (enc, c) in by:
                cells[(enc, c)] = ("tested", by[(enc, c)]["mean_deficit"], by[(enc, c)])
            else:
                lg = ledger_loss(led, model, LEDGER_DATASET[c], "all")
                cells[(enc, c)] = ("NT", lg[1], None) if lg else ("--", None, None)
    assert sum(k == "tested" for k, _, _ in cells.values()) == len(by), "a bounds record is not printed"

    # ---- probe.tex -------------------------------------------------------------------------
    gap = "@{\\hspace{6pt}}"
    lines = [
        f"\\begin{{tabular}}{{@{{}}lc@{{\\hspace{{5pt}}}}rrc{gap}rrc{gap}rrc@{{}}}}",
        "\\toprule",
        f" & Head & \\multicolumn{{3}}{{c{gap}}}{{ViDoRe}} & \\multicolumn{{3}}{{c{gap}}}{{MMDocIR}}"
        " & \\multicolumn{3}{c@{}}{Slides} \\\\",
        "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(l){9-11}",
        "Encoder & dim. & Loss & Bound & Verdict & Loss & Bound & Verdict & Loss & Bound & Verdict \\\\",
    ]
    for row in ROWS:
        if isinstance(row, str):
            lines += ["\\midrule", f"\\multicolumn{{11}}{{@{{}}l}}{{\\emph{{{row}}}}} \\\\"]
            continue
        enc, head, _ = row
        parts = []
        for i, c in enumerate(CORPORA):
            kind, loss, rec = cells[(enc, c)]
            if kind == "tested":
                parts.append(f"{num(loss)} & {num(rec['ub_adj_exact'])} & {verdict(rec)}")
            elif kind == "NT":
                parts.append(f"{num(loss)} & -- & NT")
            else:
                last = i == len(CORPORA) - 1
                parts.append(f"\\multicolumn{{3}}{{c{'@{}' if last else gap}}}{{--}}")
        lines.append(f"{enc} & {head if head else '--'} & " + " & ".join(parts) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    header = [
        "% Generated by scripts/r1_gen_probe_verdict_table.py from",
        "% runs/r1_cert/probe_three_outcome.json (scripts/r1_probe_bounds.py: p = (hits+1)/(B+1),",
        "% bounds by test inversion, deterministic ties, pre-registered Monte-Carlo rule) and",
        "% runs/r1_frontier.csv (NT cells).",
        "% Loss: mean nDCG@10 deficit under 8x binarization. Bound: one-sided upper confidence bound,",
        "% Bonferroni-adjusted over the 344-test family. Verdict at delta = 0.01: Pass = adjusted bound",
        "% below delta; Nom. = only the 95% bound below delta; ? = neither bound clears delta after",
        "% correction; Fail = adjusted LOWER bound above delta; NT = ledger aggregate, not tested;",
        "% -- = not run. The 95% and lower bounds are in probe_bounds.tex.",
    ]
    out.mkdir(parents=True, exist_ok=True)
    (out / "probe.tex").write_text("\n".join(header + lines) + "\n")

    # ---- probe_macros.tex: the ranges the prose quotes, three decimals ------------------------
    macros = ["% Generated by scripts/r1_gen_probe_verdict_table.py -- ranges over the cells probe.tex "
              "prints (tested and NT cells for the loss, tested cells for the adjusted bound), 3 decimals."]
    for group, name in ((NARROW, "Narrow"), (WIDE, "Wide")):
        for c, cname in (("mmdocir", "MM"), ("slides", "Sl"), ("vidore", "Vid")):
            loss = [l for (e, cc), (k, l, _) in cells.items() if e in group and cc == c and k != "--"]
            adj = [r["ub_adj_exact"] for (e, cc), (k, _, r) in cells.items()
                   if e in group and cc == c and k == "tested"]
            for suffix, v in (("Lo", min(loss)), ("Hi", max(loss)), ("AdjLo", min(adj)),
                              ("AdjHi", max(adj))):
                macros.append(f"\\newcommand{{\\probe{name}{cname}{suffix}}}{{{num(v, 3)}}}")
    (out / "probe_macros.tex").write_text("\n".join(macros) + "\n")

    # ---- probe_bounds.tex: the bounds the main table omits ------------------------------------
    b = ["% Generated by scripts/r1_gen_probe_verdict_table.py from runs/r1_cert/probe_three_outcome.json.",
         "% Per corpus: the 95% one-sided upper bound on the 8x-binarization deficit, and the",
         "% Bonferroni-adjusted (0.05/344) lower and upper bounds. The verdicts of probe.tex compare",
         "% these three numbers with delta = 0.01. Cells without a per-query export carry no bound.",
         f"\\begin{{tabular}}{{@{{}}lrrr{gap}rrr{gap}rrr@{{}}}}",
         "\\toprule",
         f" & \\multicolumn{{3}}{{c{gap}}}{{ViDoRe}} & \\multicolumn{{3}}{{c{gap}}}{{MMDocIR}}"
         " & \\multicolumn{3}{c@{}}{Slides} \\\\",
         "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(l){8-10}",
         "Encoder & 95\\% up. & Adj.\\ low. & Adj.\\ up. & 95\\% up. & Adj.\\ low. & Adj.\\ up."
         " & 95\\% up. & Adj.\\ low. & Adj.\\ up. \\\\"]
    for row in ROWS:
        if isinstance(row, str):
            b += ["\\midrule", f"\\multicolumn{{10}}{{@{{}}l}}{{\\emph{{{row}}}}} \\\\"]
            continue
        enc = row[0]
        parts = []
        for i, c in enumerate(CORPORA):
            kind, _, rec = cells[(enc, c)]
            if kind == "tested":
                parts.append(f"{num(rec['ub_95_exact'])} & {num(rec['lb_adj_exact'])} & "
                             f"{num(rec['ub_adj_exact'])}")
            else:
                last = i == len(CORPORA) - 1
                parts.append(f"\\multicolumn{{3}}{{c{'@{}' if last else gap}}}{{--}}")
        b.append(f"{enc} & " + " & ".join(parts) + " \\\\")
    b += ["\\bottomrule", "\\end{tabular}"]
    (out / "probe_bounds.tex").write_text("\n".join(b) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {out / 'probe.tex'}, {out / 'probe_macros.tex'}, {out / 'probe_bounds.tex'}")


if __name__ == "__main__":
    main()
