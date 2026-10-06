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
  runs/r1_cert/mmdocir_fill.json         -- the MMDocIR cells of checkpoints that had no
      MMDocIR run in the battery, tested after the family was closed, outside the 344 tests, at
      the same corrected level (PREREGISTRATION_mmdocir_fill.md). Printed as the macros of
      tables_final/numbers.tex (FILL_MACRO; the macro names are not in any data file).
  runs/r1_cert/probe_gapfill.json        -- four cells that had a ledger loss
      or no run and no per-query test (ColNomic on ViDoRe and MMDocIR, ColSmol on MMDocIR,
      ColEmbed-d128 on slides), tested after the family was closed, outside the 344 tests, at
      the same corrected level, with the same procedure (scripts/r1_probe_gapfill_eval.py).
      Printed as literals. The submitted table does not mark these seven cells; they are
      listed in SUPPLEMENT.md 6.1.
  runs/r1_cert/bounds_clustered.json     -- marker b: a Pass cell that, under clustered flips
      (one sign per source document), is not corrected or is unresolved at 10^7 flips.
  runs/r1_cert/int8_renorm_check.json    -- marker a: head-less checkpoints whose native index is
      not re-normalized, i.e. whose dequantized token norm was measured and is not 1.
  runs/r1_cert/head_taxonomy.json        -- the stored width d (cross-checked against
      checkpoints.csv); the truncation control's width comes from its ledger fit tag (-d128).

Columns per corpus. Loss: mean per-query nDCG@10 deficit. Bound: the adjusted one-sided upper
bound. Verdict at delta = 0.01:

    Pass   adjusted upper bound below delta
    Nom.   only the 95% upper bound below delta
    Fail   adjusted LOWER bound above delta (positive evidence of a loss above the margin)
    ?      neither bound clears delta after correction
    not tested   ledger aggregate (Loss printed, Bound and Verdict span one cell)
    not run      no ledger row (spans all three cells)

No cell of the submitted table is "not tested" or "not run"; the two spans are kept for a
checkpoint/corpus pair without a record in any of the files above.

    python scripts/r1_gen_probe_verdict_table.py [--root .] [--out paper_tables] [--numbers PATH]

--numbers points to tables_final/numbers.tex; when given, every fill macro's value is checked
against mmdocir_fill.json at four decimals.
"""
import argparse
import csv
import json
import re
from pathlib import Path

DELTA = 0.01
CORPORA = ("vidore", "mmdocir", "slides")
LEDGER_DATASET = {"vidore": "vidore_v3", "mmdocir": "mmdocir", "slides": "realmmrag_slides"}
# (table label, expected head width or None, ledger model label); a string starts a group. The
# printed width is read from head_taxonomy.json / the ledger fit tag; the second field only
# says whether a head is expected and is asserted against the data.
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
# fill-cell macro stems in tables_final/numbers.tex (\\fill<stem>MM, \\fill<stem>MMBound). Naming
# only: these names are in no data file, the values behind them are asserted with --numbers.
FILL_MACRO = {"Tomoro-8B": "TsEight", "Tomoro-4B": "TsFour", "ColNomic-3B": "Cnb"}
NARROW = {"Tomoro-8B", "Tomoro-4B", "ColNomic", "ColNomic-3B", "ColQwen", "ColPali",
          "ColModernVBERT", "ColSmol"}


def _display(text: str) -> str:
    """Printed name of nemotron-colembed-v2-4b. Data files and cell keys keep the label "4b-v2"."""
    import re
    return re.sub(r"(?<![\w/-])4b-v2(?![\w])", "ColEmbed-4B", text)


def num(x, places=4):
    """Fixed-point with a text-mode minus; a value that rounds to zero prints unsigned."""
    s = f"{abs(x):.{places}f}"
    return ("$-$" if x < 0 and float(s) != 0 else "") + s


def verdict_of_bounds(rec):
    """Three-outcome verdict from the 95% and adjusted bounds (any record with the *_exact keys)."""
    if rec["ub_adj_exact"] < DELTA:
        v = "Pass"
    elif rec["ub_95_exact"] < DELTA:
        v = "Nom."
    elif rec["lb_adj_exact"] > DELTA:
        v = "Fail"
    else:
        v = "?"
    return v


def verdict(rec):
    """Three-outcome verdict of a bounds record (probe_three_outcome.json's keys)."""
    v = verdict_of_bounds(rec)
    # the outcomes stored next to the bounds must say the same thing
    assert (v == "Pass") == (rec["outcome_adj"] == "non-inferior"), rec
    assert (v == "Fail") == (rec["outcome_adj"] == "inferior"), rec
    assert (v in ("Pass", "Nom.")) == (rec["outcome_95"] == "non-inferior"), rec
    return v


def verdict_fill(rec):
    """Verdict of an mmdocir_fill.json cell; must equal the verdict and flags stored with it."""
    v = verdict_of_bounds(rec)
    assert v == rec["verdict"], rec
    assert (v == "Pass") == rec["certified_corrected"], rec
    assert (v in ("Pass", "Nom.")) == rec["certified_nominal"], rec
    return v


def fmt_int(n):
    """4096 -> 4{,}096."""
    return f"{n:,}".replace(",", "{,}")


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
    ap.add_argument("--numbers", default=None,
                    help="tables_final/numbers.tex: check the fill macros' values against the data")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    recs, design = load_bounds(root / "runs" / "r1_cert" / "probe_three_outcome.json")
    assert design["delta"] == DELTA and design["n_tests"] == 344, design
    by = {(r["encoder"], r["corpus"]): r for r in recs.values()}
    led = load_ledger(root)
    cert = root / "runs" / "r1_cert"

    # fill cells, tested outside the family at the same corrected level
    fill_js = json.loads((cert / "mmdocir_fill.json").read_text())
    fd = fill_js["_design"]
    assert fd["margin"] == DELTA and abs(fd["threshold_corrected"] - 0.05 / 344) < 1e-15, fd
    assert abs(fd["threshold_corrected"] - design["levels"]["adj"]) < 1e-15, fd
    fill = {k: v for k, v in fill_js.items() if not k.startswith("_")}

    # gap-fill cells, same test and level, keyed by table label and corpus
    # (the slides record of the truncation control carries its own model label, "-sdpa")
    gap_js = json.loads((cert / "probe_gapfill.json").read_text())
    gd = gap_js["_design"]
    assert gd["margin"] == DELTA and abs(gd["threshold_corrected"] - design["levels"]["adj"]) < 1e-15, gd
    corpus_of = {v: k for k, v in LEDGER_DATASET.items()}
    gapfill = {(r["name"], corpus_of[k.split("/")[1]]): r for k, r in gap_js.items()
               if not k.startswith("_")}
    assert len(gapfill) == len(gap_js) - 1, "two gap-fill records for one cell"
    labels = {row[0] for row in ROWS if not isinstance(row, str)}
    assert all(e in labels for e, _ in gapfill), sorted(gapfill)

    # marker b: clustered-flip records of every tested cell
    clus = json.loads((cert / "bounds_clustered.json").read_text())
    assert clus["_meta"]["margin"] == DELTA and clus["_meta"]["n_tests"] == 344, clus["_meta"]
    clus = clus["cells"]
    missing = [k for k in recs if k not in clus]
    assert not missing, f"tested cells without a clustered record: {missing}"

    # marker a: native index not re-normalized = dequantized token norm measured and not 1
    renorm = {k: v for k, v in json.loads((cert / "int8_renorm_check.json").read_text()).items()
              if not k.startswith("_")}
    mark_a = set()
    for enc, r in renorm.items():
        key = r["battery_cell"]
        assert recs[key]["encoder"] == enc and recs[key]["corpus"] == "vidore", (enc, key)
        assert abs(r["bin_deficit_vs_raw_reference"] - recs[key]["mean_deficit"]) < 1e-6, enc
        tn = r["dequantized_token_norm"]
        if tn is not None and round(tn["mean"], 4) != 1.0:
            mark_a.add(enc)

    # stored width d: head_taxonomy.json, cross-checked with checkpoints.csv and the probe records
    tax = json.loads((cert / "head_taxonomy.json").read_text())
    with open(cert / "checkpoints.csv", newline="") as fh:
        ckpt = {r["name"]: r for r in csv.DictReader(fh)}
    width = {}
    for row in ROWS:
        if isinstance(row, str):
            continue
        enc, head, model = row
        heads = {r["head"] for r in recs.values() if r["encoder"] == enc}
        assert len(heads) == 1, (enc, heads)
        if enc in tax:
            t = tax[enc]
            width[enc] = t["d"]
            assert int(ckpt[enc]["head_dim"]) == t["d"], enc
            assert ckpt[enc]["config"] == model, enc
            assert t["has_projection"] == (head is not None), enc
            assert heads == ({str(t["d"])} if t["has_projection"] else {"none"}), (enc, heads)
            if head is not None:
                assert head == t["d"], enc
        else:
            # truncation control: no taxonomy entry; width from the ledger fit tag "...-d<k>"
            assert heads == {"prefix"}, (enc, heads)
            tags = {r["fit_tag"] for (m, _, _, _), r in led.items() if m == model}
            ks = {int(mt.group(1)) for t in tags for mt in [re.search(r"-d(\d+)$", t)] if mt}
            assert len(ks) == 1, (enc, tags)
            width[enc] = ks.pop()
            assert width[enc] == head, enc

    # every cell as (kind, loss, record): tested / NT / missing
    cells = {}
    for row in ROWS:
        if isinstance(row, str):
            continue
        enc, _, model = row
        for c in CORPORA:
            if (enc, c) in by:
                cells[(enc, c)] = ("tested", by[(enc, c)]["mean_deficit"], by[(enc, c)])
            elif (enc, c) in gapfill:
                assert not (c == "mmdocir" and model in fill), (enc, c)
                rec = gapfill[(enc, c)]
                cells[(enc, c)] = ("gapfill", rec["mean_deficit"], rec)
            elif c == "mmdocir" and model in fill:
                f = fill[model]
                assert f["name"] == enc and enc in FILL_MACRO, (enc, f["name"])
                rec = f["cells"]["bin"]
                cells[(enc, c)] = ("fill", rec["mean_deficit"], rec)
            else:
                lg = ledger_loss(led, model, LEDGER_DATASET[c], "all")
                cells[(enc, c)] = ("NT", lg[1], None) if lg else ("--", None, None)
    assert sum(k == "tested" for k, _, _ in cells.values()) == len(by), "a bounds record is not printed"
    assert sum(k == "fill" for k, _, _ in cells.values()) == len(fill), "a fill record is not printed"
    assert not set(gapfill) & set(by), "a gap-fill record duplicates a battery cell"
    assert sum(k == "gapfill" for k, _, _ in cells.values()) == len(gapfill), "a gap-fill record is not printed"
    assert set(FILL_MACRO) == {e for (e, _), (k, _, _) in cells.items() if k == "fill"}, FILL_MACRO

    # marker b: Pass cells that lapse under clustered flips (not corrected, or unresolved at 1e7)
    mark_b = set()
    for (enc, c), (kind, _, rec) in cells.items():
        if kind != "tested":
            continue
        cl = clus[next(k for k, r in recs.items() if r is rec)]["cluster"]
        lapses = (not cl["corrected"]) or cl["unresolved"]
        if verdict(rec) == "Pass" and lapses:
            mark_b.add((enc, c))
        # the marker qualifies a Pass only: a non-Pass cell is never corrected under clustering
        assert verdict(rec) == "Pass" or not cl["corrected"], (enc, c, cl)
    assert all(e in WIDE for e, _ in mark_b) and all(e in WIDE for e in mark_a), (mark_a, mark_b)

    if a.numbers:
        macros_tex = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", Path(a.numbers).read_text()))
        for enc, stem in FILL_MACRO.items():
            rec = cells[(enc, "mmdocir")][2]
            for name, v in ((f"fill{stem}MM", rec["mean_deficit"]),
                            (f"fill{stem}MMBound", rec["ub_adj_exact"])):
                assert macros_tex.get(name) == num(v), (name, macros_tex.get(name), num(v))

    # ---- probe.tex -------------------------------------------------------------------------
    gap = "@{\\hspace{6pt}}"
    lines = [
        f"\\begin{{tabular}}{{@{{}}lc@{{\\hspace{{5pt}}}}rrc{gap}rrc{gap}rrc@{{}}}}",
        "\\toprule",
        f" & Stored & \\multicolumn{{3}}{{c{gap}}}{{ViDoRe}} & \\multicolumn{{3}}{{c{gap}}}{{MMDocIR}}"
        " & \\multicolumn{3}{c@{}}{Slides} \\\\",
        "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(l){9-11}",
        "Encoder & $d$ & Loss & Bound & Verdict & Loss & Bound & Verdict & Loss & Bound & Verdict \\\\",
    ]
    for row in ROWS:
        if isinstance(row, str):
            lines += ["\\midrule", f"\\multicolumn{{11}}{{@{{}}l}}{{\\emph{{{row}}}}} \\\\"]
            continue
        enc = row[0]
        parts = []
        for i, c in enumerate(CORPORA):
            kind, loss, rec = cells[(enc, c)]
            sep = "@{}" if i == len(CORPORA) - 1 else gap
            if kind == "tested":
                b = "$^{b}$" if (enc, c) in mark_b else ""
                parts.append(f"{num(loss)} & {num(rec['ub_adj_exact'])} & {verdict(rec)}{b}")
            elif kind == "fill":
                stem = FILL_MACRO[enc]
                parts.append(f"\\fill{stem}MM{{}} & \\fill{stem}MMBound{{}} & {verdict_fill(rec)}")
            elif kind == "gapfill":
                parts.append(f"{num(loss)} & {num(rec['ub_adj_exact'])} & {verdict_fill(rec)}")
            elif kind == "NT":
                parts.append(f"{num(loss)} & \\multicolumn{{2}}{{c{sep}}}{{\\emph{{not tested}}}}")
            else:
                parts.append(f"\\multicolumn{{3}}{{c{sep}}}{{\\emph{{not run}}}}")
        label = enc + ("$^{a}$" if enc in mark_a else "")
        lines.append(f"{label} & {fmt_int(width[enc])} & " + " & ".join(parts) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    header = [
        "% Regenerated by scripts/r1_gen_probe_verdict_table.py (carries the hand edits of 2026-10-02",
        "% and 2026-10-04: markers a/b, MMDocIR fill cells, stored width, gap-fill cells) from",
        "% runs/r1_cert/probe_three_outcome.json (scripts/r1_probe_bounds.py: p = (hits+1)/(B+1),",
        "% bounds by test inversion, deterministic ties, pre-registered Monte-Carlo rule),",
        "% runs/r1_frontier.csv (ledger), mmdocir_fill.json (values as macros of",
        "% numbers.tex), probe_gapfill.json (literals: ColNomic ViDoRe and MMDocIR, ColSmol",
        "% MMDocIR, ColEmbed-d128 slides), bounds_clustered.json (marker b), int8_renorm_check.json (marker a) and",
        "% head_taxonomy.json (stored width d).",
        "% Loss: mean nDCG@10 deficit under 8x binarization. Bound: one-sided upper confidence bound,",
        "% Bonferroni-adjusted over the 344-test family. Verdict at delta = 0.01: Pass = adjusted bound",
        "% below delta; Nom. = only the 95% bound below delta; ? = neither bound clears delta after",
        "% correction; Fail = adjusted LOWER bound above delta; not tested = ledger aggregate only;",
        "% not run = no ledger row. a = native index not re-normalized (token norm measured, not 1);",
        "% b = Pass that is not corrected or unresolved under clustered flips. Seven cells were tested",
        "% after the family was closed, outside the 344 tests, at the same level (mmdocir_fill.json,",
        "% probe_gapfill.json; unmarked, listed in SUPPLEMENT.md 6.1). The 95% and lower bounds of the",
        "% battery cells are in probe_bounds.tex.",
    ]
    out.mkdir(parents=True, exist_ok=True)
    (out / "probe.tex").write_text(_display("\n".join(header + lines) + "\n"))

    # ---- probe_macros.tex: the ranges the prose quotes, three decimals ------------------------
    macros = ["% Generated by scripts/r1_gen_probe_verdict_table.py -- ranges over the cells probe.tex "
              "prints (battery, gap-fill and NT cells for the loss, battery cells for the adjusted bound), 3 decimals."]
    for group, name in ((NARROW, "Narrow"), (WIDE, "Wide")):
        for c, cname in (("mmdocir", "MM"), ("slides", "Sl"), ("vidore", "Vid")):
            # fill cells stay out: numbers.tex quotes their range separately (\\fillMMLo/Hi)
            loss = [l for (e, cc), (k, l, _) in cells.items()
                    if e in group and cc == c and k in ("tested", "gapfill", "NT")]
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
         "% these three numbers with delta = 0.01. Battery cells only: the bounds of the seven later cells",
         "% are in runs/r1_cert/mmdocir_fill.json and runs/r1_cert/probe_gapfill.json.",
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
    (out / "probe_bounds.tex").write_text(_display("\n".join(b) + "\n"))
    print("\n".join(lines))
    print(f"\nwrote {out / 'probe.tex'}, {out / 'probe_macros.tex'}, {out / 'probe_bounds.tex'}")


if __name__ == "__main__":
    main()
