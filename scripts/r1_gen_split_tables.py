"""Emit the two tables that replace paper/tables/cert.tex, from the battery, not by hand.

  tables/cert_cross.tex  -- cross-corpus certification: ViDoRe 19k / MMDocIR / Slides, every
                            checkpoint; cell rule and conventions identical to cert.tex (the
                            three columns are asserted equal to cert.tex's).
  tables/cert_scale.tex  -- scale certification: the checkpoints run beyond 19k pages, cells
                            restricted to MATCHED recipes, i.e. recipes the battery tested at
                            every size that checkpoint reached. A cell is the largest ratio
                            certified among them, (+k) = further matched recipes certified.

Reuses scripts/r1_gen_cert_table.py (row order, family map, ledger ratios, tie-breaking,
pretty names). Usage: python r1_gen_split_tables.py <root with runs/> <paper/tables dir>
"""
import importlib.util
import json
import pathlib
import sys

S = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("g", S / "r1_gen_cert_table.py")
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)

root = pathlib.Path(sys.argv[1])
out = pathlib.Path(sys.argv[2])

cert = json.load(open(root / "runs" / "r1_cert" / "noninferiority.json", encoding="utf-8"))
meta = cert.pop("_meta")
assert meta["n_perm"] >= 100_000, meta
thr = 0.05 / len(cert)
ratio = g.ratios_from_ledger(str(root / "runs" / "r1_frontier.csv"))
COLS = dict(g.COLS)


def certified(fams, ledger_model):
    by_method = {}
    for k, v in cert.items():
        fam, m = k.split("/", 1)
        if fam in fams and v["certified"] and not m.startswith(g.CONTROLS):
            if m not in by_method or v["p"] < by_method[m]["p"]:
                by_method[m] = v
    return {m: v for m, v in by_method.items() if m in ratio[ledger_model]}


def tested(fams):
    return {k.split("/", 1)[1] for k in cert
            if k.split("/", 1)[0] in fams and not k.split("/", 1)[1].startswith(g.CONTROLS)}


def _rs(r):
    return f"{r:.0f}" if (abs(r - round(r)) < 0.05 or r >= 10) else f"{r:.1f}"


# The cross-corpus table is the widest float in the paper and the corrected-first rule made its
# cells longer. Two composition names carry their component sizes, which the ratio column already
# implies; shortening them here (and nowhere else) buys the width back. The artifact keeps the
# full recipe names.
g.PRETTY = dict(g.PRETTY)
g.PRETTY["pcapq256m64"] = "PCA$\\to$PQ"
g.PRETTY["pcapq64m16"] = "PCA$\\to$PQ"
g.PRETTY["pcapq128m32"] = "PCA$\\to$PQ"


def cell(passed, ledger_model):
    """Foreground the largest MULTIPLICITY-CORRECTED operating point.

    The earlier rule showed the largest ratio that cleared the nominal level and marked it
    with a superscript, so a corrected certificate could sit hidden inside the (+k) count --
    the caption admitted as much. For a paper whose argument is that the evidential standard
    decides the verdict, the corrected maximum has to be the thing the reader sees first.

    Cell grammar:
      pretty  BOLD ratio  (+k)        largest corrected recipe; k = further CORRECTED recipes
      ... (+k; nom R x)               a nominal-only recipe reaches a higher ratio R
      none (nom R x)                  nothing survives correction; best nominal-only is R
      none                            run, nothing certified at any level
    """
    if not passed:
        return "none"
    corr = {m: v for m, v in passed.items() if v["p"] < thr}
    nom = {m: v for m, v in passed.items() if v["p"] >= thr}
    nom_top = max((ratio[ledger_model][m] for m in nom), default=None)

    if not corr:
        return "none" if nom_top is None else f"none\\,{{\\tiny(nom {_rs(nom_top)})}}"

    best_m = max(corr, key=lambda m: (ratio[ledger_model][m], -corr[m]["p"]))
    r = ratio[ledger_model][best_m]
    bits = []
    extra = len(corr) - 1
    if extra:
        bits.append(f"{extra:+d}")
    if nom_top is not None and nom_top > r + 0.05:
        # No "x" after the ratio here: at \tiny it costs width the cross-corpus table does not
        # have, and the caption defines "nom R" as a ratio. The corrected ratio keeps its "x".
        bits.append(f"nom {_rs(nom_top)}")
    tail = f"\\,{{\\tiny({'; '.join(bits)})}}" if bits else ""
    return f"{g.PRETTY.get(best_m, best_m)} \\textbf{{{_rs(r)}}}$\\times${tail}"


def cell_legacy(passed, ledger_model):
    """The pre-2026-09-12 rendering: largest ratio at ANY level, superscript n if nominal-only.

    Retained ONLY so the cross-check against cert.tex still tests what it was written to test --
    that splitting the table changed no VERDICT. Comparing the new rendering against cert.tex
    would compare two presentation rules and fail for the intended reason, which is not a check.
    """
    if not passed:
        return "none"
    best_m, best_v = max(passed.items(), key=lambda mv: (ratio[ledger_model][mv[0]], mv[1]["p"] < thr))
    r = ratio[ledger_model][best_m]
    corrected = best_v["p"] < thr
    rs = _rs(r)
    ratio_txt = f"\\textbf{{{rs}}}$\\times$" if corrected else f"{rs}$\\times$"
    mark = "" if corrected else "\\textsuperscript{n}"
    extra = len(passed) - 1
    tail = f"\\,{{\\tiny({extra:+d})}}" if extra else ""
    return f"{g.PRETTY.get(best_m, best_m)}{mark} {ratio_txt}{tail}"


# ---- cross-corpus table -------------------------------------------------------------------
cross_cols = ["19k", "MMDocIR", "Slides"]
cross_rows = []
legacy = {}
for label, model in g.ROWS:
    cells = []
    for col in cross_cols:
        fams = COLS[col].get(model)
        if fams is None:
            cells.append("--")
            legacy.setdefault(label, {})[col] = "--"
            continue
        cells.append(cell(certified(fams, g.CELL_MODEL.get((col, model), model)),
                          g.CELL_MODEL.get((col, model), model)))
        legacy.setdefault(label, {})[col] = cell_legacy(
            certified(fams, g.CELL_MODEL.get((col, model), model)),
            g.CELL_MODEL.get((col, model), model))
    cross_rows.append((label, cells))

# assert the three columns equal cert.tex's (cert.tex column order: MMDocIR, Slides, 19k, 40k, 150k)
ct = (out / "cert.tex").read_text(encoding="utf-8")
ref = {}
for l in ct.splitlines():
    if l.rstrip().endswith("\\\\") and " & " in l and not l.startswith((" &", "Encoder")):
        c = [x.strip() for x in l.rstrip()[:-2].split(" & ")]
        ref[c[0]] = {"MMDocIR": c[1], "Slides": c[2], "19k": c[3]}
for label, cells in cross_rows:
    for col in cross_cols:
        assert ref[label][col] == legacy[label][col], (label, col, ref[label][col], legacy[label][col])

cross = [
    f"% Generated by r1_gen_split_tables.py from runs/r1_cert/noninferiority.json ({len(cert)} tests, 10^5 perms)",
    "% + runs/r1_frontier.csv. These three columns are the ViDoRe-19k / MMDocIR / Slides columns of",
    "% cert.tex, asserted identical at generation time; the 40k / 150k columns moved to cert_scale.tex.",
    r"\begin{tabular}{@{}llll@{}}",
    r"\toprule",
    r" & ViDoRe & MMDocIR & Slides \\",
    r"Encoder & (19k pages, 2{,}419 q) & (20k pages, 1{,}658 q) & (4k pages, 2{,}406 q) \\",
    r"\midrule",
]
cross += [f"{label} & " + " & ".join(cells) + " \\\\" for label, cells in cross_rows]
cross += [r"\bottomrule", r"\end{tabular}"]
(out / "cert_cross.tex").write_text("\n".join(cross) + "\n", encoding="utf-8")

# ---- scale table (matched recipes only) ---------------------------------------------------
sizes = ["19k", "40k", "150k"]
scale_rows = []
log = []
for label, model in g.ROWS:
    run = [s for s in sizes if model in COLS[s]]
    if len(run) < 2:
        continue
    matched = set.intersection(*(tested(COLS[s][model]) for s in run))
    cells = []
    for s in sizes:
        if s not in run:
            cells.append("--")
            continue
        passed = {m: v for m, v in certified(COLS[s][model], model).items() if m in matched}
        cells.append(cell(passed, model))
    scale_rows.append((label, cells))
    log.append(f"{label:10} sizes={run}  matched={sorted(matched)}")

scale = [
    f"% Generated by r1_gen_split_tables.py from runs/r1_cert/noninferiority.json ({len(cert)} tests) +",
    "% runs/r1_frontier.csv. MATCHED recipes only: a recipe enters a row only if the battery tested it",
    "% at every size that checkpoint reached, so a change along a row is a change of verdict, not of",
    "% recipe set. ColQwen's matched set is {bin}: its EigQ/ResQ certificates exist at 19k only and its",
    "% pool50 certificates at 40k/150k only (pool50 at 19k is in the 92-query sweep, not the battery).",
]
scale += ["% " + l for l in log]
scale += [
    r"\begin{tabular}{@{}llll@{}}",
    r"\toprule",
    r"Encoder & 19k & 40k & 150k \\",
    r"\midrule",
]
scale += [f"{label} & " + " & ".join(cells) + " \\\\" for label, cells in scale_rows]
scale += [r"\bottomrule", r"\end{tabular}"]
(out / "cert_scale.tex").write_text("\n".join(scale) + "\n", encoding="utf-8")

print("\n".join(log))
print(f"wrote {out/'cert_cross.tex'} and {out/'cert_scale.tex'} (family {len(cert)}, thr {thr:.3g})")
print("\n".join(scale[len(scale) - len(scale_rows) - 2: len(scale) - 2]))
