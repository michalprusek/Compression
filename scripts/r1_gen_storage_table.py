"""Emit storage.tex and storage_macros.tex: what each checkpoint's index costs per page, natively
and at its largest corrected certificate, next to the three head-bypassed indexes binarized and
a dense bi-encoder reference.

Why this table exists. Section 5 argues that a trained projection head and post-hoc
quantization are two ways of shrinking the same index. A compression RATIO measures residual
compressibility (how much further an index can be squeezed relative to its own native form);
it says nothing about storage efficiency (the absolute bytes at which a quality is reached).
This table puts both on one line per checkpoint, grouped by whether the checkpoint has a head,
and adds the head-bypassed rows so the reader can compare a learned bottleneck with a sign code
applied after the fact, in bytes and in nDCG@10, on the same 2,419 ViDoRe queries at 19k.

Sources (nothing is computed here that is not already in a shipped file):
  runs/r1_cert/pareto.json                 -- per released checkpoint: native KB/page and nDCG,
                                              every battery recipe with ratio, KB/page, nDCG,
                                              mean deficit and the battery's verdict.
  runs/r1_frontier.csv                     -- the three -pre indexes (full and bin rows) and
                                              the dense bi-encoder row.
  runs/r1_cert/widening_certificates.json  -- the -pre binarization deficits and p-values
                                              (outside the 344-test family, nominal level).
  runs/r1_cert/bounds_clustered.json       -- which corrected certificates lapse when signs are
                                              flipped per source document (the dagger).
  runs/r1_cert/pcabin_certificates.json    -- the three PCA-k -> bin compositions on ColEmbed
                                              (family C, 3 tests, Bonferroni 0.05/3, outside the
                                              344 battery); cross-checked against the ledger's
                                              pcacurve rows in runs/r1_frontier.csv.
  runs/r1_cert/widening_eval_colnomic-multimodal-7b-pre.json
                                           -- the head-bypassed ColNomic row (nDCG, deficit, p).
                                              Its run is not in the ledger, so its two KB cells are
                                              DERIVED (section sign): shipped ColNomic KB/page x
                                              3,584/128, then /8. The rule is asserted to reproduce
                                              the three ledgered head-bypassed sizes exactly.

Cell rule: the largest ratio among CORRECTED certificates (p < 0.05/344). Nominal-only
certificates are excluded here on purpose.

Marks: * = certified outside the 344-test family; dagger = lapses under clustered flips;
double dagger = certified in its own family (p < 0.05/3) but not at 0.05/344; section sign =
derived size (see above).

    python scripts/r1_gen_storage_table.py [--root .] [--out paper_tables]
"""
import argparse
import csv
import json
import pathlib

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=".", help="directory holding runs/")
ap.add_argument("--out", default="paper_tables", help="directory the .tex files are written to")
args = ap.parse_args()
root, out = pathlib.Path(args.root), pathlib.Path(args.out)
cert = root / "runs" / "r1_cert"

pareto = json.load(open(cert / "pareto.json", encoding="utf-8"))
widen = json.load(open(cert / "widening_certificates.json", encoding="utf-8"))["cells"]
assert pareto["_meta"]["battery_cells"] == 344, pareto["_meta"]

# bin+h (ledger methods ss8/ss16/ss32): the h leading eigen-coordinates kept at int8, the rest
# binarized.
PRETTY = {"bin": "bin", "eq1": "EigQ-1", "eq2": "EigQ-2", "eq3": "EigQ-3", "ss8": "bin+8",
          "ss16": "bin+16", "ss32": "bin+32", "resq1": "ResQ-1", "resq2": "ResQ-2",
          "pool50": "pool50", "pool33": "pool33", "pool25": "pool25",
          "stack-pool50-pca256-m64": "stack", "pcapq256m64": "PCA-256$\\to$PQ64"}

def _display(text: str) -> str:
    """Printed name of nemotron-colembed-v2-4b. Data files and cell keys keep the label "4b-v2"."""
    import re
    return re.sub(r"(?<![\w/-])4b-v2(?![\w])", "ColEmbed-4B", text)


WIDE = ["ColEmbed", "NemoRet", "4b-v2"]
NARROW = ["Tomoro-8B", "Tomoro-4B", "ColNomic", "ColNomic-3B", "ColQwen", "ColPali",
          "ColModernVBERT", "ColSmol"]
# Battery key prefix of each checkpoint's ViDoRe 19k cells (runs/r1_cert/noninferiority.json).
BATTERY_PREFIX = {"ColEmbed": "ce-19k", "NemoRet": "nr-19k", "4b-v2": "c4b-19k",
                  "Tomoro-8B": "ts8-19k", "Tomoro-4B": "ts4-19k", "ColNomic": "wide19k",
                  "ColNomic-3B": "cn3b-19k", "ColQwen": "cq-19k", "ColPali": "colpali19k",
                  "ColModernVBERT": "cmvb-19k", "ColSmol": "cs-19k"}
# (-pre ledger label, paper label, backbone width read by the head)
BYPASSED = [("colpali-v1.3-pre", "ColPali", 2048), ("colmodernvbert-pre", "ColModernVBERT", 768),
            ("colsmol-500m-pre", "ColSmol", 960)]
# The head-bypassed row whose run is not in the ledger: (paper label, backbone width, eval file).
# Its KB cells are derived from the shipped checkpoint's bytes (section sign).
BYPASSED_DERIVED = [("ColNomic", 3584, "widening_eval_colnomic-multimodal-7b-pre.json")]
# PCA-k -> bin compositions on ColEmbed (pcabin_certificates.json keys), in printed order.
PCABIN = [("bin-pca1641", 1641), ("bin-pca1024", 1024), ("bin-pca512", 512)]
PCABIN_MODEL = "nemotron-colembed-v2-8b"
# The dense reference: one 4,096-d fp16 vector per page, scored on the same 2,419 queries.
DENSE = ("qwen3-vl-embedding-8b", "wide19k", "Qwen3-VL-Emb.\\ 8B", 4096)

# The dagger marks a printed certificate that holds with one sign per query but not with one
# sign per source document. It is read from bounds_clustered.json (scripts/r1_cert_bounds.py).
# If that file is absent, the list below is used: it is that script's `summary.cluster.lost`
# restricted to the cells this table prints, and the header says which source was used.
CLUSTER_LAPSED_FALLBACK = {"cmvb-19k/eq3"}
clu_path = cert / "bounds_clustered.json"
if clu_path.exists():
    clu_cells = json.load(open(clu_path, encoding="utf-8"))["cells"]

    def lapses(cell):
        c = clu_cells[cell]
        assert c["iid"]["corrected"], cell  # the table only prints corrected certificates
        return not c["cluster"]["corrected"]
    dagger_source = "runs/r1_cert/bounds_clustered.json"
else:
    def lapses(cell):
        return cell in CLUSTER_LAPSED_FALLBACK
    dagger_source = "the list in the generator (bounds_clustered.json was not found)"

uncompressed_all = pareto["uncompressed"]
native = {u["encoder"]: u for u in uncompressed_all}
by_enc = {}
for r in pareto["recipes"]:
    by_enc.setdefault(r["encoder"], []).append(r)


def fmt_kb(kb):
    return f"{kb:,.0f}".replace(",", "{,}")


def fmt_ratio(r):
    return f"{r:.0f}" if abs(r - round(r)) < 0.05 else f"{r:.1f}"


def fmt_signed(x):
    s = f"{abs(x):.3f}"
    return f"$-{s}$" if x < -0.0005 else s


def best_corrected(enc):
    cert_rows = [r for r in by_enc[enc] if r["certified"]]
    assert cert_rows, enc
    # largest ratio; ties (same bytes) broken by the smaller p, then the smaller deficit
    return max(cert_rows, key=lambda r: (round(r["ratio"], 2), -r["p"], -r["deficit"]))


def row(enc, d, native_kb, native_ndcg, recipe, ratio, final_kb, ndcg, deficit, mark="",
        kb_mark=""):
    return (f"{enc} & {fmt_kb(d)} & {fmt_kb(native_kb)}{kb_mark} & {native_ndcg:.3f} & "
            f"{recipe}{mark} & {fmt_ratio(ratio)} & {fmt_kb(final_kb)}{kb_mark} & {ndcg:.3f} & "
            f"{fmt_signed(deficit)} \\\\")


lines = ["\\begin{tabular}{@{}lrrrlrrrr@{}}", "\\toprule",
         "& & \\multicolumn{2}{c}{Native} & \\multicolumn{4}{c}{Certified} & \\\\",
         "\\cmidrule(lr){3-4}\\cmidrule(lr){5-8}",
         "Encoder & $d$ & KB/page & nDCG@10 & recipe & ratio & KB/page & nDCG@10 & Loss \\\\",
         "\\midrule"]

best, daggered = {}, []
for group, encs in (("Head-less: the backbone hidden state is the stored vector", WIDE),
                    ("Projected: a head narrows it to 320 or 128 dimensions", NARROW)):
    lines.append(f"\\multicolumn{{9}}{{@{{}}l}}{{\\emph{{{group}}}}} \\\\")
    for enc in encs:
        u, b = native[enc], best_corrected(enc)
        assert abs(b["full_kb"] - u["kb_page"]) < 1e-6, (enc, b["full_kb"], u["kb_page"])
        best[enc] = b
        # the deficit is the paired per-query mean, which equals the difference of the two
        # printed nDCG@10 values; assert that so the columns cannot drift apart.
        assert abs((u["ndcg"] - b["ndcg"]) - b["deficit"]) < 5e-4, (enc, u["ndcg"], b["ndcg"])
        cell = f"{BATTERY_PREFIX[enc]}/{b['method']}"
        mark = ""
        if lapses(cell):
            mark = "$^\\dagger$"
            daggered.append(cell)
        lines.append(row(enc, u["d"], u["kb_page"], u["ndcg"], PRETTY[b["method"]], b["ratio"],
                         b["kb_page"], b["ndcg"], b["deficit"], mark=mark))

# Ledger rows at seed s0, untagged, point "all"; the pcacurve rows kept separately.
led, pcacurve = {}, {}
for r in csv.DictReader(open(root / "runs" / "r1_frontier.csv", encoding="utf-8")):
    if r["seed"] == "s0" and r["dataset"] == "vidore_v3":
        if not r["tag_suffix"]:
            led[(r["model"], r["point"], r["method"])] = r
        elif r["tag_suffix"] == "pcacurve":
            pcacurve[(r["model"], r["point"], r["method"])] = r

# PCA-k then binarized on ColEmbed: family C of PREREGISTRATION_paired_and_pcabin.md, three
# tests at Bonferroni 0.05/3, outside the 344 battery (hence *). The double dagger marks a row
# certified at 0.05/3 but not at 0.05/344.
pcabin = json.load(open(cert / "pcabin_certificates.json", encoding="utf-8"))
pmeta = pcabin["_meta"]
FAMILY_C = 3
assert pmeta["family"].startswith(f"C, {FAMILY_C} tests") and "0.05/3" in pmeta["family"], pmeta
assert len(PCABIN) == FAMILY_C and all(key == f"bin-pca{k}" for key, k in PCABIN), PCABIN
assert set(PCABIN_KEYS := [key for key, _ in PCABIN]) == set(pcabin) - {"_meta"}, list(pcabin)
# the basis was fitted once, at the largest k (90% of the energy outside the leading direction)
assert pmeta["pca_fit"].endswith(f"-k{max(k for _, k in PCABIN)}"), pmeta["pca_fit"]
ce = native["ColEmbed"]
# the family's reference is the same native ColEmbed index the battery uses
# (the meta stores whole bytes, pareto.json the unrounded mean, hence the relative tolerance)
assert abs(pmeta["reference_bytes_page"] / 1024 / ce["kb_page"] - 1) < 1e-6, (pmeta, ce)
assert abs(pmeta["reference_ndcg10"] - ce["ndcg"]) < 1e-9, (pmeta, ce)
lines.append("\\midrule")
lines.append(f"\\multicolumn{{9}}{{@{{}}l}}{{\\emph{{Head-less, PCA then binarized: ColEmbed, its "
             f"own family of {['zero', 'one', 'two', 'three'][FAMILY_C]} tests}}}} \\\\")
ddaggered = []
for key, k in PCABIN:
    c = pcabin[key]
    assert c["n"] == 2419 and c["certified_corrected"], (key, c)
    assert c["p"] < 0.05 / FAMILY_C, (key, c["p"])
    assert abs(c["ratio"] - pmeta["reference_bytes_page"] / c["bytes_page"]) < 1e-6, key
    assert abs(c["kb_page"] - c["bytes_page"] / 1024) < 1e-9, key
    # the deficit is paired per query; it equals the difference of the two nDCG@10 values
    assert abs((pmeta["reference_ndcg10"] - c["ndcg10"]) - c["mean_deficit"]) < 5e-4, key
    # the ledger's pcacurve row holds the same bytes and, to printed precision, the same score
    lr = pcacurve[(PCABIN_MODEL, "all", key)]
    assert lr["fit_tag"] == pmeta["pca_fit"], (key, lr["fit_tag"])
    assert abs(float(lr["bytes_page"]) - c["bytes_page"]) < 1e-6, key
    assert abs(float(lr["ndcg10"]) - c["ndcg10"]) < 5e-4, key
    mark = "*"
    if c["p"] >= 0.05 / pareto["_meta"]["battery_cells"]:
        mark += "$^\\ddagger$"
        ddaggered.append(f"{key} (p = {c['p']:.3f})")
    lines.append(row(f"ColEmbed, $k{{=}}{fmt_kb(k)}$", ce["d"], ce["kb_page"], ce["ndcg"],
                     "PCA$\\to$bin", c["ratio"], c["kb_page"], c["ndcg10"], c["mean_deficit"],
                     mark=mark))

lines.append("\\midrule")
lines.append("\\multicolumn{9}{@{}l}{\\emph{Head bypassed: the hidden state the head reads, "
             "binarized (outside the test family)}} \\\\")
# The derived head-bypassed rows first. Their KB cells follow the rule shipped KB x d_pre/d,
# which the loop below asserts on each ledgered head-bypassed pair.
derived_rule_checked = []
for enc, d, fname in BYPASSED_DERIVED:
    ev = json.load(open(cert / fname, encoding="utf-8"))
    b = ev["cells"]["bin"]
    assert b["n"] == 2419 and b["p"] < 0.05, (enc, b)
    assert abs((ev["full_ndcg"] - b["ndcg"]) - b["mean_deficit"]) < 5e-4, enc
    u = native[enc]
    # the parent recorded in the eval file is the shipped checkpoint the table prints natively
    assert abs(ev["parent"]["full_ndcg"] - u["ndcg"]) < 5e-4, (enc, ev["parent"], u)
    # the backbone width is the measured one of the -pre cache (usable_width.json, d_nominal)
    pre_label = fname.removeprefix("widening_eval_").removesuffix(".json")
    uw = json.load(open(cert / "usable_width.json", encoding="utf-8"))[pre_label]
    assert uw["d_nominal"] == d, (enc, uw["d_nominal"], d)
    full_kb = u["kb_page"] * d / u["d"]
    lines.append(row(enc, d, full_kb, ev["full_ndcg"], "bin", 8.0, full_kb / 8, b["ndcg"],
                     b["mean_deficit"], mark="*", kb_mark="$^\\S$"))
for label, enc, d in BYPASSED:
    full, binr = led[(label, "all", "full")], led[(label, "all", "bin")]
    w = widen[label]
    assert w["encoder"] == enc and w["n"] == 2419, w
    full_b, bin_b = float(full["bytes_page"]), float(binr["bytes_page"])
    assert abs(full_b / bin_b - 8.0) < 1e-6, (label, full_b / bin_b)
    # the derivation rule of the section-sign row, checked where the ledger has the bytes
    u = native[enc]
    assert abs(full_b / 1024 - u["kb_page"] * d / u["d"]) < 1e-6 * full_b, (label, full_b)
    derived_rule_checked.append(enc)
    # The ledger rows were scored before the deterministic tie-break (score desc, doc_id asc)
    # and widening_certificates.json after it, so the two deficits agree to the printed
    # precision, not exactly (largest gap 1.2e-4, on colpali-v1.3-pre). Half a unit of the
    # third decimal is the tolerance the other deficit assertion in this script uses.
    assert abs(float(full["ndcg10"]) - float(binr["ndcg10"]) - w["deficit"]) < 5e-4, label
    lines.append(row(enc, d, full_b / 1024, float(full["ndcg10"]), "bin", full_b / bin_b,
                     bin_b / 1024, float(binr["ndcg10"]), w["deficit"], mark="*"))

assert derived_rule_checked, "the derived-size rule was never checked against the ledger"

# The dense reference row. It has no compressed form, so the five Certified columns are dashes.
dmodel, dpoint, dname, dwidth = DENSE
dense = led[(dmodel, dpoint, "dense")]
dense_b, dense_ndcg = float(dense["bytes_page"]), float(dense["ndcg10"])
assert dense_b == 2 * dwidth, dense_b  # one fp16 vector
lines.append("\\midrule")
lines.append(f"\\multicolumn{{9}}{{@{{}}l}}{{\\emph{{Reference: dense bi-encoder, one "
             f"{fmt_kb(dwidth)}-d fp16 vector per page ({dwidth / 1024:.0f}\\,KB at int8)}}}} \\\\")
lines.append(f"{dname} & {fmt_kb(dwidth)} & {fmt_kb(dense_b / 1024)} & {dense_ndcg:.3f} & "
             "-- & -- & -- & -- & -- \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]

header = ("% Generated by scripts/r1_gen_storage_table.py from runs/r1_cert/pareto.json (native\n"
          "% size, every battery recipe's bytes, nDCG@10 and verdict), runs/r1_frontier.csv (the\n"
          "% ledgered head-bypassed indexes and the dense bi-encoder row) and\n"
          "% runs/r1_cert/widening_certificates.json (the head-bypassed deficits and p). Cell = the\n"
          "% largest ratio certified UNDER CORRECTION (p < 0.05/344) on ViDoRe at 19k (2,419\n"
          "% queries); nominal-only certificates are not shown. bin* = outside the 344-test family.\n"
          "% Dagger = the certificate lapses under per-document clustered sign flips; read from\n"
          f"% {dagger_source}: {', '.join(daggered) if daggered else 'none'}.\n"
          "% PCA-k -> bin rows: runs/r1_cert/pcabin_certificates.json (family C, 3 tests,\n"
          "% Bonferroni 0.05/3, outside the 344), bytes and nDCG cross-checked against the\n"
          "% pcacurve rows of runs/r1_frontier.csv. Double dagger = certified at 0.05/3 but not at\n"
          f"% 0.05/344: {', '.join(ddaggered) if ddaggered else 'none'}.\n"
          "% Head-bypassed ColNomic: runs/r1_cert/widening_eval_colnomic-multimodal-7b-pre.json.\n"
          "% Its run is not in the ledger, so its KB cells (section sign) are DERIVED as shipped\n"
          "% ColNomic KB/page x 3,584/128, then /8; the same rule reproduces the ledgered sizes of\n"
          f"% the other head-bypassed rows exactly ({', '.join(derived_rule_checked)}).\n")
out.mkdir(parents=True, exist_ok=True)
(out / "storage.tex").write_text(_display(header + "\n".join(lines) + "\n"), encoding="utf-8")
print("\n".join(lines))
print(f"\nwrote {out / 'storage.tex'}")

# The few ranges the prose quotes from this table, as macros, so they cannot drift from it.
wide_final = sorted(best[e]["kb_page"] for e in WIDE)
narrow_final = sorted(best[e]["kb_page"] for e in NARROW)
narrow_ratio = sorted(best[e]["ratio"] for e in NARROW)
macros = ["% Generated by scripts/r1_gen_storage_table.py alongside storage.tex; ranges over",
          "% that table's rows (largest corrected certificate per checkpoint, ViDoRe 19k).",
          f"\\newcommand{{\\storWideFinalLo}}{{{fmt_kb(wide_final[0])}}}",
          f"\\newcommand{{\\storWideFinalHi}}{{{fmt_kb(wide_final[-1])}}}",
          f"\\newcommand{{\\storNarrowFinalLo}}{{{fmt_kb(narrow_final[0])}}}",
          f"\\newcommand{{\\storNarrowFinalHi}}{{{fmt_kb(narrow_final[-1])}}}",
          f"\\newcommand{{\\storNarrowRatioLo}}{{{fmt_ratio(narrow_ratio[0])}}}",
          f"\\newcommand{{\\storNarrowRatioHi}}{{{fmt_ratio(narrow_ratio[-1])}}}",
          "% The two frontier points Section 5 names: the best-scoring certified index in the",
          "% table, and the certified index that dominates the other two head-less ones.",
          f"\\newcommand{{\\storCeBinKB}}{{{fmt_kb(best['ColEmbed']['kb_page'])}}}",
          f"\\newcommand{{\\storTsEightKB}}{{{fmt_kb(best['Tomoro-8B']['kb_page'])}}}"]

# Assert the two dominance claims Section 5 makes about the frontier.
ce, ts = best["ColEmbed"], best["Tomoro-8B"]
assert ce["method"] == "bin" and ts["method"] == "ss8", (ce["method"], ts["method"])
assert all(ce["ndcg"] >= best[e]["ndcg"] for e in WIDE + NARROW), "ColEmbed is not the best-scoring"
for e in ("NemoRet", "4b-v2"):
    assert ts["kb_page"] < best[e]["kb_page"] and ts["ndcg"] > best[e]["ndcg"], e
cn = native["ColNomic"]
assert ts["kb_page"] < cn["kb_page"] and ts["ndcg"] > cn["ndcg"], "Tomoro-8B vs ColNomic uncompressed"
(out / "storage_macros.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")
print("\n".join(macros))

# Section 5 says ColEmbed is the most accurate encoder measured, which is why its certificate
# sits on the frontier; assert it against the uncompressed column rather than trusting prose.
assert all(native["ColEmbed"]["ndcg"] >= u["ndcg"] for u in uncompressed_all), "ColEmbed not top"
