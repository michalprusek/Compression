"""Emit spectrum_short.tex (Table 1 of the paper), spectrum.tex (the same table plus the five
intervention rows) and spectrum_full.tex (the wide form in the appendix).

Both tables are assembled from shipped files; nothing is measured here.

  d, head fan-in, checkpoint   runs/r1_cert/head_taxonomy.json (scripts/r1_head_taxonomy.py reads
                               them off the published weights). Head reduction = fan-in / d;
                               1x means the checkpoint stores its backbone's hidden state.
  8x bin deficit               ViDoRe 19k, 2,419 queries: runs/r1_cert/probe_three_outcome.json
                               (mean_deficit of the battery cell probe.tex prints). ColNomic's
                               ViDoRe cell is not in the battery; its value is the cell tested
                               after the family was closed, runs/r1_cert/probe_gapfill.json
                               (SUPPLEMENT.md 6.1). Head-bypassed rows:
                               runs/r1_cert/widening_certificates.json, and for ColNomic
                               runs/r1_cert/widening_eval_colnomic-multimodal-7b-pre.json.
  native KB/page               runs/r1_cert/pareto.json (`uncompressed`); head-bypassed rows from
                               the `-pre` full rows of runs/r1_frontier.csv (ColNomic's
                               head-bypassed run is not in the ledger: it keeps the shipped
                               checkpoint's patches).
  patches per page             native bytes per page / d: the native index is int8, one byte
                               per dimension. The prefix-truncated row keeps ColEmbed's patches;
                               its KB/page is ColEmbed's scaled by 128/4096.
  usable width (full table)    runs/r1_cert/usable_width.json (int8, 200 ViDoRe pages, seed 0)
                               where the checkpoint has an entry, else the same quantity from
                               runs/r1_cert/spectrum.json (`no_top1`: k90 / d_nominal on
                               vidore_v3). The prefix row reads usable_width.json's `-f128` slice.

Backbone family, parameter count, citation key and license are descriptive labels of the
public checkpoints, kept in the row list below. The older generator scripts/r1_gen_doseresp.py
writes a different table (the truncation ladder) and is not involved.

spectrum_short.tex is spectrum.tex without the rows below the \\midrule (ColEmbed-d128 and the
head-bypassed states), cut 2026-10-03; their losses live in Sec. 4 and tab:storage. Only
spectrum_short.tex and spectrum_full.tex are typeset in the paper. The paper's
hand-written % comments are not regenerated: compare non-comment lines only, e.g.

    diff <(grep -v '^%' paper_tables/spectrum_short.tex) <(grep -v '^%' tables_final/spectrum_short.tex)

    python scripts/r1_gen_spectrum_table.py [--root .] [--out paper_tables]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r1_gen_probe_verdict_table import ledger_loss, load_bounds, load_ledger  # noqa: E402

# (taxonomy key, display name, size, cite key, ledger model, license); spectrum_full.tex order.
ENCODERS = [
    ("ColEmbed", "ColEmbed", "8B", "colembed2026", "nemotron-colembed-v2-8b", "CC-BY-NC"),
    ("NemoRet", "NemoRet", "4B", "nemoretriever2025", "nemoret-colembed-3b-v1", "NVIDIA NC"),
    ("4b-v2", "4b-v2", "4B", "colembed2026", "nemotron-colembed-v2-4b", "CC-BY-NC"),
    ("Tomoro-8B", "Tomoro-8B", "8B", "tomoro2026", "tomoro-colqwen3-8b", "Apache-2.0"),
    ("Tomoro-4B", "Tomoro-4B", "4B", "tomoro2026", "tomoro-colqwen3-4b", "Apache-2.0"),
    ("ColNomic", "ColNomic", "7B", "colnomic2025", "colnomic-multimodal-7b", "Apache-2.0"),
    ("ColNomic-3B", "ColNomic-3B", "3B", "colnomic2025", "colnomic-multimodal-3b", "Apache-2.0"),
    ("ColQwen", "ColQwen", "3B", "colqwen25modelcard", "colqwen25-3b", "non-comm."),
    ("ColPali", "ColPali", "3B", "faysse2025colpali", "colpali-v1.3", "Gemma"),
    ("ColModernVBERT", "ColModernVBERT", "250M", "modernvbert2025", "colmodernvbert", "MIT"),
    ("ColSmol", "ColSmol", "500M", "colsmol2025", "colsmol-500m", "MIT"),
]
# spectrum.tex groups the rows by backbone family: (family cell, [taxonomy keys]).
FAMILIES = [
    ("Llama-3.2~\\cite{grattafiori2024llama3}", ["NemoRet"]),
    ("Qwen3-VL~\\cite{qwen3vl2025}", ["ColEmbed", "4b-v2", "Tomoro-8B", "Tomoro-4B"]),
    ("Qwen2.5-VL~\\cite{qwen25vl}", ["ColNomic", "ColNomic-3B", "ColQwen"]),
    ("PaliGemma~\\cite{beyer2024paligemma}", ["ColPali"]),
    ("ModernVBERT", ["ColModernVBERT"]),
    ("SmolLM2~\\cite{allal2025smollm2}", ["ColSmol"]),
]
SHORT_NAME = {"ColPali": "ColPali v1.3"}  # spectrum.tex names the release in the cell
# Organisation prefixes the full table drops from the checkpoint string.
DROP_ORG = ("nvidia/", "nomic-ai/")
# Battery cell prefix on ViDoRe 19k; None = not in the battery (probe_gapfill.json).
BATTERY = {"ColEmbed": "ce-19k", "NemoRet": "nr-19k", "4b-v2": "c4b-19k", "Tomoro-8B": "ts8-19k",
           "Tomoro-4B": "ts4-19k", "ColNomic": None, "ColNomic-3B": "cn3b-19k",
           "ColQwen": "cq-19k", "ColPali": "colpali19k", "ColModernVBERT": "cmvb-19k",
           "ColSmol": "cs-19k"}
PREFIX = ("nemotron-colembed-v2-8b-d128", "d128-19k", "nemotron-colembed-v2-8b-f128", 128)
# Head-bypassed states, widest first: (display name, -pre ledger label, parent taxonomy key).
BYPASSED = [("ColNomic", "colnomic-multimodal-7b-pre", "ColNomic"),
            ("ColPali", "colpali-v1.3-pre", "ColPali"), ("ColSmol", "colsmol-500m-pre", "ColSmol"),
            ("ColModernVBERT", "colmodernvbert-pre", "ColModernVBERT")]


def _display(text: str) -> str:
    """Printed name of nemotron-colembed-v2-4b. Data files and cell keys keep the label "4b-v2"."""
    import re
    return re.sub(r"(?<![\w/-])4b-v2(?![\w])", "ColEmbed-4B", text)


def thousands(x):
    return f"{x:,.0f}".replace(",", "{,}")


def signed(x):
    s = f"{abs(x):.3f}"
    return f"$-{s}$" if x < -0.0005 else s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="directory holding runs/")
    ap.add_argument("--out", default="paper_tables", help="directory the .tex files are written to")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    cert = root / "runs" / "r1_cert"
    tax = json.loads((cert / "head_taxonomy.json").read_text())
    pareto = {u["encoder"]: u for u in json.loads((cert / "pareto.json").read_text())["uncompressed"]}
    probe, _ = load_bounds(cert / "probe_three_outcome.json")
    widen = json.loads((cert / "widening_certificates.json").read_text())["cells"]
    usable_js = json.loads((cert / "usable_width.json").read_text())
    spectrum_js = json.loads((cert / "spectrum.json").read_text())
    led = load_ledger(root)
    gapfill = json.loads((cert / "probe_gapfill.json").read_text())

    def usable(label):
        if label in usable_js:
            return usable_js[label]["usable_width_pct"]
        s = spectrum_js[f"{label}/vidore_v3"]["no_top1"]
        return 100.0 * s["k90"] / s["d_nominal"]

    info = {}
    for key, name, size, cite, model, lic in ENCODERS:
        t, u = tax[key], pareto[key]
        assert t["d"] == u["d"], key
        # no head <=> the stored width is the backbone's
        assert t["has_projection"] == (t["backbone_hidden"] != t["d"]), key
        if BATTERY[key]:
            deficit = probe[f"{BATTERY[key]}/bin"]["mean_deficit"]
        else:
            g = gapfill[f"{model}/vidore_v3"]
            assert g["name"] == name and g["n"] == 2419, g
            # the tested per-query mean and the ledger aggregate agree to the printed precision
            assert abs(g["mean_deficit"] - ledger_loss(led, model, "vidore_v3", "all")[1]) < 5e-4, key
            deficit = g["mean_deficit"]
        info[key] = {"name": name, "size": size, "cite": cite, "license": lic, "d": t["d"],
                     "fan_in": t["backbone_hidden"], "repo": t["repo"],
                     "reduction": f"${t['backbone_hidden'] / t['d']:g}\\times$",
                     "stored": "projection" if t["has_projection"] else "backbone",
                     "kb": u["kb_page"], "patches": u["kb_page"] * 1024 / t["d"],
                     "deficit": signed(deficit), "usable": usable(model)}

    p_model, p_cell, p_usable, p_d = PREFIX
    p_kb = float(led[(p_model, "vidore_v3", "all", "full")]["bytes_page"]) / 1024
    ce = info["ColEmbed"]
    # prefix truncation keeps the patches and narrows the token: bytes scale by d
    assert abs(p_kb - ce["kb"] * p_d / ce["d"]) < 1e-6, p_kb
    battery = json.loads((cert / "noninferiority.json").read_text())
    p_deficit = battery[f"{p_cell}/bin"]["mean_deficit"]

    # ---- spectrum.tex ------------------------------------------------------------------------
    s = ["\\begin{tabular}{@{}llrrrrr@{}}", "\\toprule",
         " & & & B/token & Head & $8\\times$ bin & Patches \\\\",
         "Backbone & Encoder & Params & ($d$) & reduction & loss & per page \\\\", "\\midrule"]
    for fi, (family, keys) in enumerate(FAMILIES):
        if fi:
            s.append("\\cmidrule{1-7}")
        for i, key in enumerate(keys):
            r = info[key]
            first = (family if len(keys) == 1 else f"\\multirow{{{len(keys)}}}{{*}}{{{family}}}") if i == 0 else ""
            cite = f"~\\cite{{{r['cite']}}}"
            s.append(f"{first} & {SHORT_NAME.get(key, r['name'])}{cite} & {r['size']} & "
                     f"{thousands(r['d'])} & {r['reduction']} & {r['deficit']} & "
                     f"{thousands(r['patches'])} \\\\")
    short = s + ["\\bottomrule", "\\end{tabular}"]
    s.append("\\midrule")
    s.append(f"\\multicolumn{{3}}{{@{{}}l}}{{\\emph{{ColEmbed-d{p_d} (first {p_d} coordinates)}}}} & "
             f"{p_d} & -- & {signed(p_deficit)} & {thousands(ce['patches'])} \\\\")
    for name, label, parent in BYPASSED:
        d = info[parent]["fan_in"]
        if label in widen:
            deficit = widen[label]["deficit"]
            patches = float(led[(label, "vidore_v3", "all", "full")]["bytes_page"]) / d
        else:
            # not in the ledger: the eval file has the deficit; bypassing the head leaves the
            # patches of the shipped checkpoint
            deficit = json.loads((cert / f"widening_eval_{label}.json").read_text())["cells"]["bin"]["mean_deficit"]
            patches = info[parent]["patches"]
        s.append(f"\\multicolumn{{3}}{{@{{}}l}}{{\\emph{{{name}, head bypassed}}}} & {thousands(d)} & "
                 f"bypassed & {signed(deficit)} & {thousands(patches)} \\\\")
    s += ["\\bottomrule", "\\end{tabular}"]
    h = ["% Generated by scripts/r1_gen_spectrum_table.py. B/token (d) and head reduction (fan-in / d):",
         "% runs/r1_cert/head_taxonomy.json. 8x bin deficit (ViDoRe 19k, 2,419 queries):",
         "% runs/r1_cert/probe_three_outcome.json; ColNomic's is the cell tested outside the family,",
         "% runs/r1_cert/probe_gapfill.json; the prefix row is the battery cell",
         "% d128-19k/bin; head-bypassed rows are runs/r1_cert/widening_certificates.json (ColNomic:",
         "% widening_eval_colnomic-multimodal-7b-pre.json). Patches per page = native int8 bytes per",
         "% page / d (runs/r1_cert/pareto.json; -pre rows of runs/r1_frontier.csv for the head-bypassed",
         "% states, the shipped checkpoint's for ColNomic). Not typeset in the paper."]
    out.mkdir(parents=True, exist_ok=True)
    (out / "spectrum.tex").write_text(_display("\n".join(h + s) + "\n"))
    hs = h[:3] + ["% runs/r1_cert/probe_gapfill.json. Patches per page = native int8",
                  "% bytes per page / d (runs/r1_cert/pareto.json). Short form of spectrum.tex: the five",
                  "% intervention rows (ColEmbed-d128, four head-bypassed) are cut; their losses are in",
                  "% Sec. 4 and tab:storage."]
    (out / "spectrum_short.tex").write_text(_display("\n".join(hs + short) + "\n"))

    # ---- spectrum_full.tex -------------------------------------------------------------------
    f = ["\\begin{tabular}{@{}lllr@{\\hspace{5pt}}rrrrl@{}}", "\\toprule",
         " & & Stored & Fan- & & KB/ & & Usable & \\\\",
         "Encoder & Checkpoint & repr. & in & $d$ & page & Red. & width & License \\\\", "\\midrule"]
    for key, *_ in ENCODERS:
        r = info[key]
        repo = r["repo"]
        for org in DROP_ORG:
            repo = repo[len(org):] if repo.startswith(org) else repo
        f.append(f"{r['name']} ({r['size']}) & {{\\tiny\\texttt{{{repo}}}}} & {r['stored']} & "
                 f"{thousands(r['fan_in'])} & {thousands(r['d'])} & {thousands(r['kb'])} & "
                 f"{r['reduction']} & {r['usable']:.1f}\\% & {r['license']} \\\\")
    f.append("\\midrule")
    f.append(f"\\multicolumn{{2}}{{@{{}}l}}{{\\emph{{ColEmbed prefix-truncated}} (d{p_d})}} & prefix & "
             f"{thousands(ce['d'])} & {p_d} & {thousands(p_kb)} & -- & {usable(p_usable):.1f}\\% & \\\\")
    f += ["\\bottomrule", "\\end{tabular}"]
    hf = ["% Generated by scripts/r1_gen_spectrum_table.py: the wide form of spectrum.tex. Checkpoint,",
          "% fan-in and d: runs/r1_cert/head_taxonomy.json. KB/page: runs/r1_cert/pareto.json (native",
          "% int8 index, ViDoRe 19k); the prefix row is the ledger's d128 row, ColEmbed's scaled by",
          "% 128/4096. Red. = fan-in / d. Usable width: runs/r1_cert/usable_width.json, or",
          "% runs/r1_cert/spectrum.json (no_top1 k90 / d) for ColEmbed, ColNomic, ColQwen and ColPali."]
    (out / "spectrum_full.tex").write_text(_display("\n".join(hf + f) + "\n"))
    print("\n".join(s + [""] + f))
    print(f"\nwrote {out / 'spectrum_short.tex'}, {out / 'spectrum.tex'} and {out / 'spectrum_full.tex'}")


if __name__ == "__main__":
    main()
