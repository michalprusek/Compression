"""Emit paper/tables/cert.tex from the certification battery, not by hand.

Every cell is the largest ratio the battery certifies for that (encoder, test set), with the
ratio read from the ledger's bytes_page so it cannot drift from the measurement. A cell is
marked with a superscript n when it clears alpha = 0.05 but not the Bonferroni threshold
0.05/|family|, so a reader can tell corrected from nominal without opening the artifact --
which was impossible while three of these cells came from the ledger's boolean column and
carried no p-value at all.

Controls (rq-b, sba) are excluded: they exist to attribute the mechanism, not to be shipped.
"""
import csv, json
from collections import defaultdict
from pathlib import Path

CN, CE = "colnomic-multimodal-7b", "nemotron-colembed-v2-8b"
CQ, CP = "colqwen25-3b", "colpali-v1.3"
D128 = "nemotron-colembed-v2-8b-d128"
CS = "colsmol-500m"   # C24, fourth narrow family; ViDoRe 19k + slides only (see its RULE file)
TS8, TS4 = "tomoro-colqwen3-8b", "tomoro-colqwen3-4b"   # C27, 320-d heads on the Qwen3-VL backbones
CN3B = "colnomic-multimodal-3b"   # C33, ColNomic 7B's size sibling
NR = "nemoret-colembed-3b-v1"
C4B, CMVB = "nemotron-colembed-v2-4b", "colmodernvbert"
# ColEmbed's slides index was embedded under the -sdpa config (its published flash-attention
# environment no longer exists). The ROW is still ColEmbed -- same weights -- but the ledger
# rows carrying its slides ratios live under the -sdpa name, so that one cell looks them up
# under that name. Nothing else about the checkpoint changes.
CES = "nemotron-colembed-v2-8b-sdpa"
CELL_MODEL = {("Slides", "nemotron-colembed-v2-8b"): CES}

# (row label, model) x (column label, battery-family prefixes).
#
# Two things are combined here and both are load-bearing. ROW ORDER puts the wide checkpoints
# first, then the narrow ones, then the truncation control: the table's job is to show the two
# regimes, so a reader should not have to reconstruct them. And a cell may be tested by MORE
# THAN ONE battery family -- the pooling ladders (pool-*) run on the same encoder and test set
# as the main families -- so each entry is a tuple and the (+k) count sees all of them. With a
# bare string it under-counted: ColNomic-19k read (+2) while the prose counted pool50 as
# certified there. NemoRet carries no pooling ladder of its own, hence its 1-tuples.
# Widths are in Table 1; repeating them here cost the six-column table 79pt of overflow. The
# regime is carried by row ORDER (wide, then narrow, then the truncation control).
ROWS = [("ColEmbed", CE), ("NemoRet", NR), ("4b-v2", C4B), ("Tomoro-8B", TS8), ("Tomoro-4B", TS4),
        ("ColNomic", CN), ("ColNomic-3B", CN3B), ("ColQwen", CQ), ("ColPali", CP),
        ("ColModernVBERT", CMVB), ("ColSmol", CS), ("ColEmbed-d128", D128)]
# Columns: the two other corpora first, then the ViDoRe scale ladder. "Slides" is the third
# corpus (REAL-MM-RAG, C20); its families are fixed in PREREGISTRATION_slides_corpus.md.
COLS = [("MMDocIR", {CE: ("ce-mmdocir", "pool-ce-mmdocir"), NR: ("nr-mmdocir",), C4B: ("c4b-mmdocir",),
                     CN: ("mmdocir", "pool-cn-mmdocir"), CQ: ("cq-mmdocir",),
                     CP: ("cp-mmdocir",), CMVB: ("cmvb-mmdocir",), D128: ("d128-mmdocir",)}),
        ("Slides", {CE: ("slides-ce",), NR: ("slides-nr",), C4B: ("slides-4b",), CN: ("slides-cn",),
                    CQ: ("slides-cq",), CP: ("slides-cp",), CMVB: ("slides-cmvb",), CS: ("slides-cs",),
                    TS8: ("slides-ts8",), TS4: ("slides-ts4",), CN3B: ("slides-cn3b",)}),
        ("19k", {CE: ("ce-19k", "pool-ce-vidore"), NR: ("nr-19k",), C4B: ("c4b-19k",),
                 CN: ("wide19k", "pool-cn-vidore"), CQ: ("cq-19k",),
                 CP: ("colpali19k",), CMVB: ("cmvb-19k",), CS: ("cs-19k",), TS8: ("ts8-19k",), TS4: ("ts4-19k",),
                 CN3B: ("cn3b-19k",),
                 D128: ("d128-19k",)}),
        ("40k", {CE: ("ce-wide40k",), NR: ("nr-wide40k",), C4B: ("c4b-wide40k",), CN: ("wide40k",),
                 CQ: ("cq-wide40k",)}),
        ("150k", {CE: ("ce-wide150k",), CN: ("wide150k",), CQ: ("cq-wide150k",)})]

PRETTY = {"bin": "bin", "pca384": "PCA384", "pca320": "PCA320", "pca512": "PCA512", "pool50": "pool50", "pool33": "pool33", "pool25": "pool25",
          "eq1": "EigQ-1", "eq2": "EigQ-2", "eq3": "EigQ-3", "pcapq64m16": "PCA64$\\to$PQ16",
          "pca160": "PCA160", "pcapq128m32": "PCA128$\\to$PQ32",
          # the head--tail EigQ variant: h int8 eigen-coordinates, sign bits for the rest. It sets
          # a cell's largest ratio for the first time on Tomoro 8B (2026-09-06), so it is named.
          "ss8": "EigQ-h8", "ss16": "EigQ-h16", "ss32": "EigQ-h32",
          "pcapq256m64": "PCA256$\\to$PQ64",
          # residual quantization (ColBERTv2/PLAID codec, scripts/r1_fit_resq.py). NOT "rq":
          # that prefix is the Haar-random-basis control and CONTROLS below filters it out.
          "resq1": "ResQ-1", "resq2": "ResQ-2", "resq3": "ResQ-3",
          "stack-pool50-pca256-m64": "stack", "stack-pool50-pca64-m16": "stack"}
CONTROLS = ("rq", "sba", "xb", "fde", "uq")


def ratios_from_ledger(path="runs/r1_frontier.csv"):
    """method -> compression ratio, per model, from measured bytes/page."""
    out = defaultdict(dict)
    full = {}
    for r in csv.DictReader(open(path)):
        if r["tag_suffix"]:
            continue
        k = (r["model"], r["dataset"], r["point"])
        if r["method"] == "full":
            full[k] = float(r["bytes_page"])
    for r in csv.DictReader(open(path)):
        if r["tag_suffix"] or r["method"] == "full":
            continue
        k = (r["model"], r["dataset"], r["point"])
        if k in full and float(r["bytes_page"]) > 0:
            out[r["model"]].setdefault(r["method"], full[k] / float(r["bytes_page"]))
    return out


def main():
    cert = json.load(open("runs/r1_cert/noninferiority.json"))
    meta = cert.pop("_meta", None)
    # The paper's certification spec is 10^5 permutations. A battery built at the script's
    # 10^4 default yields p-values that bottom out at 1e-4 instead of 1e-5, which changes how
    # many tests sit at the floor and, at a large enough family, could change what survives
    # correction. Refuse rather than render a table under a spec the artifact does not meet.
    if meta and meta.get("n_perm", 0) < 100_000:
        raise SystemExit(
            f"battery was built at {meta['n_perm']:,} permutations; the paper claims 10^5. "
            "Rebuild with BENCH_CERT_NPERM=100000 before generating the table.")
    thr = 0.05 / len(cert)
    ratio = ratios_from_ledger()

    lines = ["\\begin{tabular}{@{}llllll@{}}", "\\toprule",
             " & MMDocIR & Slides & \\multicolumn{3}{c@{}}{ViDoRe wide (2{,}419 q)} \\\\",
             "\\cmidrule(lr){2-2}\\cmidrule(lr){3-3}\\cmidrule(l){4-6}",
             "Encoder & (1{,}658 q) & (2{,}406 q) & 19k & 40k & 150k \\\\", "\\midrule"]
    n_nominal = 0
    for label, model in ROWS:
        cells = []
        for col_label, fam_of in COLS:
            fams = fam_of.get(model)
            ledger_model = CELL_MODEL.get((col_label, model), model)
            if fams is None:
                cells.append("--")
                continue
            # dedupe by method across families, keeping the smallest p, so a method tested by
            # both its main family and a pooling ladder is counted once
            by_method = {}
            for k, v in cert.items():
                fam, m = k.split("/", 1)
                if fam in fams and v["certified"] and not m.startswith(CONTROLS):
                    if m not in by_method or v["p"] < by_method[m]["p"]:
                        by_method[m] = v
            passed = list(by_method.items())
            if not passed:
                # tested, and nothing certified: distinct from "--" (not run), or the caption's
                # "not run" would silently cover ColSmol's five refused slide cells
                cells.append("none")
                continue
            known = {m for m, _ in passed if m in ratio[ledger_model]}
            if not known:
                raise SystemExit(
                    f"{label}/{fams}: none of the certified methods {sorted(m for m, _ in passed)} "
                    "has a compression ratio in the ledger. Rendering 0x would put a certified "
                    "recipe in the paper at a ratio nobody measured.")
            passed = [mv for mv in passed if mv[0] in known]
            # Ties on ratio are common -- binarization and EigQ-1 are both exactly 8x, at any
            # width -- and plain max() would break them by dict order. The cell claims "the
            # largest ratio certified", so when two recipes reach it, the one carrying the
            # stronger evidence must represent it: a Bonferroni-corrected certificate rather
            # than a nominal-only one. Breaking the tie the other way marks the cell with a
            # superscript it has not earned and understates our own result.
            best_m, best_v = max(passed,
                                 key=lambda mv: (ratio[ledger_model][mv[0]], mv[1]["p"] < thr))
            r = ratio[ledger_model][best_m]
            mark = "" if best_v["p"] < thr else "\\textsuperscript{n}"
            if mark:
                n_nominal += 1
            extra = len(passed) - 1
            tail = f"\\,{{\\tiny({extra:+d})}}" if extra else ""
            # integers bare, everything else to one decimal, so 2.666.. prints as the 2.7 the
            # prose uses rather than 2.67
            rs = f"{r:.0f}" if (abs(r - round(r)) < 0.05 or r >= 10) else f"{r:.1f}"
            # The corrected/nominal split is the table's main verdict and it hung on a
            # 5 pt superscript. Bold the ratio where the certificate survives Bonferroni, so the
            # distinction is visible before the caption is read; the superscript stays for the
            # reader who wants the rule.
            ratio_txt = f"{rs}$\\times$"
            if best_v["p"] < thr:
                ratio_txt = f"\\textbf{{{rs}}}$\\times$"
            cells.append(f"{PRETTY.get(best_m, best_m)}{mark} {ratio_txt}" + tail)
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    # The legend used to be a \multicolumn row here; it now lives in the \caption in
    # paper/main.tex (same text, four fewer typeset lines, which the 12-page limit needs).
    # If the battery size changes, the caption reads it from \battN in tables/numbers.tex.
    lines += ["\\bottomrule", "\\end{tabular}"]
    (Path("paper/tables/cert.tex").parent.mkdir(parents=True, exist_ok=True), Path("paper/tables/cert.tex"))[1].write_text("\n".join(lines) + "\n")
    print(f"wrote paper/tables/cert.tex  (family={len(cert)}, Bonferroni={thr:.5f}, "
          f"{n_nominal} nominal-only cells)")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
