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

# (row label, model) x (column label, battery-family prefix)
ROWS = [("ColEmbed (4096-d)", CE), ("ColNomic (128-d)", CN), ("ColQwen (128-d)", CQ),
        ("ColPali (128-d)", CP), ("ColEmbed-d128", D128)]
COLS = [("MMDocIR", {CE: "ce-mmdocir", CN: "mmdocir", CQ: "cq-mmdocir",
                     CP: "cp-mmdocir", D128: "d128-mmdocir"}),
        ("19k", {CE: "ce-19k", CN: "wide19k", CQ: "cq-19k",
                 CP: "colpali19k", D128: "d128-19k"}),
        ("40k", {CE: "ce-wide40k", CN: "wide40k", CQ: "cq-wide40k"}),
        ("150k", {CE: "ce-wide150k", CN: "wide150k", CQ: "cq-wide150k"})]

PRETTY = {"bin": "binary", "pool50": "pool50", "pool33": "pool33", "pool25": "pool25",
          "eq1": "eq-1", "eq2": "eq-2", "eq3": "eq-3", "pcapq64m16": "PCA64$\\to$PQ16",
          "pcapq256m64": "PCA256$\\to$PQ64",
          "stack-pool50-pca256-m64": "stack", "stack-pool50-pca64-m16": "stack"}
CONTROLS = ("rq", "sba", "xb", "fde")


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
    thr = 0.05 / len(cert)
    ratio = ratios_from_ledger()

    lines = ["\\begin{tabular}{@{}lllll@{}}", "\\toprule",
             " & MMDocIR & \\multicolumn{3}{c@{}}{ViDoRe wide (2{,}419 q)} \\\\",
             "\\cmidrule(lr){2-2}\\cmidrule(l){3-5}",
             "Encoder & (1{,}658 q) & 19k & 40k & 150k \\\\", "\\midrule"]
    n_nominal = 0
    for label, model in ROWS:
        cells = []
        for _, fam_of in COLS:
            fam = fam_of.get(model)
            if fam is None:
                cells.append("--")
                continue
            passed = [(k.split("/", 1)[1], v) for k, v in cert.items()
                      if k.split("/")[0] == fam and v["certified"]
                      and not k.split("/", 1)[1].startswith(CONTROLS)]
            if not passed:
                cells.append("--")
                continue
            best_m, best_v = max(passed, key=lambda mv: ratio[model].get(mv[0], 0))
            r = ratio[model].get(best_m, 0)
            mark = "" if best_v["p"] < thr else "\\textsuperscript{n}"
            if mark:
                n_nominal += 1
            extra = len(passed) - 1
            tail = f" {{\\scriptsize({extra:+d})}}" if extra else ""
            # integers bare, everything else to one decimal, so 2.666.. prints as the 2.7 the
            # prose uses rather than 2.67
            rs = f"{r:.0f}" if abs(r - round(r)) < 0.05 else f"{r:.1f}"
            cells.append(f"{PRETTY.get(best_m, best_m)}{mark} {rs}$\\times$" + tail)
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule",
              "\\multicolumn{5}{@{}p{.97\\linewidth}}{\\scriptsize d128 = truncated ColEmbed. "
              "Cell = largest ratio certified by the battery; \\textsuperscript{n} = clears "
              f"$\\alpha=0.05$ but not Bonferroni $0.05/{len(cert)}$; $(+k)$ = $k$ further "
              "recipes certified at smaller ratios. ``--'' = no recipe certified or not run. "
              "Controls (rq-$b$, xb, sba) excluded.}",
              "\\end{tabular}"]
    Path("paper/tables/cert.tex").write_text("\n".join(lines) + "\n")
    print(f"wrote paper/tables/cert.tex  (family={len(cert)}, Bonferroni={thr:.5f}, "
          f"{n_nominal} nominal-only cells)")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
