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
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r1_table_guard import write_table  # noqa: E402

CN, CE = "colnomic-multimodal-7b", "nemotron-colembed-v2-8b"
CQ, CP = "colqwen25-3b", "colpali-v1.3"
D128 = "nemotron-colembed-v2-8b-d128"

# (row label, model) x (column label, battery-family prefixes). A cell may be tested by more
# than one family -- the pooling ladders (pool-*) run on the same encoder and test set as the
# main families -- and the (+k) count must see all of them, or it under-counts (ColNomic-19k
# read (+2) while the prose counted pool50 as certified there).
ROWS = [("ColEmbed (4096-d)", CE), ("ColNomic (128-d)", CN), ("ColQwen (128-d)", CQ),
        ("ColPali (128-d)", CP), ("ColEmbed-d128", D128)]
COLS = [("MMDocIR", {CE: ("ce-mmdocir", "pool-ce-mmdocir"), CN: ("mmdocir", "pool-cn-mmdocir"),
                     CQ: ("cq-mmdocir",), CP: ("cp-mmdocir",), D128: ("d128-mmdocir",)}),
        ("19k", {CE: ("ce-19k", "pool-ce-vidore"), CN: ("wide19k", "pool-cn-vidore"),
                 CQ: ("cq-19k",), CP: ("colpali19k",), D128: ("d128-19k",)}),
        ("40k", {CE: ("ce-wide40k",), CN: ("wide40k",), CQ: ("cq-wide40k",)}),
        ("150k", {CE: ("ce-wide150k",), CN: ("wide150k",), CQ: ("cq-wide150k",)})]

PRETTY = {"bin": "binary", "pool50": "pool50", "pool33": "pool33", "pool25": "pool25",
          "eq1": "EigQ-1", "eq2": "EigQ-2", "eq3": "EigQ-3", "pcapq64m16": "PCA64$\\to$PQ16",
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
            fams = fam_of.get(model)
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
                cells.append("--")
                continue
            known = {m for m, _ in passed if m in ratio[model]}
            if not known:
                raise SystemExit(
                    f"{label}/{fam}: none of the certified methods {sorted(m for m, _ in passed)} "
                    "has a compression ratio in the ledger. Rendering 0x would put a certified "
                    "recipe in the paper at a ratio nobody measured.")
            passed = [mv for mv in passed if mv[0] in known]
            best_m, best_v = max(passed, key=lambda mv: ratio[model][mv[0]])
            r = ratio[model][best_m]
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
    # The legend used to be a \multicolumn row here; it now lives in the \caption in
    # paper/main.tex (same text, four fewer typeset lines, which the 12-page limit needs).
    # If the battery size changes, the caption reads it from \battN in tables/numbers.tex.
    lines += ["\\bottomrule", "\\end{tabular}"]
    out = Path("paper/tables/cert.tex")
    out.parent.mkdir(parents=True, exist_ok=True)
    # The committed table may name an encoder this battery has no tests for (the paper's
    # tables are rebuilt on kajman); then the guard keeps it and this run is a failure.
    if not write_table(out, "\n".join(lines) + "\n"):
        raise SystemExit(1)
    print(f"wrote paper/tables/cert.tex  (family={len(cert)}, Bonferroni={thr:.5f}, "
          f"{n_nominal} nominal-only cells)")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
