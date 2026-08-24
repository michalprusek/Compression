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
NR = "nemoret-colembed-3b-v1"

# (row label, model) x (column label, battery-family prefix)
# Wide checkpoints first, then narrow, then the truncation control: the table's job is to
# show the two regimes, so the row order should not make a reader reconstruct it.
ROWS = [("ColEmbed (4096-d)", CE), ("NemoRet (3072-d)", NR), ("ColNomic (128-d)", CN),
        ("ColQwen (128-d)", CQ), ("ColPali (128-d)", CP), ("ColEmbed-d128", D128)]
COLS = [("MMDocIR", {CE: "ce-mmdocir", CN: "mmdocir", CQ: "cq-mmdocir",
                     CP: "cp-mmdocir", D128: "d128-mmdocir", NR: "nr-mmdocir"}),
        ("19k", {CE: "ce-19k", CN: "wide19k", CQ: "cq-19k",
                 CP: "colpali19k", D128: "d128-19k", NR: "nr-19k"}),
        ("40k", {CE: "ce-wide40k", CN: "wide40k", CQ: "cq-wide40k", NR: "nr-wide40k"}),
        ("150k", {CE: "ce-wide150k", CN: "wide150k", CQ: "cq-wide150k"})]

PRETTY = {"bin": "binary", "pca384": "PCA384", "pool50": "pool50", "pool33": "pool33", "pool25": "pool25",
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
            known = {m for m, _ in passed if m in ratio[model]}
            if not known:
                raise SystemExit(
                    f"{label}/{fam}: none of the certified methods {sorted(m for m, _ in passed)} "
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
                                 key=lambda mv: (ratio[model][mv[0]], mv[1]["p"] < thr))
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
    (Path("paper/tables/cert.tex").parent.mkdir(parents=True, exist_ok=True), Path("paper/tables/cert.tex"))[1].write_text("\n".join(lines) + "\n")
    print(f"wrote paper/tables/cert.tex  (family={len(cert)}, Bonferroni={thr:.5f}, "
          f"{n_nominal} nominal-only cells)")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
