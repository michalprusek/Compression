"""The storage-quality frontier at 19k ViDoRe pages, the plot Section 5 points to.

One point per stored index, bytes per page (log) against nDCG@10 on the 2,419 English queries:

  * hollow marker  -- the checkpoint's native multi-vector index;
  * filled marker  -- the same checkpoint at the LARGEST ratio certified under correction
                      (p < 0.05/344), i.e. the row of the paper's storage table;
  * thin connector -- joins the two, so its length is what the certificate saves;
  * grey step line -- the frontier: certified indexes no other certified index beats on both
                      bytes and quality (pareto.json "frontier").

Three groups, told apart by colour AND marker shape: head-less checkpoints (the backbone hidden
state is stored), projected ones (a head narrows it to 320 or 128 dimensions), and the four
head-bypassed re-embeddings, shown binarized 8x. The bypassed indexes are outside the 344-test
family, so they are drawn but never enter the frontier line.

Sources, all shipped: runs/r1_cert/pareto.json (11 released checkpoints, written by
scripts/r1_pareto.py), runs/r1_frontier.csv (bytes and nDCG of three bypassed indexes), and for
the fourth, scored after the last ledger rebuild, runs/r1_cert/widening_eval_colnomic-
multimodal-7b-pre.json with the bytes in runs/meta/. No GPU, no new measurement.

    python scripts/r1_gen_frontier_fig.py        # -> runs/figs/frontier_19k.pdf (+ .png)
"""
import csv
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CERT = Path("runs/r1_cert")
OUT = Path("runs/figs/frontier_19k")
KB = 1024.0
HEADLESS_MIN_D = 2560          # 4,096 / 3,072 / 2,560: no output projection in the checkpoint
# categorical slots 1-3 of the plotting palette; shape repeats the grouping for greyscale/CVD
STYLE = {"head-less": ("#2a78d6", "o"), "projected": ("#eb6834", "s"), "head bypassed": ("#1baf7a", "D")}
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3dc"
BYPASSED = [("ColPali", "colpali-v1.3-pre"), ("ColModernVBERT", "colmodernvbert-pre"),
            ("ColSmol", "colsmol-500m-pre"), ("ColNomic", "colnomic-multimodal-7b-pre")]
# label offsets in points (dx, dy, ha); the default puts the label left of the marker
NUDGE = {"ColEmbed": (0, 7, "center"), "4b-v2": (0, 7, "center"), "NemoRet": (0, -12, "center"),
         "ColQwen": (7, -9, "left")}
NUDGE_PRE = {"ColSmol": (-2, 8, "center"), "ColModernVBERT": (4, -12, "center")}
SHORT = {"binarization": "bin", "EigQ-h8": "bin+8"}
PANELS = [(0.583, 0.645), (0.413, 0.500)]      # two quality bands, same bytes axis


def bypassed_points():
    led = {}
    for r in csv.DictReader(open("runs/r1_frontier.csv")):
        if (r["dataset"], r["point"], r["seed"], r["method"], r["tag_suffix"]) == ("vidore_v3", "all", "s0", "bin", ""):
            led[r["model"]] = (float(r["bytes_page"]) / KB, float(r["ndcg10"]))
    out = []
    for enc, model in BYPASSED:
        if model in led:
            out.append((enc, *led[model]))
            continue
        ev = json.loads((CERT / f"widening_eval_{model}.json").read_text())
        meta = glob.glob(f"runs/meta/*_{model}_vidore_v3_image_r1_all_s0_bin.json")
        if len(meta) != 1:
            raise SystemExit(f"need exactly one run metadata file for {model}/bin, found {len(meta)}")
        out.append((enc, json.loads(Path(meta[0]).read_text())["bytes_per_page"] / KB, ev["cells"]["bin"]["ndcg"]))
    return out


def main() -> None:
    par = json.loads((CERT / "pareto.json").read_text())
    native = {u["encoder"]: u for u in par["uncompressed"]}
    if len(native) != 11:
        raise SystemExit(f"expected 11 released checkpoints in pareto.json, found {len(native)}")
    best = {}
    for r in par["recipes"]:
        if r["certified"] and (r["encoder"] not in best or (r["ratio"], r["ndcg"]) > (best[r["encoder"]]["ratio"], best[r["encoder"]]["ndcg"])):
            best[r["encoder"]] = r

    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
    spans = [hi - lo for lo, hi in PANELS]
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.6), sharex=True, gridspec_kw={"height_ratios": spans, "hspace": 0.08})
    fr = sorted(par["frontier"], key=lambda r: r["kb_page"])
    byp = bypassed_points()
    for ax, (lo, hi) in zip(axes, PANELS):
        inside = lambda y: lo <= y <= hi  # noqa: E731
        ax.set_xscale("log")
        seg = [r for r in fr if inside(r["ndcg"])]
        ax.step([r["kb_page"] for r in seg], [r["ndcg"] for r in seg], where="post", color=MUTED, lw=1.0,
                ls=(0, (4, 2)), zorder=1)
        for enc, u in native.items():
            if not inside(u["ndcg"]):
                continue
            col, mk = STYLE["head-less" if u["d"] >= HEADLESS_MIN_D else "projected"]
            c = best.get(enc)
            ax.plot(u["kb_page"], u["ndcg"], mk, ms=6, mfc="white", mec=col, mew=1.4, zorder=3)
            if c is None:
                continue
            ax.plot([c["kb_page"], u["kb_page"]], [c["ndcg"], u["ndcg"]], "-", color=col, lw=1.0, alpha=0.5, zorder=2)
            ax.plot(c["kb_page"], c["ndcg"], mk, ms=6.5, mfc=col, mec="white", mew=0.9, zorder=4)
            dx, dy, ha = NUDGE.get(enc, (-7, -3, "right"))
            ax.annotate(f"{enc}, {SHORT.get(c['pretty'], c['pretty'])}", (c["kb_page"], c["ndcg"]),
                        xytext=(dx, dy), textcoords="offset points", ha=ha, color=INK, fontsize=7, zorder=5)
        col, mk = STYLE["head bypassed"]
        for enc, kb, nd in byp:
            if not inside(nd):
                continue
            ax.plot(kb, nd, mk, ms=6, mfc=col, mec="white", mew=0.9, zorder=4)
            dx, dy, ha = NUDGE_PRE.get(enc, (7, -3, "left"))
            ax.annotate(f"{enc}, head bypassed, bin", (kb, nd), xytext=(dx, dy), textcoords="offset points",
                        ha=ha, color=INK, fontsize=7, zorder=5)
        ax.set_ylim(lo, hi); ax.set_xlim(14, 9000)
        ax.set_ylabel("nDCG@10", color=INK)
        ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelcolor=INK, length=3)
    top, bot = axes
    top.annotate("frontier: no certified index\nis both smaller and better", (150, fr[3]["ndcg"] if len(fr) > 3 else 0.63),
                 xytext=(0, 6), textcoords="offset points", color=MUTED, fontsize=7, ha="center", va="bottom")
    h = [plt.Line2D([], [], marker=m, ls="", ms=6, mfc=c, mec="white", mew=0.9, label=g) for g, (c, m) in STYLE.items()]
    h.append(plt.Line2D([], [], marker="o", ls="", ms=6, mfc="white", mec=MUTED, mew=1.4, label="native index (hollow)"))
    bot.legend(handles=h, loc="lower right", frameon=False, fontsize=7,
               title="filled: largest certified ratio\n(bypassed: outside the test family)", title_fontsize=7)
    bot.set_xlabel("index size, KB per page (log scale; 1 KB = 1,024 bytes)", color=INK)
    top.set_title("Storage against quality at 19,252 ViDoRe pages (2,419 queries); two quality bands, one bytes axis",
                  loc="left", fontsize=8.5, color=INK)
    bot.set_xticks([20, 50, 100, 200, 500, 1000, 2000, 5000])
    bot.set_xticklabels(["20", "50", "100", "200", "500", "1,000", "2,000", "5,000"])
    bot.minorticks_off(); top.minorticks_off()
    fig.subplots_adjust(left=0.085, right=0.985, top=0.94, bottom=0.085)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    # fixed metadata: no creation date, no producer path, so two builds give identical bytes
    fig.savefig(f"{OUT}.pdf", metadata={"CreationDate": None, "Creator": None, "Producer": None, "Title": "frontier_19k"})
    fig.savefig(f"{OUT}.png", dpi=200, metadata={"Software": None})
    print(f"wrote {OUT}.pdf and {OUT}.png: {len(native)} released checkpoints, {len(best)} with a corrected certificate, "
          f"{len(BYPASSED)} bypassed, frontier of {len(fr)}")


if __name__ == "__main__":
    main()
