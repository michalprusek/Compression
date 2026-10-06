"""Plot the paper's one claim: 8x binarization loss against the stored width d.

Replaces fig_doseresp (x = usable width) and fig_frontier (bytes/quality) with ONE figure whose
x axis is the thing a projection head changes -- the width of the stored vector -- so every
manipulation in Sec. 4 reads as a move along it:

  * released checkpoints (filled): head-less at 2,560-4,096, projected at 128/320;
  * prefix ladders (lines, hollow): a bottleneck imposed on the four head-less checkpoints;
  * PCA-k on ColEmbed (dashed, diamonds): an untrained bottleneck that keeps the top directions;
  * heads removed (hollow stars): three projected checkpoints re-embedded without their heads.

Usable width is gone from the axis on purpose: every pre-registered usable-width threshold
failed (Sec. 4), while every ladder crosses the margin between 1,024 and 320 stored dimensions.

Deficits are the checkpoint's OWN uncompressed index minus its binarized one. For PCA that means
pca-k minus bin-pca-k (the ledger's mean_diff for bin-pca-k is against the NATIVE index and
includes the PCA loss -- do not use it here). Substrates differ and the caption says so: ladders
fp16 (doseresp*.json), everything else int8.

    python scripts/r1_gen_claim_fig.py
"""
import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

CERT = Path("runs/r1_cert")
LEDGER = Path("runs/r1_frontier.csv")
OUT = Path("runs/figs/fig_claim_detail.pdf")   # artifact: every ladder and PCA-k
OUT_SIMPLE = Path("runs/figs/fig_claim.pdf")   # the paper's Fig. 1 (figures/fig_claim.pdf there)
MARGIN = 0.01
YCAP = 0.11

# Released checkpoints, ViDoRe 19k, 2,419 queries: (name, d, battery key or None, head-less).
# ColNomic's ViDoRe binarization is a ledger aggregate, not a battery cell (Table 1 dagger).
NATIVE = [("ColEmbed", 4096, "ce-19k/bin", True), ("NemoRet", 3072, "nr-19k/bin", True),
          ("4b-v2", 2560, "c4b-19k/bin", True), ("Tomoro-8B", 320, "ts8-19k/bin", False),
          ("Tomoro-4B", 320, "ts4-19k/bin", False), ("ColNomic", 128, None, False),
          ("ColNomic-3B", 128, "cn3b-19k/bin", False), ("ColQwen", 128, "cq-19k/bin", False),
          ("ColPali", 128, "colpali19k/bin", False), ("ColModernVBERT", 128, "cmvb-19k/bin", False),
          ("ColSmol", 128, "cs-19k/bin", False)]
# point "all" = ViDoRe 19k with all 2,419 queries; point "19000" is the 92-query sweep (0.012).
COLNOMIC_LEDGER = ("colnomic-multimodal-7b", "vidore_v3", "all")

# Head-bypassed states. Their widths are the head's fan-in (Table 1, head_taxonomy.json); the
# widening_eval JSONs do not carry d.
BYPASS = [("colmodernvbert-pre", 768), ("colsmol-500m-pre", 960), ("colpali-v1.3-pre", 2048)]

LADDERS = [("doseresp", "ColEmbed", "o", "#000000"),
           ("doseresp_nemoret", "NemoRet", "s", "#0072B2"),
           ("doseresp_nemoret1b", "NemoRet-1B", "v", "#C17D00"),
           ("doseresp_colembed4b", "4b-v2", "^", "#A8538A")]
PCA_KS = [1641, 1024, 512, 256, 192, 128]

# Geometry: included at width=0.93\linewidth; llncs \textwidth = 4.803 in -> 4.467 in, 1:1 scale.
RC = {"font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
      "legend.fontsize": 7, "pdf.fonttype": 42, "axes.spines.top": False,
      "axes.spines.right": False, "lines.linewidth": 1.2, "lines.markersize": 4.5}


def native_points():
    nv = json.loads((CERT / "noninferiority.json").read_text())
    out = []
    for name, d, key, headless in NATIVE:
        if key is None:
            model, ds, pt = COLNOMIC_LEDGER
            rows = {r["method"]: float(r["ndcg10"]) for r in csv.DictReader(LEDGER.open())
                    if r["model"] == model and r["dataset"] == ds and r["point"] == pt
                    and r["seed"] == "s0" and not r["tag_suffix"].strip()}
            deficit = rows["full"] - rows["bin"]
        else:
            deficit = nv[key]["mean_deficit"]
        out.append((name, d, deficit, headless))
    return out


def pca_points():
    rows = {r["method"]: float(r["ndcg10"]) for r in csv.DictReader(LEDGER.open())
            if r["model"] == "nemotron-colembed-v2-8b" and r["tag_suffix"].strip() == "pcacurve"}
    return [(k, rows[f"pca{k}"] - rows[f"bin-pca{k}"]) for k in PCA_KS]


def main():
    nat = native_points()
    pca = pca_points()
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(4.467, 2.05))
        ax.set_xscale("log", base=2)
        ax.axhline(MARGIN, color="#D55E00", lw=1.0, ls="--", zorder=2)

        for stem, disp, marker, color in LADDERS:
            rows = sorted(json.loads((CERT / f"{stem}.json").read_text())["rows"],
                          key=lambda r: r["width"])
            xs = [r["width"] for r in rows]
            ys = [min(r["deficit"], YCAP) for r in rows]
            ax.plot(xs, ys, "-", marker=marker, color=color, markerfacecolor="white",
                    markeredgewidth=1.0, zorder=3, clip_on=False, label=f"{disp}, prefix")
            capped = sorted((r for r in rows if r["deficit"] > YCAP), key=lambda r: r["width"])
            for i, r in enumerate(capped):
                # each capped point labelled with its own value: the narrowest to its left, the
                # next to its right, so two neighbouring labels never run together
                left = i == 0 and len(capped) > 1
                ax.annotate(f"{r['deficit']:.2f}", xy=(r["width"], YCAP),
                            xytext=(-5 if left else 5, 0), textcoords="offset points",
                            fontsize=6.8, color=color, va="center",
                            ha="right" if left else "left")

        # PCA on TOP of the released squares: PCA-128 sits inside their range and that
        # comparison is the point of "Trained or not?" in Sec. 4.
        ax.plot([k for k, _ in pca], [v for _, v in pca], "--D", color="#009E73", markersize=3.8,
                zorder=8, clip_on=False, label="ColEmbed, PCA-$k$")
        # The int8 prefix-128 battery cell (0.047), so the fp16/int8 gap at d=128 is visible.
        d128 = json.loads((CERT / "noninferiority.json").read_text())["d128-19k/bin"]["mean_deficit"]
        ax.plot([128], [d128], "X", color="#000000", markersize=5, zorder=7, clip_on=False,
                label="ColEmbed prefix-128, int8")

        bx, by = [], []
        for stem, d in BYPASS:
            w = json.loads((CERT / f"widening_eval_{stem}.json").read_text())
            bx.append(d)
            by.append(w["binarization"]["pre_deficit"])
        ax.plot(bx, by, "*", color="#7B3294", markersize=8, markerfacecolor="none",
                markeredgewidth=1.1, zorder=5, clip_on=False, label="head removed")

        hx = [d for _, d, _, h in nat if h]
        hy = [v for _, _, v, h in nat if h]
        px = [d for _, d, _, h in nat if not h]
        py = [v for _, _, v, h in nat if not h]
        ax.plot(hx, hy, "o", color="#000000", markersize=5.5, zorder=6, clip_on=False,
                label="released, head-less")
        # six projected checkpoints share d=128: spread them by a small multiplicative jitter so
        # they read as six squares, hollow so the PCA diamond shows through
        jit = {}
        pxj = []
        for x in px:
            n = jit.get(x, 0)
            jit[x] = n + 1
            pxj.append(x * (1 + 0.035 * (n - 2.5)) if x == 128 else x * (1 + 0.04 * (n - 0.5)))
        ax.plot(pxj, py, "s", color="#555555", markerfacecolor="white", markeredgewidth=1.1,
                markersize=4.6, zorder=6, clip_on=False, label="released, projected")

        ax.set_xticks([128, 256, 512, 1024, 2048, 4096])
        ax.set_xticklabels(["128", "256", "512", "1,024", "2,048", "4,096"])
        ax.minorticks_off()
        ax.set_xlim(92, 4800)
        ax.set_ylim(-0.012, YCAP)
        ax.set_xlabel("stored width $d$ (dimensions per token, log scale)")
        ax.set_ylabel("nDCG@10 lost to\n8$\\times$ binarization")
        ax.grid(axis="y", color="#dddddd", lw=0.5)
        ax.set_axisbelow(True)
        handles, labels = ax.get_legend_handles_labels()
        handles.append(mpl.lines.Line2D([], [], color="#D55E00", lw=1.0, ls="--"))
        labels.append(f"margin $\\delta$ = {MARGIN:g}")
        ax.legend(handles, labels, loc="upper right", bbox_to_anchor=(1.0, 0.84), frameon=False, ncol=2, handlelength=1.4,
                  columnspacing=0.8, labelspacing=0.15, handletextpad=0.4, borderpad=0.0)

        OUT.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT, bbox_inches="tight", pad_inches=0.01)
        fig.savefig(OUT.with_suffix(".png"), bbox_inches="tight", pad_inches=0.01, dpi=220)

    print(f"-> {OUT}")
    for name, d, v, h in nat:
        print(f"   native {name:15s} d={d:5d} deficit {v:+.4f} {'head-less' if h else 'projected'}")
    for k, v in pca:
        print(f"   PCA-{k:<5d} deficit {v:+.4f}")
    for (stem, d), v in zip(BYPASS, by):
        print(f"   bypass {stem:20s} d={d:5d} deficit {v:+.4f}")



# Print-safe pair: the two groups differ in shape AND in lightness (grey levels ~54 vs ~160 of 255),
# so the figure survives a black-and-white print.
HEADLESS_C, PROJ_C, INK_C = "#0B3C8C", "#111827", "#4B5563"
PROJ_MARK_C = "#F28E2B"   # projected checkpoints: orange squares (markers only; labels stay ink)
# Fig. 1 layout only: where each name is written relative to its marker (points), and a small
# multiplicative x offset for checkpoints that share a width and lose nearly the same amount
# (three at d = 128, the two at d = 320), so every marker stays countable. The plotted y values
# are never moved.
LABEL_OFFSET = {"ColEmbed": (0, -8, "center", "top"), "NemoRet": (7, 4, "left", "bottom"),
                "4b-v2": (-7, 0, "right", "center"), "Tomoro-8B": (7, -2, "left", "center"),
                "Tomoro-4B": (4, -5, "left", "top")}
DISPLAY = {"4b-v2": "ColEmbed-4B"}   # printed name; data keys keep the short label
X_JITTER = {"ColNomic-3B": 0.90, "ColQwen": 1.12, "Tomoro-4B": 0.955, "Tomoro-8B": 1.04}
# y positions of the six 128-d names, top to bottom, spread so they do not overlap
NAME_Y_128 = [0.0380, 0.0300, 0.0246, 0.0192, 0.0138, 0.0068]


def simple():
    """The paper's Fig. 1: released checkpoints only, loss against stored width.

    One panel. Blue circles: no projection head; orange squares: with one; dashed line: the
    margin, with the region above it shaded. Every checkpoint is named. The detailed version
    (ladders, PCA-k, interventions) is written by main() to runs/figs/.
    Canvas = the included width (llncs \textwidth = 4.803 in), so the fonts print 1:1.
    """
    nat = native_points()
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(4.803, 2.0))
        ax.set_xscale("log", base=2)
        ymin, ymax = -0.0095, 0.0415
        ax.axhspan(MARGIN, ymax, color="#E5E9F0", alpha=0.75, lw=0, zorder=0)
        for y in (0.02, 0.03, 0.04):
            ax.axhline(y, color="#C3CBD9", lw=0.5, zorder=1)
        ax.axhline(0, color="#94A3B8", lw=0.8, zorder=1)
        ax.axhline(MARGIN, color=PROJ_C, lw=0.9, ls="--", zorder=2)
        ax.text(6700, MARGIN + 0.0015, f"margin $\\delta$ = {MARGIN:g}", ha="right", va="bottom",
                fontsize=7, color=INK_C)
        for name, d, v, headless in nat:
            ax.plot([d * X_JITTER.get(name, 1.0)], [v], "o" if headless else "s",
                    color=HEADLESS_C if headless else PROJ_MARK_C, markersize=4.6 if headless else 4.4,
                    markeredgecolor=HEADLESS_C if headless else PROJ_C, markeredgewidth=0.6,
                    zorder=5, clip_on=False)
            if name in LABEL_OFFSET:
                dx, dy, ha, va = LABEL_OFFSET[name]
                ax.annotate(DISPLAY.get(name, name), xy=(d * X_JITTER.get(name, 1.0), v), xytext=(dx, dy),
                            textcoords="offset points", ha=ha, va=va, fontsize=7,
                            color=HEADLESS_C if headless else PROJ_C)
        at128 = sorted(((v, n) for n, d, v, h in nat if d == 128), reverse=True)
        assert len(at128) == len(NAME_Y_128), at128
        for (v, name), ytxt in zip(at128, NAME_Y_128):
            ax.annotate(DISPLAY.get(name, name), xy=(128 * X_JITTER.get(name, 1.0), v), xytext=(172, ytxt),
                        textcoords="data", ha="left", va="center", fontsize=7, color=PROJ_C,
                        arrowprops={"arrowstyle": "-", "color": "#374151", "lw": 0.6,
                                    "shrinkA": 1.5, "shrinkB": 2.4, "relpos": (0, 0.5)})
        ax.set_xticks([128, 320, 1024, 2560, 4096])
        ax.set_xticklabels(["128", "320", "1,024", "2,560", "4,096"])
        ax.minorticks_off()
        ax.set_xlim(112, 6800)
        ax.set_ylim(ymin, ymax)
        ax.set_yticks([0, 0.01, 0.02, 0.03, 0.04])
        ax.set_yticklabels(["0", "0.01", "0.02", "0.03", "0.04"])
        ax.set_xlabel("stored width $d$ (dimensions per vector, log scale)")
        ax.set_ylabel("nDCG@10 lost to\n8$\\times$ binarization")
        OUT_SIMPLE.parent.mkdir(parents=True, exist_ok=True)
        # fixed canvas (no tight bounding box): the PDF is exactly the included width
        fig.subplots_adjust(left=0.15, right=0.995, top=0.965, bottom=0.235)
        fig.savefig(OUT_SIMPLE)
        fig.savefig(OUT_SIMPLE.with_suffix(".png"), dpi=220)
    print(f"-> {OUT_SIMPLE}")


if __name__ == "__main__":
    main()
    simple()
