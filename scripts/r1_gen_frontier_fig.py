"""Fig. 3 (fig:frontier): where each index ends, in KB per page and nDCG@10, on ViDoRe at 19k pages.

2026-10-02 (humanize): written from scratch. The fig_frontier.pdf dated 2026-09-30 had no
generator in any branch, predated E3 (ColNomic-7B bypass) and the 10-01 tie-break fixes, and drew
every one of the 118 battery recipes. This version draws one segment per checkpoint, the same
row Table 3 (tab:storage) prints: the native int8 index (hollow) joined to the smallest index
certified against it under correction (filled). Carry this file into scripts/ as the generator.

Nothing is typed in by hand except the checkpoint grouping, the label offsets and the ColNomic-7B
bypass width (3,584 / 128, Table 1). Every plotted value is read from the ledger:

  runs/r1_cert/pareto.json                 native KB/page + nDCG@10; every battery recipe with
                                           ratio, KB/page, nDCG@10, 'certified' (p < 0.05/344)
  runs/r1_frontier.csv                     the three -pre (bypassed) bin rows; the dense row;
                                           bytes of ColEmbed bin-pca1024 / bin-pca512 (pcacurve)
  runs/r1_cert/widening_certificates.json  bypassed binarization: certified outside the family
  runs/r1_cert/widening_eval_colnomic-multimodal-7b-pre.json   E3: ColNomic-7B bypass nDCG@10
  runs/r1_cert/pcabin_certificates.json    ColEmbed PCA + binarization, paired loss and p
                                           (separate family of 3)

Usage:  python fig_frontier_src.py <study root with runs/> <output pdf>
CPU only, no data directory needed.
"""
import csv
import json
import pathlib
import sys

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

root = pathlib.Path(sys.argv[1])
out = pathlib.Path(sys.argv[2])
CERT = root / "runs" / "r1_cert"

# Palette of fig_claim.pdf (sampled from the 2026-10-01 restyle): ink, blue, slate greys.
# 2026-10-02 (figure colours): head-less = dark blue circles, projected = orange squares with a dark
# outline (the pair of the regenerated fig_claim.pdf; differs in shape and lightness, so it
# survives a black-and-white print). Bypassed indexes store a hidden state, so their stars are blue.
INK, BLUE, SLATE, LIGHT = "#141A2A", "#0B3C8C", "#475569", "#C0C9D6"
ORANGE = "#F28E2B"
BYP = BLUE

HEADLESS = ["ColEmbed", "NemoRet", "4b-v2"]
PROJECTED = ["Tomoro-8B", "Tomoro-4B", "ColNomic", "ColNomic-3B", "ColQwen", "ColPali",
             "ColModernVBERT", "ColSmol"]
# (-pre ledger label, parent checkpoint)
BYPASSED = [("colpali-v1.3-pre", "ColPali"), ("colmodernvbert-pre", "ColModernVBERT"),
            ("colsmol-500m-pre", "ColSmol")]

pareto = json.load(open(CERT / "pareto.json", encoding="utf-8"))
assert pareto["_meta"]["battery_cells"] == 344, pareto["_meta"]
native = {u["encoder"]: u for u in pareto["uncompressed"]}
by_enc = {}
for r in pareto["recipes"]:
    by_enc.setdefault(r["encoder"], []).append(r)


def best_corrected(enc):
    """Same cell rule as scripts/r1_gen_storage_table.py: largest ratio among corrected
    certificates; ties broken by the smaller p, then the smaller loss."""
    cert = [r for r in by_enc[enc] if r["certified"]]
    assert cert, enc
    return max(cert, key=lambda r: (round(r["ratio"], 2), -r["p"], -r["deficit"]))


ledger = list(csv.DictReader(open(root / "runs" / "r1_frontier.csv", encoding="utf-8")))


def ledger_row(model, method, point, tag=""):
    rows = [r for r in ledger if r["model"] == model and r["dataset"] == "vidore_v3"
            and r["point"] == point and r["method"] == method and r["seed"] == "s0"
            and r["tag_suffix"].strip() == tag]
    assert len(rows) == 1, (model, method, point, tag, len(rows))
    return rows[0]


# ---- points ------------------------------------------------------------------------------
segs = {}  # encoder -> (native kb, native ndcg, certified kb, certified ndcg)
for enc in HEADLESS + PROJECTED:
    b = best_corrected(enc)
    segs[enc] = (native[enc]["kb_page"], native[enc]["ndcg"], b["kb_page"], b["ndcg"])
    print(f"{enc:15s} native {native[enc]['kb_page']:7.0f} KB {native[enc]['ndcg']:.3f}  ->  "
          f"{b['method']:6s} {b['kb_page']:5.0f} KB {b['ndcg']:.3f}  ({b['ratio']:.1f}x)")

widen = json.load(open(CERT / "widening_certificates.json", encoding="utf-8"))["cells"]
stars = {}  # parent -> (kb, ndcg) of the bypassed, binarized index
for stem, parent in BYPASSED:
    r = ledger_row(stem, "bin", "all")
    assert widen[stem]["nominal"], stem  # certified outside the 344-test family
    stars[parent] = (float(r["bytes_page"]) / 1024.0, float(r["ndcg10"]))

# E3, ColNomic-7B bypass. nDCG@10 is measured; the bytes are NOT in the ledger (the run directory
# is on the cluster). Derived: the bypass changes only the stored width, so bytes scale by
# 3,584 / 128 from the shipped int8 index, then / 8 for the sign code. The same rule reproduces
# the three ledger rows above to the byte (asserted below).  [recompute, author]
e3 = json.load(open(CERT / "widening_eval_colnomic-multimodal-7b-pre.json", encoding="utf-8"))
assert e3["cells"]["bin"]["p"] < 0.05
CN_BYPASS_D, CN_D = 3584, 128  # source: Table 1 (tab:models), head fan-in and stored width
cn_kb = native["ColNomic"]["kb_page"] * CN_BYPASS_D / CN_D / 8.0
stars["ColNomic"] = (cn_kb, e3["full_ndcg"] - e3["cells"]["bin"]["mean_deficit"])
for (stem, parent), d_in in zip(BYPASSED, (2048, 768, 960)):  # the derivation rule, checked
    assert abs(native[parent]["kb_page"] * d_in / 128 / 8.0 / stars[parent][0] - 1) < 0.01, stem
for k, v in stars.items():
    print(f"bypassed {k:15s} {v[0]:6.0f} KB {v[1]:.3f}   shipped native "
          f"{native[k]['kb_page']:.0f} KB {native[k]['ndcg']:.3f}")

# ColEmbed, PCA then binarization: bytes from the ledger, nDCG@10 = reference - paired loss.
pb = json.load(open(CERT / "pcabin_certificates.json", encoding="utf-8"))
alpha_pb = 0.05 / 3
pcabin = []
for k in (1641, 1024, 512):
    c = pb[f"bin-pca{k}"]
    assert c["p"] < alpha_pb, (k, c["p"])
    r = ledger_row("nemotron-colembed-v2-8b", f"bin-pca{k}", "all", "pcacurve")
    pcabin.append((float(r["bytes_page"]) / 1024.0,
                   pb["_meta"]["reference_ndcg10"] - c["mean_deficit"], k))
    print(f"ColEmbed PCA-{k}+bin {pcabin[-1][0]:.0f} KB {pcabin[-1][1]:.3f}")

dense = ledger_row("qwen3-vl-embedding-8b", "dense", "wide19k")
dense_kb, dense_ndcg = float(dense["bytes_page"]) / 1024.0, float(dense["ndcg10"])

# ---- figure ------------------------------------------------------------------------------
# Geometry: included at width=\linewidth; llncs \textwidth = 12.2 cm = 4.803 in -> drawn 1:1.
RC = {"font.size": 7.5, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
      "legend.fontsize": 7, "pdf.fonttype": 42, "axes.spines.top": False,
      "axes.spines.right": False, "axes.edgecolor": SLATE, "xtick.color": SLATE,
      "ytick.color": SLATE, "axes.labelcolor": INK, "text.color": INK}

# label placement: encoder -> (anchor: 'n' native end or 'c' certified end, dx pt, dy pt, ha)
LAB = {
    "ColEmbed": ("n", 0, 6, "center"), "NemoRet": ("n", 0, -8.5, "center"),
    "4b-v2": ("n", 0, 6, "center"),
    "Tomoro-8B": ("n", 5, 3.5, "left"), "Tomoro-4B": ("c", -6, 3, "right"),
    "ColNomic": ("c", -6, -2, "right"), "ColNomic-3B": ("c", -6, 1, "right"),
    "ColQwen": ("n", 6, -3, "left"),
    "ColPali": ("c", -6, 2, "right"), "ColSmol": ("c", -6, -4, "right"),
    "ColModernVBERT": ("c", -6, 0, "right"),
}
STAR_LAB = {"ColNomic": (6, 0, "left"), "ColPali": (6, 0, "left"),
            "ColSmol": (-3, 6.5, "right"), "ColModernVBERT": (6, -6.5, "left")}

with plt.rc_context(RC):
    fig, (top, bot) = plt.subplots(2, 1, sharex=True, figsize=(4.803, 3.3),
                                   gridspec_kw={"height_ratios": [1.45, 1.0], "hspace": 0.09})
    TOP_Y, BOT_Y = (0.584, 0.644), (0.416, 0.499)

    def panel(enc_y):
        return top if enc_y > 0.55 else bot

    for enc in HEADLESS + PROJECTED:
        nk, ny, ck, cy = segs[enc]
        hl = enc in HEADLESS
        col = BLUE if hl else INK          # text and outline
        fill = BLUE if hl else ORANGE      # segment and filled marker
        mk, ms = ("o", 4.6) if hl else ("s", 4.4)
        ax = panel(ny)
        ax.plot([ck, nk], [cy, ny], "-", color=fill, lw=1.3, zorder=3, solid_capstyle="round")
        ax.plot([nk], [ny], mk, color=col, markerfacecolor="white", markeredgecolor=col,
                markeredgewidth=1.0, markersize=ms, zorder=5)
        ax.plot([ck], [cy], mk, color=fill, markerfacecolor=fill, markeredgecolor=col,
                markeredgewidth=0.7, markersize=ms, zorder=6)
        end, dx, dy, ha = LAB[enc]
        xy = (nk, ny) if end == "n" else (ck, cy)
        ax.annotate({"4b-v2": "ColEmbed-4B"}.get(enc, enc), xy, xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                    color=col, fontsize=7.5, zorder=8)

    for parent, (sk, sy) in stars.items():
        ax = panel(sy)
        # dotted tie from the shipped native index to its bypassed, binarized replacement
        ax.plot([native[parent]["kb_page"], sk], [native[parent]["ndcg"], sy], ":", color=BYP,
                lw=0.9, zorder=2)
        ax.plot([sk], [sy], "*", color=BYP, markersize=8.5, markeredgecolor="white",
                markeredgewidth=0.5, zorder=7)
        # 2026-10-03: no per-star label; the dotted tie to the parent's native index names it,
        # and the legend explains star and tie.

    # ColEmbed PCA + binarization: continues ColEmbed's segment to the left
    xs = [segs["ColEmbed"][2]] + [p[0] for p in pcabin]
    ys = [segs["ColEmbed"][3]] + [p[1] for p in pcabin]
    top.plot(xs, ys, "--", color=BLUE, lw=0.8, zorder=2)
    top.plot(xs[1:], ys[1:], "D", color=BLUE, markersize=3.6, zorder=6)
    # 2026-10-03: named in the legend only ("ColEmbed, PCA then binarized").

    top.plot([dense_kb], [dense_ndcg], "^", color=SLATE, markersize=4.6, zorder=6)
    # 2026-10-03: the mark type is in the legend; the checkpoint is named here, like the others.
    top.annotate("Qwen3-VL-Embedding-8B", (dense_kb, dense_ndcg), xytext=(6, 0),
                 textcoords="offset points", ha="left", va="center", color=SLATE, fontsize=7.5)

    top.set_ylim(*TOP_Y)
    bot.set_ylim(*BOT_Y)
    top.set_yticks([0.59, 0.60, 0.61, 0.62, 0.63, 0.64])
    bot.set_yticks([0.42, 0.44, 0.46, 0.48])
    for ax in (top, bot):
        ax.set_xscale("log")
        ax.set_xlim(5.5, 8000)
        ax.grid(axis="y", color="#E5E9EF", lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.minorticks_off()
        ax.tick_params(length=2.5, width=0.6)
    top.spines["bottom"].set_visible(False)
    top.tick_params(axis="x", bottom=False)
    bot.set_xticks([10, 30, 100, 300, 1000, 3000])
    bot.set_xticklabels(["10", "30", "100", "300", "1,000", "3,000"])
    bot.set_xlabel("index size (KB per page, log scale)")
    fig.supylabel("nDCG@10", fontsize=8.5, x=0.012)
    # axis-break marks on the shared y axis
    kw = dict(marker=[(-1, -0.6), (1, 0.6)], markersize=6, linestyle="none", color=SLATE,
              mec=SLATE, mew=0.7, clip_on=False)
    top.plot([0], [0], transform=top.transAxes, **kw)
    bot.plot([0], [1], transform=bot.transAxes, **kw)

    # 2026-10-03: ONE legend for every mark, above the panels (no data underneath).
    L = mpl.lines.Line2D
    handles = [
        L([], [], ls="-", lw=1.3, marker="o", color=BLUE, markersize=4.6, label="head-less"),
        L([], [], ls="-", lw=1.3, marker="s", color=ORANGE, markerfacecolor=ORANGE,
          markeredgecolor=INK, markeredgewidth=0.7, markersize=4.4, label="projected"),
        L([], [], ls="", marker="o", color=SLATE, markerfacecolor="white", markeredgewidth=1.0,
          markersize=4.6, label="native index"),
        L([], [], ls="", marker="o", color=SLATE, markersize=4.6,
          label="smallest certified"),
        L([], [], ls=":", lw=0.9, marker="*", color=BYP, markersize=8.5, markeredgecolor="white",
          markeredgewidth=0.5, label="head bypassed, binarized"),
        L([], [], ls="--", lw=0.8, marker="D", color=BLUE, markersize=3.6,
          label="ColEmbed, PCA then binarized"),
        L([], [], ls="", marker="^", color=SLATE, markersize=4.6, label="dense bi-encoder"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, handletextpad=0.35,
               columnspacing=0.7, labelspacing=0.35, handlelength=1.6, fontsize=6.8,
               bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(left=0.115, right=0.985, top=0.875, bottom=0.125)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".preview.png"), dpi=200)
    print("wrote", out)
