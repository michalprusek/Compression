#!/usr/bin/env python3
"""Generate ECIR-paper figures (PDF) and booktabs tables (.tex) from runs/r1_frontier.csv.

Everything data-driven comes from the frontier ledger; the few values that were
computed by analysis scripts on kajman (interaction slopes, permutation p-values,
19k-point latency) are carried as constants annotated with their R1_REPORT section.

Usage: .venv/bin/python scripts/r1_paper_assets.py
Outputs: paper/figures/*.pdf, paper/tables/*.tex

Tables go through scripts/r1_table_guard.py: a regeneration that would drop an encoder
the committed table names is refused and the file left as committed (the paper's tables
are rebuilt on kajman, whose evidence this checkout can lag), and the script then exits
non-zero after finishing its other outputs. R1_FORCE_TABLES=1 overrides.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "runs" / "r1_frontier.csv"
FIGS = ROOT / "paper" / "figures"
TABS = ROOT / "paper" / "tables"
# Throwaway PNGs rendered at the exact on-page size, for eyeballing legibility.
# Never a paper asset, so it lives outside the repo; override with R1_FIG_PREVIEW_DIR.
PREVIEW = Path(os.environ.get("R1_FIG_PREVIEW_DIR", tempfile.gettempdir())) / "r1_fig_preview"
FIGS.mkdir(parents=True, exist_ok=True)
TABS.mkdir(parents=True, exist_ok=True)
PREVIEW.mkdir(parents=True, exist_ok=True)

# ---- style: LNCS text width is ~12.2 cm = 4.80 in. Colours and chrome come from
# scripts/r1_palette.py, the one colour system every figure in the study draws from.
from r1_palette import (A_SEED_BAND, AXIS, C_EQ, C_MARGIN, C_PCA, C_PCAPQ, C_POOL, C_REF,
                        C_SIGN, C_STACK, FAMILY, FDE_RAMP, HOLLOW, INK2, LS_MARGIN, M_FDE,
                        MARKER, MUTED, RC_CHROME, family_of, hue_of)
from r1_table_guard import write_table

mpl.rcParams.update(dict(RC_CHROME, **{
    "font.size": 10,
    "axes.titlesize": 10,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.grid": True,
    "lines.linewidth": 1.4,
    "lines.markersize": 4.5,
}))
# The second wide checkpoint (nvidia/llama-nemoretriever-colembed-3b-v1, 3072-d), in the
# paper as of 2026-08-24 (tables and prose) but not yet in runs/r1_frontier.csv: its runs
# live on kajman. Consumers key on this constant and skip, with a printed note, while the
# ledger has no such rows -- confirm the spelling against the ledger's model column the day
# the rows land, since this name is a guess at a convention, not a fact about the artifact.
NEMORET = "nemoretriever-colembed-3b-v1"
LBL_MODEL = {"colnomic-multimodal-7b": "ColNomic (128-d)",
             "nemotron-colembed-v2-8b": "ColEmbed (4096-d)",
             "colqwen25-3b": "ColQwen (128-d)",
             NEMORET: "NemoRet (3072-d)"}


def _style(method: str) -> tuple[str, str]:
    """(hue, marker) for a ledger method name: the family's hue and marker, except the FDE
    variants, which take their ramp step and their own markers."""
    fam = family_of(method)
    if fam == "fde":
        key = next((k for k in ("fde-rs100", "fde-rs20") if method.endswith(k[3:])), "fde")
        return FDE_RAMP[key], M_FDE[key]
    return hue_of(method), MARKER.get(fam, "o")

df = pd.read_csv(CSV)
df = df[df["tag_suffix"].isna() | (df["tag_suffix"] == "")]  # native fits only

DEEP_POINTS = [500, 2000, 8000, 19000, 39600, 75000, 150000]


def deep(model: str, method: str) -> pd.DataFrame:
    """Seed-mean nDCG@10 on the vidore_v3 deep ladder for one model+method."""
    sub = df[(df.dataset == "vidore_v3") & (df.model == model) & (df.method == method)
             & df.point.isin([str(p) for p in DEEP_POINTS])]
    g = sub.groupby(sub.point.astype(int))
    out = g.agg(ndcg=("ndcg10", "mean"), lo=("ndcg10", "min"), hi=("ndcg10", "max"),
                n=("ndcg10", "size")).reset_index().sort_values("point")
    return out


def rows_at(model: str, method: str, ds: str, pt: str) -> pd.DataFrame:
    """ALL matching rows. row_at's iloc[0] silently picks one of several seeds; where a column
    is a physical quantity rather than a measurement of one run, average these instead."""
    return df[(df.dataset == ds) & (df.point == pt) & (df.model == model)
              & (df.method == method)]


def row_at(model: str, method: str, ds: str, pt: str) -> pd.Series | None:
    sub = df[(df.dataset == ds) & (df.point == pt) & (df.model == model)
             & (df.method == method)]
    return None if sub.empty else sub.iloc[0]


# ---------------------------- shared figure geometry ----------------------------
# Geometry contract with paper/main.tex: both figures are included at
# \includegraphics[width=0.95\linewidth] inside a plain `figure`, and llncs.cls sets
# \textwidth = 12.2 cm = 4.803 in, so they display 4.563 in wide. A 7.0 in canvas is
# therefore downscaled 0.652x on the page:
#     9 pt ticks -> 5.9 pt, 10.5 pt titles -> 6.8 pt, 11 pt labels -> 7.2 pt.
# Those are AT the legibility floor. Do not shrink figsize or the font sizes
# independently -- what the reader sees is (pt * 4.563 / figsize_width_in). If main.tex
# changes the 0.95, update this block and PREVIEW_DPI together.
FIG_RC = {
    "font.size": 10,
    "axes.titlesize": 10.5,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "lines.linewidth": 1.5,
}
# Renders the preview PNG at the same pixel size the PDF occupies on the page
# (4.563/7.0 * 150 dpi), so the preview is a faithful legibility check, not a flattering one.
PREVIEW_DPI = 98

# Series carry a hue (one per recipe FAMILY, fixed across every figure -- see r1_palette.py for
# the assignment and the validator record); the margin is a neutral reference (dark grey,
# dashed) and never borrows a series colour; text is ink; shading is a wash. Marker shape varies
# per family as well, so the figures survive greyscale print.
# fig_frontier's legend, in the order the families appear on the page.
FAMILIES = [(k, FAMILY[k][2], FAMILY[k][0], FAMILY[k][1])  # (key, legend label, hue, marker)
            for k in ("full", "pool", "pca", "pcapq", "sign", "eq", "rq")]
FAM_STYLE = {k: (c, m) for k, _, c, m in FAMILIES}
_family = family_of


def _save(fig, stem: str):
    """Write the paper asset (PDF, versioned) and a throwaway legibility preview (PNG)."""
    fig.savefig(FIGS / f"{stem}.pdf")
    fig.savefig(PREVIEW / f"{stem}_final_size.png", dpi=PREVIEW_DPI)


def _assert_on_canvas(ax, pts, off_frame_n=0):
    """A point outside the fixed limits is drawn but invisible, and an invisible point
    is indistinguishable from a run that was never made. Fail loudly instead."""
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    off = [(kb, y, m) for kb, y, m in pts if not (x0 <= kb <= x1 and y0 <= y <= y1)]
    if len(off) != off_frame_n:
        raise AssertionError(
            f"{ax.get_title()}: {len(off)} point(s) outside the axes, expected "
            f"{off_frame_n}. Off-canvas: {off}. Either widen the limits or add the "
            f"recipe to OFF_FRAME with a reason.")


def fig_frontier():
    annots = {  # (model, method) -> (label, offset pts, ha)
        ("colnomic-multimodal-7b", "eq3"): ("EigQ-3", (0, 8), "center"),
        ("colnomic-multimodal-7b", "bin"): ("binary", (0, -15), "center"),
        ("colnomic-multimodal-7b", "pool50"): ("pool50", (8, -3), "left"),
        ("colnomic-multimodal-7b", "pcapq64m32"): ("PCA64$\\to$PQ32", (7, -13), "left"),
        ("nemotron-colembed-v2-8b", "bin"): ("binary", (-4, 8), "right"),
        ("nemotron-colembed-v2-8b", "pcapq256m64"): ("PCA256$\\to$PQ64", (2, 9), "center"),
    }
    # Recipes knowingly left off-canvas by the zoom below, with the reason.
    OFF_FRAME = {
        ("colnomic-multimodal-7b", "pca16"),  # nDCG 0.441: collapses the y-range
        # The 12-fold-pooling degenerate control (ledger rows added 2026-07-29) sits far
        # below every real recipe on both axes: ColNomic 0.006 nDCG at 0.02 KB/page,
        # ColEmbed 0.132 at 0.47 KB/page
        ("colnomic-multimodal-7b", "pool50-50-50-50-50-50-50-50-50-50-50-50"),
        ("nemotron-colembed-v2-8b", "pool50-50-50-50-50-50-50-50-50-50-50-50"),
    }
    with plt.rc_context(FIG_RC):
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.35), sharey=True)
        drawn = {}
        for ax, model in zip(axes, ["colnomic-multimodal-7b", "nemotron-colembed-v2-8b"]):
            sub = df[(df.dataset == "mmdocir") & (df.model == model)
                     & ~df.method.str.startswith(("fde", "dense"))].copy()
            sub["kb"] = sub.bytes_page / 1024.0
            sub = sub[np.isfinite(sub.kb) & (sub.kb > 0)]
            # Cost-quality Pareto front as a light backdrop: cheaper is better, so a
            # recipe is on the front iff nothing CHEAPER scores higher -- i.e. a running
            # max swept left to right. (Sweeping from the right instead keeps only the
            # points no dearer recipe beats, which is the frontier for maximising bytes:
            # it degenerates to the single most expensive point on the ColEmbed panel.)
            pts = sub[["kb", "ndcg10"]].sort_values(["kb", "ndcg10"]).values
            mask = pts[:, 1] >= np.maximum.accumulate(pts[:, 1]) - 1e-12
            ax.plot(pts[mask, 0], pts[mask, 1], color=AXIS, lw=1.3, zorder=1)
            # rq-b is the Haar-random control for eq-b and the two land almost on top of
            # each other. Draw it hollow and ON TOP: it must stay readable exactly where
            # it beats eq (MMDocIR 19.4 KB/page: rq2 0.673 vs eq2 0.669), which is the
            # comparison the control exists to make. PCA is hollow too (r1_palette.HOLLOW):
            # it shares midnight with full and must not read as a second reference.
            fam_z = {"full": 6, "rq": 5.8, "eq": 5.5, "sign": 5, "pool": 4.8,
                     "pcapq": 4.4, "pca": 4}
            for _, r in sub.iterrows():
                fam = _family(r.method)
                col, mk = FAM_STYLE[fam]
                # pca triangles drawn a bit larger: their corners stay visible under
                # coincident markers (ColEmbed binary vs PCA-512 differ by 0.001)
                size = {"full": 170, "rq": 78, "pca": 66}.get(fam, 52)
                if fam in HOLLOW:
                    ax.scatter([r.kb], [r.ndcg10], marker=mk, s=size, facecolors="none",
                               edgecolors=col, linewidths=1.3, zorder=fam_z[fam])
                else:
                    ax.scatter([r.kb], [r.ndcg10], marker=mk, s=size,
                               color=col, edgecolors="white", linewidths=0.7,
                               zorder=fam_z.get(fam, 4))
                key = (model, r.method)
                if key in annots:
                    lbl, off, ha = annots[key]
                    ax.annotate(lbl, (r.kb, r.ndcg10), textcoords="offset points",
                                xytext=off, ha=ha, va="center", fontsize=9,
                                color=INK2, zorder=7)
            drawn[ax] = ([(r.kb, r.ndcg10, r.method) for _, r in sub.iterrows()],
                         sum((model, r.method) in OFF_FRAME for _, r in sub.iterrows()))
            ax.set_xscale("log")
            ax.set_title(LBL_MODEL[model])
            ax.set_ylim(0.578, 0.732)
            ax.set_yticks([0.60, 0.65, 0.70])
        axes[0].set_xlim(4.6, 110)
        axes[0].set_xticks([5, 10, 20, 40, 80])
        axes[0].set_xticklabels(["5", "10", "20", "40", "80"])
        axes[1].set_xlim(11, 3000)
        axes[1].set_xticks([20, 60, 200, 600, 2000])
        axes[1].set_xticklabels(["20", "60", "200", "600", "2000"])
        for ax in axes:
            ax.tick_params(axis="x", which="minor", bottom=False)
        axes[0].set_ylabel("nDCG@10")
        for ax, (pts_ax, n_off) in drawn.items():
            _assert_on_canvas(ax, pts_ax, n_off)
        handles = [mpl.lines.Line2D([], [], ls="", marker=m, color=c,
                                    markersize=9 if k == "full" else 6.5,
                                    markerfacecolor="none" if k in HOLLOW else c,
                                    markeredgecolor=c if k in HOLLOW else "white",
                                    markeredgewidth=1.3 if k in HOLLOW else 0.7, label=lbl)
                   for k, lbl, c, m in FAMILIES]
        axes[1].legend(handles=handles, loc="lower right", frameon=False, ncol=2,
                       borderpad=0.1, handletextpad=0.15, columnspacing=0.7,
                       labelspacing=0.28, borderaxespad=0.15)
        fig.supxlabel("index size (KB/page, log scale)", fontsize=11, y=0.02)
        fig.tight_layout(pad=0.35, rect=(0, 0.055, 1, 1))
        _save(fig, "fig_frontier")
        plt.close(fig)


# ==================== Figure 1 (paper): deficit vs corpus size ====================
def fig_deficit():
    """Figure `fig:deficit` in the paper (Sec. 6, "Size does not move tolerance"): compression
    DEFICIT (full - compressed nDCG@10) against corpus size on the 92-query size sweep, with
    the certification margin drawn as a horizontal rule. Deficit rather than absolute quality
    is the point -- absolute quality falls steeply with pool size (0.89 -> 0.65 for ColNomic)
    and would hide the flat gaps that carry the claim.

    Included at width=\\linewidth, so a 7.0 in canvas is downscaled 0.686x on the page; the
    fonts in FIG_RC are already at the legibility floor after that downscale, so do not shrink
    figsize or the fonts alone.

    Layout: each panel's legend sits ABOVE its axes and carries the panel title as its own
    title, so no legend ever lands on data whatever the ladder does, and no strip of the
    y-range is reserved for it (the previous layout kept -0.036..-0.012 empty for a 2x2
    in-plot legend, a third of the axes height showing nothing). The margin is labelled once,
    at the right of the last panel, whose ladder ends earliest and leaves that corner empty
    (ColEmbed's at 40k today; NemoRet's at 19k once its panel exists).

    The NemoRet panel draws itself the day runs/r1_frontier.csv gains rows for NEMORET;
    until then the figure is the two-panel layout, unchanged. When the rows land: confirm
    NEMORET and the method names against the ledger, re-check ylim against the PCA-384
    deficits (_assert_on_canvas turns a silently clipped point into a failure), and treat
    any NemoRet row at 39600 with suspicion -- Table 1 says its sweep ends at 19k and 40k is
    the high-power set, a different query set than this figure's 92. The caption in
    paper/main.tex must gain the third panel in the same commit, and the page budget is
    zero: a third panel divides the canvas, which is free, but a longer caption is not."""
    PANELS = [  # hue and marker are the family's, from r1_palette (one meaning per hue)
        ("ColNomic (128-d)", "colnomic-multimodal-7b", [
            ("pool50", "pool50 (2$\\times$)", C_POOL, MARKER["pool"]),
            ("eq3", "EigQ-3 (2.7$\\times$)", C_EQ, MARKER["eq"]),
            ("bin", "binary (8$\\times$)", C_SIGN, MARKER["sign"]),
            ("stack-pool50-pca64-m16", "3-op stack (14$\\times$)", C_STACK, MARKER["stack"]),
        ]),
        ("ColEmbed (4096-d)", "nemotron-colembed-v2-8b", [
            ("pool50", "pool50 (2$\\times$)", C_POOL, MARKER["pool"]),
            ("bin", "binary (8$\\times$)", C_SIGN, MARKER["sign"]),
            ("pcapq256m64", "PCA$\\to$PQ (62$\\times$)", C_PCAPQ, MARKER["pcapq"]),
            ("stack-pool50-pca256-m64", "3-op stack (124$\\times$)", C_STACK, MARKER["stack"]),
        ]),
        # The second wide checkpoint: binary is its certified headline, PCA-384 the
        # byte-matched control that certifies nowhere (3072 int8 B/token over 384 is 8x for
        # both), pool50 the parallel to the other panels if it was swept at all.
        (LBL_MODEL[NEMORET], NEMORET, [
            ("pool50", "pool50 (2$\\times$)", C_POOL, MARKER["pool"]),
            ("bin", "binary (8$\\times$)", C_SIGN, MARKER["sign"]),
            ("pca384", "PCA-384 (8$\\times$)", C_PCA, MARKER["pca"]),
        ]),
    ]
    MARGIN = 0.01
    on_ladder = df[(df.dataset == "vidore_v3")
                   & df.point.isin([str(p) for p in DEEP_POINTS])]
    present = [p for p in PANELS if not on_ladder[on_ladder.model == p[1]].empty]
    for title, model, _ in PANELS:
        if not any(model == q[1] for q in present):
            print(f"fig_deficit: no ladder rows for {model}; {title} panel not drawn")
    rc = dict(FIG_RC, **{"legend.title_fontsize": FIG_RC["axes.titlesize"]})
    with plt.rc_context(rc):
        # 7.0 x 1.85 in, the same canvas as before the legends moved out of the axes, so the
        # figure costs the 12-page body exactly what it did (1.27 in on the page). A third
        # panel divides the width rather than adding height, so it costs the body nothing.
        # What it does cost is horizontal room: at ~1.95 in per panel the 2x2 legends and
        # the 19k/40k tick pair collide at the two-panel metrics, so three-panel mode
        # tightens the legends, drops "3-op " from the stack label, and staggers the 40k
        # tick label a line down. None of it touches the two-panel rendering.
        three = len(present) >= 3
        fig, axes = plt.subplots(1, len(present), figsize=(7.0, 1.85), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, (title, model, recipes) in zip(axes, present):
            ax.axhspan(MARGIN, 0.06, color=MUTED, alpha=0.10, linewidth=0, zorder=0.5)
            ax.axhline(MARGIN, color=C_MARGIN, lw=1.0, ls=LS_MARGIN, zorder=2)
            ax.axhline(0.0, color=AXIS, lw=0.8, zorder=1)
            pts = []
            for meth, lbl, col, mk in recipes:
                sub = df[(df.dataset == "vidore_v3") & (df.model == model)
                         & (df.method == meth)
                         & df.point.isin([str(p) for p in DEEP_POINTS])]
                if sub.empty:
                    print(f"fig_deficit: no ladder rows for {model}/{meth}; series dropped")
                    continue
                g = (sub.groupby(sub.point.astype(int)).mean_diff.mean()
                     .reset_index().sort_values("point"))
                # filled marker with a white ring, so it stays legible where lines cross;
                # PCA hollow, as in every other figure (r1_palette.HOLLOW)
                hollow = family_of(meth) in HOLLOW
                if three:  # "stack (124x)" reads; the "3-op" is in the caption and text
                    lbl = lbl.replace("3-op ", "")
                ax.plot(g.point, g.mean_diff, color=col, marker=mk, label=lbl,
                        markerfacecolor="none" if hollow else col,
                        markeredgecolor=col if hollow else "white",
                        markeredgewidth=1.3 if hollow else 0.9, markersize=5.2,
                        zorder=3)
                pts += [(x, y, meth) for x, y in zip(g.point, g.mean_diff)]
            ax.set_xscale("log")
            ax.set_xlim(390, 210000)
            ax.set_xticks([500, 2000, 8000, 19000, 40000, 150000])
            ax.set_xticklabels(["0.5k", "2k", "8k", "19k", "40k", "150k"])
            ax.tick_params(axis="x", which="minor", bottom=False)
            if three:  # 19k and 40k touch at ~1.95 in panels; stagger, don't shrink
                ax.xaxis.get_major_ticks()[4].set_pad(11)
            ax.set_ylim(-0.0135, 0.0335)
            ax.set_yticks([-0.01, 0.0, 0.01, 0.02, 0.03])
            _assert_on_canvas(ax, pts)
            ax.legend(title=title, frameon=False, loc="lower center",
                      bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8.5,
                      borderpad=0.0, handlelength=1.2 if three else 1.5,
                      handletextpad=0.3 if three else 0.4,
                      columnspacing=0.8 if three else 1.2, labelspacing=0.25,
                      borderaxespad=0.15)
        for ax in axes[1:]:
            ax.tick_params(labelleft=False)
        axes[0].set_ylabel("deficit\n(nDCG@10)")
        # Short on purpose: at 8.5 pt "margin delta = 0.01" reaches left to ~40k and lands on
        # the stack's 40k marker; "margin delta" ends at ~60k. The caption gives the value.
        axes[-1].annotate("margin $\\delta$", (200000, MARGIN + 0.0012), fontsize=8.5,
                          color=INK2, ha="right", va="bottom", zorder=4)
        fig.supxlabel("corpus size (pages, log scale)", fontsize=FIG_RC["axes.labelsize"],
                      y=0.012)
        # Manual margins: tight_layout does not see legends anchored outside the axes.
        # top leaves 0.49 in for legend title + two rows; bottom 0.39 in for ticks + xlabel,
        # except in three-panel mode, where the staggered 40k label needs its own line.
        fig.subplots_adjust(left=0.128, right=0.992, top=0.735,
                            bottom=0.26 if three else 0.21, wspace=0.07)
        _save(fig, "fig_deficit")
        plt.close(fig)


# ============================ Figure 2: scale trajectories ============================
def fig_scale():
    fig, axes = plt.subplots(1, 2, figsize=(4.8, 1.95), sharey=True)
    panels = [("colnomic-multimodal-7b", axes[0]), ("nemotron-colembed-v2-8b", axes[1])]
    for model, ax in panels:
        for meth, lbl in [("full", "full"), ("pool50", "pool50 (2x)"), ("bin", "binary (8x)")]:
            d = deep(model, meth)
            col, mk = _style(meth)
            if meth == "full":
                # the uncompressed run is the reference in every panel of every figure: a
                # dashed midnight line, no marker (as in the FDE panels), so nothing else
                # competes with the recipes' markers
                ax.plot(d.point, d.ndcg, color=C_REF, ls="--", lw=1.2, label=lbl, zorder=2.5)
            else:
                # filled marker with a white ring, so it stays legible where lines cross
                ax.plot(d.point, d.ndcg, color=col, marker=mk, label=lbl,
                        markeredgecolor="white", markeredgewidth=0.8)
            ax.fill_between(d.point, d.lo, d.hi, color=col, alpha=A_SEED_BAND, linewidth=0)
        ax.set_xscale("log")
        ax.set_title(LBL_MODEL[model], fontsize=10)
        ax.set_xlabel("corpus size (pages, log)")
        ax.set_xticks([500, 2000, 8000, 19000, 40000, 150000])
        ax.set_xticklabels(["0.5k", "2k", "8k", "19k", "40k", "150k"])
        ax.tick_params(axis="x", which="minor", bottom=False)
    axes[0].set_ylabel("nDCG@10")
    axes[0].legend(frameon=False, loc="lower left")
    fig.tight_layout(pad=0.4)
    fig.savefig(FIGS / "fig_scale.pdf")
    plt.close(fig)


# ============================== Figure 3: FDE collapse ===============================
def fig_fde():
    fig, axes = plt.subplots(1, 2, figsize=(4.8, 1.95), sharey=True)
    cfg = {"nemotron-colembed-v2-8b": "fde-r16k5p64", "colnomic-multimodal-7b": "fde-r8k4p0"}
    for model, ax in [("nemotron-colembed-v2-8b", axes[0]), ("colnomic-multimodal-7b", axes[1])]:
        base = cfg[model]
        d = deep(model, "full")
        ax.plot(d.point, d.ndcg, color=C_REF, ls="--", lw=1.0, label="full (ref.)")
        for suff, key, lbl in [("", "fde", "FDE only"),
                               ("-rs20", "fde-rs20", "FDE→rescore-20"),
                               ("-rs100", "fde-rs100", "FDE→rescore-100")]:
            d = deep(model, base + suff)
            if d.empty:
                continue
            ax.plot(d.point, d.ndcg, color=FDE_RAMP[key], marker=M_FDE[key],
                    label=lbl, markeredgecolor="white", markeredgewidth=0.8)
            ax.fill_between(d.point, d.lo, d.hi, color=FDE_RAMP[key], alpha=A_SEED_BAND,
                            linewidth=0)
        ax.set_xscale("log")
        ax.set_title(LBL_MODEL[model], fontsize=10)
        ax.set_xlabel("corpus size (pages, log)")
        ax.set_xticks([500, 2000, 8000, 19000, 150000])
        ax.set_xticklabels(["0.5k", "2k", "8k", "19k", "150k"])
        ax.tick_params(axis="x", which="minor", bottom=False)
        ax.set_ylim(0, 0.95)
    axes[0].set_ylabel("nDCG@10")
    axes[0].legend(frameon=False, loc="lower left", fontsize=6.5)
    fig.tight_layout(pad=0.4)
    fig.savefig(FIGS / "fig_fde.pdf")
    plt.close(fig)



# ==================== Figure 2: scale + FDE trajectories ====================
def fig_trajectories():
    """Deep-ladder trajectories, 1x4: conventional recipes for ColNomic (a) and ColEmbed
    (b), then FDE for ColEmbed (c) and ColNomic (d) -- note the model order flips between
    the pairs, matching the caption in main.tex. Wide and short so the row costs little
    vertical space at 0.95\\linewidth."""
    with plt.rc_context(FIG_RC):
        fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.4))
        ax1, ax2, ax3, ax4 = axes
        ax2.sharey(ax1)
        ax4.sharey(ax3)
        for model, ax in [("colnomic-multimodal-7b", ax1), ("nemotron-colembed-v2-8b", ax2)]:
            meths = [("full", "full"), ("pool50", "pool50 (2$\\times$)"),
                     ("bin", "binary (8$\\times$)")]
            if model == "colnomic-multimodal-7b":
                meths.append(("eq3", "EigQ-3 (2.7$\\times$)"))
            for meth, lbl in meths:
                d = deep(model, meth)
                if d.empty:
                    continue
                col, mk = _style(meth)
                if meth == "full":
                    # the reference, dashed and unmarked as in panels (c)/(d)
                    ax.plot(d.point, d.ndcg, color=C_REF, ls="--", lw=1.2, label=lbl,
                            zorder=2.5)
                else:
                    # filled marker with a white ring, so it stays legible where lines cross
                    ax.plot(d.point, d.ndcg, color=col, marker=mk, label=lbl,
                            markeredgecolor="white", markeredgewidth=0.8, markersize=4.6)
                ax.fill_between(d.point, d.lo, d.hi, color=col, alpha=A_SEED_BAND,
                                linewidth=0)
        ax1.set_title("ColNomic (128-d)")
        ax2.set_title("ColEmbed (4096-d)")
        ax1.set_ylim(0.575, 0.94)
        ax1.set_yticks([0.65, 0.75, 0.85])
        cfg = {"nemotron-colembed-v2-8b": "fde-r16k5p64", "colnomic-multimodal-7b": "fde-r8k4p0"}
        for model, ax in [("nemotron-colembed-v2-8b", ax3), ("colnomic-multimodal-7b", ax4)]:
            base = cfg[model]
            d = deep(model, "full")
            ax.plot(d.point, d.ndcg, color=C_REF, ls="--", lw=1.2, label="full (ref.)")
            for suff, key, lbl in [("", "fde", "FDE only"), ("-rs20", "fde-rs20", "FDE$\\to$rs20"),
                                   ("-rs100", "fde-rs100", "FDE$\\to$rs100")]:
                d = deep(model, base + suff)
                if d.empty:
                    continue
                ax.plot(d.point, d.ndcg, color=FDE_RAMP[key], marker=M_FDE[key],
                        label=lbl, markeredgecolor="white", markeredgewidth=0.8,
                        markersize=4.6)
                ax.fill_between(d.point, d.lo, d.hi, color=FDE_RAMP[key], alpha=A_SEED_BAND,
                                linewidth=0)
        ax3.set_title("ColEmbed: FDE")
        ax4.set_title("ColNomic: FDE")
        ax3.set_ylim(0, 0.97)
        ax3.set_yticks([0, 0.3, 0.6, 0.9])
        for ax in axes:
            ax.set_xscale("log")
            ax.set_xlim(390, 210000)
            ax.set_xticks([500, 8000, 150000])
            ax.set_xticklabels(["0.5k", "8k", "150k"])
            ax.tick_params(axis="x", which="minor", bottom=False)
        for ax in (ax2, ax4):
            ax.tick_params(labelleft=False)
        ax1.set_ylabel("nDCG@10")
        leg_kw = dict(frameon=False, fontsize=8.5, borderpad=0.1, handlelength=1.5,
                      handletextpad=0.3, labelspacing=0.25, borderaxespad=0.15)
        # Each legend lists ONLY its own panel's series. ax1 carries eq-3 and ax2 does not
        # (ColEmbed has no eq3 rows), so borrowing ax1's handles for ax2 would advertise a
        # curve that panel lacks -- and imply eq was run on the 4096-d encoder.
        # Both hosts have whitespace at the bottom: ColNomic's curves stay >= 0.65 and
        # ColNomic-FDE's >= 0.45. Re-check if the ladder data changes.
        ax1.legend(loc="lower left", **leg_kw)
        ax4.legend(loc="lower left", **leg_kw)
        fig.supxlabel("corpus size (pages, log scale)", fontsize=11, y=0.02)
        fig.tight_layout(pad=0.35, rect=(0, 0.06, 1, 1))
        _save(fig, "fig_trajectories")
        plt.close(fig)

# ================================ Tables =================================
def fmt(x, p=3):
    return f"{x:.{p}f}"


def tab_production():
    """Money table: per model, full vs recommended recipes on the PUBLIC corpora
    (ViDoRe wide 2,419-q tier at 19k and deep 92-q ladder at 19k). Latency columns
    are measured on the public 500-page ViDoRe index (vid500)."""
    rows = []
    # This spec had drifted from the shipped table: it omitted the four EigQ rows the paper's
    # production recommendation actually rests on, and carried ColQwen, which Sec. 7 does not
    # discuss and which costs two lines on a page with none to spare. Regenerating with the old
    # spec would therefore have deleted three recommended recipes. Rebuilt to match the paper.
    spec = [
        ("colnomic-multimodal-7b", "ColNomic-7B (Apache-2.0)",
         [("full", "full", 1), ("pool50", "pool50 (2$\\times$)", 2),
          ("eq3", "EigQ-3 (2.7$\\times$)", 2.7), ("eq2", "EigQ-2 (4$\\times$)", 4),
          ("eq1", "EigQ-1 (8$\\times$)\\textsuperscript{n}", 8),
          ("bin", "binary (8$\\times$)", 8)]),
        ("nemotron-colembed-v2-8b", "ColEmbed-8B (CC-BY-NC)",
         [("full", "full", 1), ("bin", "binary (8$\\times$)", 8),
          ("pcapq256m64", "PCA256$\\to$PQ64 (62$\\times$)", 62),
          ("stack-pool50-pca256-m64", "full stack (124$\\times$)", 124)]),
    ]
    # (The per-run latency JSONs under runs/r1_latency were loaded here and never read; the
    # timings come from the ledger below, which carries the same numbers.)
    for model, mlabel, methods in spec:
        for i, (meth, rlabel, ratio) in enumerate(methods):
            # The 2,419-query tier at 19k is keyed "all" for most recipes but "wide19k" for the
            # EigQ family, which was added to the ledger later. They are the same pool, the same
            # queries and the same size; only the label differs. Looking up "all" alone silently
            # rendered three recommended recipes as "--".
            # (`or` is unusable here: row_at returns a pandas Series, whose truth value raises.)
            wide = row_at(model, meth, "vidore_v3", "all")
            if wide is None:
                wide = row_at(model, meth, "vidore_v3", "wide19k")
            v = deep(model, meth)
            v19 = v[v.point == 19000].ndcg.iloc[0] if not v.empty else float("nan")
            # Bytes AND timings both come from the public 500-page ViDoRe index, which is what
            # the caption claims. This used to read an in-domain proprietary index instead; that
            # index is gone, and its rows never carried latency anyway, so the path could only
            # have produced "--". Bytes/page depends on tokens/page and so is corpus-specific:
            # the one cell it actually changed is ColEmbed full, 3,050 on the old index against
            # 3,045 here.
            v500 = rows_at(model, meth, "vidore_v3", "500")
            if v500.empty:
                raise SystemExit(f"no public 500-page row for {model}/{meth}; refusing to fall "
                                 "back to another index for a column the caption attributes to "
                                 "ViDoRe-500")
            # bytes/page is a SEED MEAN, like every other quantity in this table (see deep()).
            # 59 of the 91 (model, method) pairs at this point disagree across their three
            # seeds -- ColEmbed full spans 3,043-3,045 KB -- so taking iloc[0] published
            # whichever seed the CSV happened to list first.
            kb = float(v500.bytes_page.mean()) / 1024.0
            # LNCS house style throughout the paper is 150{,}000, not 150,000: a bare comma in
            # text mode picks up a spurious space. Emit the braced form so a regeneration does
            # not quietly restyle the table away from the prose around it.
            def thou(x):
                return f"{x:,.0f}".replace(",", "{,}")
            wtxt = f"{wide.ndcg10:.3f}" if wide is not None else "--"
            vtxt = f"{v19:.3f}" if np.isfinite(v19) else "--"
            # Latency is measured on one seed only, so take the timed row rather than a mean
            # over mostly-NaN values -- and say so if more than one carries a timing.
            timed = v500[v500.median_ms_gpu.notna() | v500.median_ms_cpu.notna()]
            if len(timed) > 1:
                raise SystemExit(f"{model}/{meth} has {len(timed)} timed rows at vidore_v3/500; "
                                 "the table shows one, so pick deliberately")
            gpu = f"{timed.iloc[0].median_ms_gpu:.1f}" if len(timed) and np.isfinite(
                timed.iloc[0].median_ms_gpu) else "--"
            cpu = thou(timed.iloc[0].median_ms_cpu) if len(timed) and np.isfinite(
                timed.iloc[0].median_ms_cpu) else "--"
            first = f"\\multirow{{{len(methods)}}}{{*}}{{{mlabel}}}" if i == 0 else ""
            rows.append(f"{first} & {rlabel} & {wtxt} & {thou(kb)} \\\\")
        rows.append("\\midrule")
    body = "\n".join(rows[:-1])
    return write_table(TABS / "production.tex",
        # ONE header row. The second row (Wide-19k / Deep-19k / GPU / CPU) plus its two
        # \cmidrules cost ~1.5 typeset lines on a page that had none to spare; the column
        # meanings now live in the caption instead. No data cell changed.
        "\\begin{tabular}{@{}llcr@{}}\n\\toprule\n"
        "Model (license) & Recipe (ratio) & nDCG@10 & KB/page \\\\\n\\midrule\n"
        + body + "\n\\bottomrule\n\\end{tabular}\n")


def tab_cert():
    """Largest certified non-inferior recipe per model x corpus, derived from ledger."""
    raise SystemExit(
        "tab_cert is superseded by scripts/r1_gen_cert_table.py and must not run: it filters only fde/dense, so it publishes the rq-b control as a certified recipe.\n"
        "Run `python scripts/r1_gen_cert_table.py` instead."
    )
    nice = {"bin": "binary", "pca512": "PCA-512", "pool25": "pool25",
            "pool50": "pool50", "pool50-50": "pool50-50", "pool33": "pool33"}
    corpora = [("mmdocir", "all", "MMDocIR (1{,}658 q)"),
               ("vidore_v3", "all", "ViDoRe wide, 19k (2{,}419 q)"),
               ("vidore_v3", "wide40k", "ViDoRe wide, 40k (2{,}419 q)"),
               ("vidore_v3", "wide150k", "ViDoRe wide, 150k (2{,}419 q)")]
    models = [("nemotron-colembed-v2-8b", "ColEmbed"),
              ("colnomic-multimodal-7b", "ColNomic"),
              ("colqwen25-3b", "ColQwen")]
    print("\n== certification derivation (check vs report §3) ==")
    lines = []
    for ds, pt, clabel in corpora:
        cells = []
        for model, mlabel in models:
            sub = df[(df.dataset == ds) & (df.point == pt) & (df.model == model)
                     & ~df.method.str.startswith(("fde", "dense"))]
            if sub.empty or sub[sub.method == "full"].bytes_page.empty:
                cells.append("--")
                continue
            fb = sub[sub.method == "full"].bytes_page.iloc[0]
            cert = sub[(sub.noninferior == True) & (sub.method != "full")].copy()  # noqa: E712
            cert["ratio"] = fb / cert.bytes_page
            cert = cert.sort_values("ratio", ascending=False)
            if cert.empty:
                cells.append("none")
            else:
                best = cert.iloc[0]
                n_extra = len(cert) - 1
                cell = f"{nice.get(best.method, best.method)} ({best.ratio:.0f}$\\times$)"
                if n_extra:
                    cell += f" {{\\scriptsize(+{n_extra})}}"
                cells.append(cell)
            print(f"{clabel:28s} {mlabel:9s} certified: "
                  + (", ".join(f"{r.method}({r.ratio:.0f}x)" for r in cert.head(4).itertuples())
                     or "none"))
        lines.append(f"{clabel} & " + " & ".join(cells) + " \\\\")
    (TABS / "cert.tex").write_text(
        "\\begin{tabular}{@{}llll@{}}\n\\toprule\n"
        "Corpus (queries) & ColEmbed (4096-d) & ColNomic (128-d) & ColQwen (128-d) \\\\\n"
        "\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")


def tab_interaction():
    """Pre-registered scale x compression interaction slopes (R1_REPORT SS2 table —
    computed by bench.mvcomp.knee scale_interaction on kajman; constants carried)."""
    raise SystemExit(
        "tab_interaction is superseded by scripts/r1_gen_interaction.py and must not run: it emits hardcoded slopes and p-values that the committed artifact contradicts.\n"
        "Run `python scripts/r1_gen_interaction.py` instead."
    )
    # upper95 = one-sided 95% t-upper bound on the per-query mean slope (full range),
    # from scripts/r1_external_review.py (kajman, runs/external_review_analysis.log)
    rows = [
        ("ColNomic", "binary", "8", "+0.0001", "+0.0023", "0.91", "flat"),
        ("ColNomic", "PCA-64", "2", "$-0.0001$", "+0.0023", "0.96", "flat"),
        ("ColNomic", "PCA-64$\\to$PQ-32", "4", "$-0.0014$", "+0.0014", "0.12", "flat"),
        ("ColNomic", "pool50", "2", "$-0.0016$", "+0.0003", "0.003\\tnote{a}", "flat (n.s.\\ at query level)"),
        ("ColNomic", "pool50$\\to$PCA-64$\\to$PQ-16", "14", "+0.0019", "+0.0043", "0.079", "flat (n.s.)"),
        ("ColEmbed", "binary", "8", "+0.0012", "+0.0032", "0.15", "flat"),
        ("ColEmbed", "PCA-256$\\to$PQ-64", "62", "+0.0023", "+0.0058", "0.091", "flat (n.s.)"),
        ("ColEmbed", "pool50", "2", "+0.0006", "+0.0013", "0.29", "flat"),
        ("ColQwen", "binary", "8", "+0.0018", "+0.0064", "0.38", "flat\\tnote{b}"),
    ]
    body = "\n".join(f"{m} & {meth} & {r}$\\times$ & {s} & {u} & {p} & {v} \\\\"
                     for m, meth, r, s, u, p, v in rows)
    (TABS / "interaction.tex").write_text(
        "\\begin{tabular}{@{}llrrrrl@{}}\n\\toprule\n"
        "Model & Method & Ratio & Slope & Upper95 & $p$ (perm.) & Verdict \\\\\n\\midrule\n"
        + body + "\n\\bottomrule\n\\end{tabular}\n")


def tab_crossfit():
    """Cross-fit matrix from ledger tag_suffix ft-* rows."""
    full_df = pd.read_csv(CSV)
    spec = [("nemotron-colembed-v2-8b", "pca256", "ColEmbed PCA-256"),
            ("colnomic-multimodal-7b", "pca64", "ColNomic PCA-64")]
    evals = [("vidore_v3", "19000", "ViDoRe-19k"), ("mmdocir", "all", "MMDocIR")]
    fits = [("ft-vid19k", "ViDoRe fit"), ("ft-mmdocir", "MMDocIR fit")]
    lines = []
    print("\n== cross-fit derivation (check vs report §6a) ==")
    for model, meth, mlabel in spec:
        native = {}
        for ds, pt, dlabel in evals:
            sub = full_df[(full_df.dataset == ds) & (full_df.point == pt)
                          & (full_df.model == model) & (full_df.method == meth)
                          & (full_df.tag_suffix.isna() | (full_df.tag_suffix == ""))]
            if ds == "vidore_v3":
                sub = sub[sub.seed == "s0"]
            native[dlabel] = sub.ndcg10.mean() if not sub.empty else np.nan
        row = [f"{mlabel} (native)"] + [fmt(native[d]) if np.isfinite(native[d]) else "--"
                                        for _, _, d in evals]
        lines.append(" & ".join(row) + " \\\\")
        for ft, flabel in fits:
            cells = []
            for ds, pt, dlabel in evals:
                sub = full_df[(full_df.dataset == ds) & (full_df.point == pt)
                              & (full_df.model == model) & (full_df.method == meth)
                              & (full_df.tag_suffix == ft)]
                if sub.empty or not np.isfinite(native[dlabel]):
                    cells.append("--")
                else:
                    delta = sub.ndcg10.mean() - native[dlabel]
                    cells.append(f"${delta:+.3f}$" if abs(delta) > 5e-4 else "$\\pm 0.000$")
            lines.append(f"\\quad {flabel} & " + " & ".join(cells) + " \\\\")
            print(mlabel, flabel, cells)
        lines.append("\\midrule")
    body = "\n".join(lines[:-1])
    return write_table(TABS / "crossfit.tex",
        "\\begin{tabular}{@{}lcc@{}}\n\\toprule\n"
        "Basis & ViDoRe-19k & MMDocIR \\\\\n\\midrule\n"
        + body + "\n\\bottomrule\n\\end{tabular}\n")


def tab_numbers():
    """Per-number macros for load-bearing prose numbers. CSV-derived where possible;
    constants carry provenance comments. Rendered digits are identical to the prior
    hand-typed values, so substituting the macros does not change layout."""
    raise SystemExit(
        "tab_numbers is superseded by (the macros are hand-curated in paper/tables/numbers.tex) and must not run: it overwrites numbers.tex, deleting the macros the paper uses and reintroducing the proprietary-corpus *Cz names that file forbids.\n"
        "Run `python (the macros are hand-curated in paper/tables/numbers.tex)` instead."
    )
    def g(model, method, ds='vidore_v3', pt='all'):
        sub = df[(df.dataset == ds) & (df.point == pt) & (df.model == model)
                 & (df.method == method)]
        return float(sub.ndcg10.mean())

    cn_full = g("colnomic-multimodal-7b", "full")
    ce_full = g("nemotron-colembed-v2-8b", "full")
    ce_stack = g("nemotron-colembed-v2-8b", "stack-pool50-pca256-m64")
    cn150_full = deep("colnomic-multimodal-7b", "full")
    cn150_rs = deep("colnomic-multimodal-7b", "fde-r8k4p0-rs100")
    macros = {
        "cnFullCz": f"{cn_full:.3f}",
        "ceFullCz": f"{ce_full:.3f}",
        "cnPoolCz": f"{g('colnomic-multimodal-7b', 'pool50'):.3f}",
        "cnBinCz": f"{g('colnomic-multimodal-7b', 'bin'):.3f}",
        "cePqCz": f"{g('nemotron-colembed-v2-8b', 'pcapq256m64'):.3f}",
        "ceStackCz": f"{ce_stack:.3f}",
        "stackRet": f"{100*ce_stack/ce_full:.1f}",  # 98.8 (in-domain)
        "stackRetVid": (lambda d_s, d_f: f"{100*d_s[d_s.point==19000].ndcg.iloc[0]/d_f[d_f.point==19000].ndcg.iloc[0]:.1f}")(
            deep("nemotron-colembed-v2-8b", "stack-pool50-pca256-m64"), deep("nemotron-colembed-v2-8b", "full")),
        "rerankVidK": f"{g('colnomic-multimodal-7b', 'dense_rerank', 'vidore_v3', '19000'):.4f}",
        "denseVidK": f"{g('colnomic-multimodal-7b', 'dense', 'vidore_v3', '19000'):.3f}",
        "ceFullVidKf": f"{g('nemotron-colembed-v2-8b', 'full', 'vidore_v3', '19000'):.4f}",
        "cnRsRet": f"{100*cn150_rs[cn150_rs.point==150000].ndcg.iloc[0]/cn150_full[cn150_full.point==150000].ndcg.iloc[0]:.1f}",  # 99.6
    }
    out = "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items())
    (TABS / "numbers.tex").write_text(out)
    print("\n== numbers.tex ==\n" + out)


if __name__ == "__main__":
    # fig_deficit() is NOT called: it left main.tex on 2026-07-29 and the paper's one figure
    # is fig_doseresp, built by scripts/r1_gen_doseresp_fig.py. Kept above because the ledger
    # still supports it, but regenerating it would only produce an unused file.
    # tab_cert, tab_interaction and tab_numbers are NOT called: each is a tombstone that
    # raises SystemExit pointing at its superseding generator (r1_gen_cert_table.py,
    # r1_gen_interaction.py, and the hand-curated paper/tables/numbers.tex). Calling them
    # here meant this script could never run to completion.
    # fig_deficit is back in the paper (fig:deficit, Sec. 6) as of 2026-08-18; the other paper
    # figure, fig_doseresp, is built by scripts/r1_gen_doseresp_fig.py.
    fig_deficit()
    fig_frontier()
    fig_scale()
    fig_fde()
    fig_trajectories()
    # Each table writer reports whether it wrote or was refused (see r1_table_guard). A
    # refusal is not an error in the other outputs, so they all still run; it is an error
    # in the exit status, so `r1_paper_assets.py && <commit>` cannot treat a partially
    # regenerated asset set as a complete one.
    kept = [name for name, wrote in (
        ("production.tex", tab_production()), ("crossfit.tex", tab_crossfit())) if not wrote]
    print("done ->", FIGS, TABS)
    if kept:
        raise SystemExit(f"{len(kept)} table(s) left as committed: {', '.join(kept)} -- "
                         "see the REFUSED lines above")
