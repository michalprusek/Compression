"""Plot the truncation dose-response: compression tolerance against usable width.

Reads runs/r1_cert/doseresp.json (written by scripts/r1_gen_doseresp.py) and the native
encoders' usable widths from runs/r1_cert/spectrum.json, so the figure and Table 2 cannot
drift apart and neither needs the run tree.

What the figure has to show, in order of importance:
  1. tolerance falls MONOTONICALLY as usable width rises -- the shape of a dose-response,
     which is what makes the truncation a manipulation rather than a correlation;
  2. WHERE it crosses the margin, because "the regime boundary" is otherwise just an
     assertion about two bins whose edge nobody located;
  3. that the crossing sits just BELOW the band the native 128-d checkpoints occupy, which
     is the link between this one-checkpoint sweep and the four-checkpoint claim.

Everything else is chrome. The y axis is linear and starts at zero: a log axis would flatter
the curve by hiding how flat the wide end is, and the margin is an absolute quantity.

    python scripts/r1_gen_doseresp_fig.py
"""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

ART = Path("runs/r1_cert/doseresp.json")
SPECTRUM = Path("runs/r1_cert/spectrum.json")
USABLE = Path("runs/r1_cert/usable_width.json")
LEDGER = Path("runs/r1_frontier.csv")
OUT = Path("paper/figures/fig_doseresp.pdf")

# PCA-reduced representations, plotted as OFF-CURVE points. Without them the figure reads as a law
# relating usable width to tolerance, which is more than the paper claims and more than is true:
# PCA-128 sits at essentially the same usable width as the prefix-256 rung and tolerates more than
# twice as much. Usable width orders tolerance within a family of representations, not across them,
# and a figure that hides that is the wrong figure.
CONTRAST = [("nemotron-colembed-v2-8b-pca128", "pca128", "bin-pca128", "PCA-128"),
            ("nemotron-colembed-v2-8b-pca192", "pca192", "bin-pca192", "PCA-192")]

# Geometry contract with paper/main.tex: included at width=0.93\linewidth inside a `figure`, and
# llncs sets \textwidth = 12.2 cm = 4.803 in, so the figure displays 4.467 in wide. The canvas
# below matches that exactly, which keeps the scale factor at 1:1 and makes the point sizes here
# literally what the reader sees. The paper needed ~1.5 lines back and this was the only place
# left that could give them without losing a result; taking it from the canvas rather than from
# \linewidth is what keeps the 8 pt labels at 8 pt instead of shrinking them to 7.4.
# If main.tex changes the 0.93, change the figsize below by the same factor.
RC = {
    "font.size": 8,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "pdf.fonttype": 42,          # TrueType, not Type 3: Springer rejects Type 3
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#898781",
    "axes.linewidth": 0.6,
    "xtick.color": "#52514e",
    "ytick.color": "#52514e",
    "axes.labelcolor": "#0b0b0b",
    "lines.linewidth": 1.5,
    "lines.markersize": 5.5,
}
# Shared with fig_deficit in scripts/r1_paper_assets.py so the paper's two figures read as one
# system: series carry a hue, the margin is a neutral reference (dark grey, dashed -- it must not
# borrow a series colour), text is ink, and shading is a wash. The PCA points take the PCA
# family's crimson from that figure. Palette validated (all pairs, CVD + 3:1 on white).
INK, INK2, MUTED, GRID = "#1a1a19", "#52514e", "#898781", "#e1e0d9"
C_LINE, C_PCA, C_MARGIN = INK, "#c2185b", INK2
C_CROSS, A_CROSS = MUTED, 0.22       # crossing band: an interval, so a neutral wash
C_NATIVE, A_NATIVE = "#2a78d6", 0.13  # native 128-d band: a category, so a hue


def native_band():
    """(low, high, labels) usable width of the native 128-d checkpoints, from the artifact."""
    if not SPECTRUM.exists():
        return None
    d = json.loads(SPECTRUM.read_text())
    out = {}
    for key, rec in d.items():
        model, _, corpus = key.partition("/")
        if corpus != "vidore_v3" or rec.get("d_nominal") != 128:
            continue
        k90 = (rec.get("no_top1") or {}).get("k90") if isinstance(rec.get("no_top1"), dict) \
            else rec.get("k90_no_top1")
        if k90:
            out[model] = 100.0 * k90 / (rec["d_nominal"] - 1)
    return out or None


def contrast_points(model, dataset, point):
    """(usable width, deficit, label) for the PCA rotations, from the two committed artifacts.

    Deficits come from the ledger the rest of the paper uses; usable widths from
    runs/r1_cert/usable_width.json, measured on the PCA-projected AND re-normalised vectors --
    which is what the recipe stores. Reading them off the raw eigenvalue spectrum instead skips
    that re-normalisation and reports 72.8% where the stored representation is 68.1%.
    """
    if not (USABLE.exists() and LEDGER.exists()):
        return []
    import csv
    uw = json.loads(USABLE.read_text())
    rows = [r for r in csv.DictReader(LEDGER.open())
            if r["model"] == model and r["dataset"] == dataset and r["point"] == point
            and not r["tag_suffix"].strip()]
    by_method = {r["method"]: r for r in rows}
    out = []
    for label_key, full_m, comp_m, disp in CONTRAST:
        if label_key not in uw or full_m not in by_method or comp_m not in by_method:
            continue
        deficit = float(by_method[full_m]["ndcg10"]) - float(by_method[comp_m]["ndcg10"])
        out.append((uw[label_key]["usable_width_pct"], deficit, disp))
    return out


def main():
    if not ART.exists():
        raise SystemExit(f"{ART} missing -- run scripts/r1_gen_doseresp.py first")
    art = json.loads(ART.read_text())
    rows = sorted(art["rows"], key=lambda r: r["usable_width_pct"])
    margin = art["margin"]
    x = [r["usable_width_pct"] for r in rows]
    y = [r["deficit"] for r in rows]

    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(4.467, 1.284))

        # Margin, crossing band and native band are named in a LEGEND, not in floating text.
        # The figure is wide and short to fit the page budget, which leaves too little vertical
        # room for in-plot labels: at 1.4 in the margin caption collided with the d=2,048 point
        # and the band label was struck through by the margin rule. The upper left is reliably
        # empty here -- the curve is flat and near zero at low usable width -- so the legend
        # goes there, in ONE column: a single column ends left of the crossing band (59%), so
        # no legend text prints over a wash, and the strip under it holds only the two flat
        # rungs and their labels (top < 0.015). Two columns would reach 65% of the width.
        handles = []
        ax.axhline(margin, color=C_MARGIN, lw=0.9, ls=(0, (4, 2.5)), zorder=2)
        handles.append(mpl.lines.Line2D([], [], color=C_MARGIN, lw=0.9, ls=(0, (4, 2.5)),
                                        label=f"margin $\\delta$ = {margin:g}"))

        # The crossing is the band between the two bracketing rungs, never a point: the sweep
        # localises it to that gap and says nothing finer.
        cross = next((i for i in range(1, len(y)) if y[i - 1] < margin <= y[i]), None)
        if cross:
            ax.axvspan(x[cross - 1], x[cross], color=C_CROSS, alpha=A_CROSS, lw=0, zorder=1)
            handles.append(mpl.patches.Patch(
                color=C_CROSS, alpha=A_CROSS,
                label=f"margin crossed, {x[cross-1]:.0f}–{x[cross]:.0f}%"))

        band = native_band()
        if band is None:
            raise SystemExit(
                f"{SPECTRUM} missing or carries no 128-d entry: the native band is claim 3 of "
                "this figure's own list, and dropping it silently leaves a figure that reads "
                "as a law relating usable width to tolerance.")
        if band:
            lo, hi = min(band.values()), max(band.values())
            ax.axvspan(lo, hi, color=C_NATIVE, alpha=A_NATIVE, lw=0, zorder=1)
            handles.append(mpl.patches.Patch(color=C_NATIVE, alpha=A_NATIVE,
                                             label="native 128-d"))
        # legend is built after the data is plotted, below, so the series appear in it

        cps = contrast_points(art["model"], art["corpus"], art["point"])
        if not cps:
            raise SystemExit(
                f"no PCA contrast points from {USABLE} / {LEDGER}. Without them the figure "
                "overclaims -- it reads as a law relating usable width to tolerance, which is "
                "more than the paper claims and more than is true.")
        if cps:
            ax.plot([c[0] for c in cps], [c[1] for c in cps], "D", color=C_PCA,
                    markersize=5, markeredgecolor="white", markeredgewidth=0.8,
                    ls="", zorder=4, clip_on=False, label="PCA rotation")
            # The two points sit within a text-height of the margin rule, so a label centred on
            # either would be struck through by it. The lower one (PCA-192, ~0.006) is labelled
            # to its LEFT and nudged DOWN, into the strip between the rule and the axis floor
            # (the floor sits below zero for exactly this reason, see set_ylim); the upper one
            # (PCA-128, ~0.014) to its RIGHT and nudged UP, clear of the rule from above. Both
            # keep clear of the curve, which is >0.03 right of 73% and <0.02 left of 67%.
            for i, (cx, cy, disp) in enumerate(sorted(cps)):
                left = i == 0
                ax.annotate(disp, xy=(cx, cy),
                            xytext=(-5, -4.5) if left else (5, 2.5),
                            textcoords="offset points", ha="right" if left else "left",
                            va="center", fontsize=7, color=INK2, zorder=5)

        ax.plot(x, y, "-o", color=C_LINE, markeredgecolor="white", markeredgewidth=0.8,
                zorder=3, clip_on=False, label="prefix truncation")
        # Label every point with the width it was truncated to -- the manipulated variable.
        # Above the curve where the curve is flat; where it climbs steeply (the last three
        # rungs) a label straight above lands on the segment leaving the point, so those go
        # up-and-left, into the empty space above the shallower segment arriving at it.
        # Below is never an option: the two flat rungs would collide with the x tick labels.
        # The flat rungs sit within a text-height UNDER the margin rule, so a label lifted the
        # usual 6.5 pt is struck through by it; those go up 10 pt, to sit just above the rule.
        n = len(rows)
        for i, r in enumerate(rows):
            if i >= n - 3:
                dx, dy, ha = -3, 6, "right"
            elif r["deficit"] < margin * 0.6:
                dx, dy, ha = 0, 10, "center"
            else:
                dx, dy, ha = 0, 6.5, "center"
            if i == n - 1:  # top-right point: label to its left, level with it
                dx, dy, ha = -6, 0.5, "right"
            ax.annotate(f"$d$={r['width']}", xy=(r["usable_width_pct"], r["deficit"]),
                        xytext=(dx, dy), textcoords="offset points",
                        ha=ha, va="center", fontsize=7.5, color=INK, zorder=5)

        series, _ = ax.get_legend_handles_labels()
        ax.legend(handles=series + handles, loc="upper left", frameon=False, handlelength=1.3,
                  borderpad=0.0, labelspacing=0.12, handletextpad=0.5, ncol=1,
                  fontsize=7.5, borderaxespad=0.15, labelcolor=INK2)

        ax.set_xlabel("usable width $k_{90}/(d-1)$, int8 cache (%)")
        ax.set_ylabel("deficit at $8\\times$\n(nDCG@10 lost)")
        # The floor sits a little below zero: between the margin rule (0.010) and zero there
        # is less than one text-height, and the PCA-192 label lives in that strip. Zero itself
        # is drawn as a hairline so the axis still reads from it.
        ax.set_ylim(-0.0075, max(y) * 1.24)
        ax.set_yticks([0.0, 0.025, 0.05, 0.075])
        ax.axhline(0, color=GRID, lw=0.6, zorder=0.5)
        ax.set_xlim(min(x) - 4.5, max(x) + 3)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)

        OUT.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT, bbox_inches="tight", pad_inches=0.01)
        print(f"-> {OUT}  ({len(rows)} widths, "
              f"{x[0]:.1f}%..{x[-1]:.1f}% usable, deficit {y[0]:+.3f}..{y[-1]:+.3f})")
        if band:
            print("   native 128-d band: " + ", ".join(f"{m.split('-')[0]} {v:.1f}%"
                                                       for m, v in sorted(band.items())))


if __name__ == "__main__":
    main()
