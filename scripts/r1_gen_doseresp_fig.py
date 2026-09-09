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

# The PCA-k trajectory, plotted as a SECOND CURVE beside the prefix one. Without it the figure
# reads as a law relating usable width to tolerance, which is more than the paper claims and more
# than is true: PCA-128 sits at essentially the same usable width as the prefix-256 rung and
# tolerates more than twice as much. Usable width orders tolerance within a family of
# representations, not across them, and a figure that hides that is the wrong figure.
#
# Two points used to carry that job. Six make it a trajectory, which is the difference between
# "these four ordered points dissociate width from d" -- what Sec. 5 currently has to concede --
# and two curves that reach the same d by different routes and land at different tolerances.
PCA_CURVE_KS = [1641, 1024, 512, 256, 192, 128]
PCA_SUFFIX = "pcacurve"   # see scripts/_c19f_pca_curve.sh for why these runs are suffixed
# Fallback for a tree where the curve has not been run yet: the two points that predate it, on
# the main grid (empty tag_suffix). Keeps this script working on an older checkout.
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
    "lines.linewidth": 1.4,
    "lines.markersize": 5,
}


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


def _ledger_rows(model, dataset, point, suffix):
    import csv
    return {r["method"]: r for r in csv.DictReader(LEDGER.open())
            if r["model"] == model and r["dataset"] == dataset and r["point"] == point
            and r["tag_suffix"].strip() == suffix}


def contrast_points(model, dataset, point):
    """(usable width, deficit, label) for the PCA trajectory, from the committed artifacts.

    Deficits come from the ledger the rest of the paper uses; usable widths from
    runs/r1_cert/usable_width.json, measured on the PCA-projected AND re-normalised vectors --
    which is what the recipe stores. Reading them off the raw eigenvalue spectrum instead skips
    that re-normalisation and reports 72.8% where the stored representation is 68.1%.

    Prefers the suffixed PCA-curve runs, which share ONE basis by construction. Falls back to
    the two pre-existing main-grid points so this script still works on a tree where the curve
    has not been run. The two are never mixed: a trajectory assembled from two bases is not a
    trajectory, and the fallback is labelled differently in the figure so nobody reads a
    two-point fallback as the six-point result.
    """
    if not (USABLE.exists() and LEDGER.exists()):
        return [], False
    uw = json.loads(USABLE.read_text())

    curve = _ledger_rows(model, dataset, point, PCA_SUFFIX)
    out = []
    for k in PCA_CURVE_KS:
        key, full_m, comp_m = f"{model}-pca{k}", f"pca{k}", f"bin-pca{k}"
        if key in uw and full_m in curve and comp_m in curve:
            deficit = float(curve[full_m]["ndcg10"]) - float(curve[comp_m]["ndcg10"])
            out.append((uw[key]["usable_width_pct"], deficit, f"{k}"))
    if len(out) >= 3:
        return sorted(out), True

    base = _ledger_rows(model, dataset, point, "")
    out = []
    for label_key, full_m, comp_m, disp in CONTRAST:
        if label_key not in uw or full_m not in base or comp_m not in base:
            continue
        deficit = float(base[full_m]["ndcg10"]) - float(base[comp_m]["ndcg10"])
        out.append((uw[label_key]["usable_width_pct"], deficit, disp))
    return sorted(out), False


CROSS_BAND: list = []
NATIVE_BAND: list = []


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
        # goes there and survives a change of aspect ratio.
        handles = []
        ax.axhline(margin, color="#D55E00", lw=1.0, ls="--", zorder=2)
        handles.append(mpl.lines.Line2D([], [], color="#D55E00", lw=1.0, ls="--",
                                        label=f"margin $\\delta$ = {margin:g}"))

        # The crossing is the band between the two bracketing rungs, never a point: the sweep
        # localises it to that gap and says nothing finer.
        cross = next((i for i in range(1, len(y)) if y[i - 1] < margin <= y[i]), None)
        if cross:
            ax.axvspan(x[cross - 1], x[cross], color="#D55E00", alpha=0.12, lw=0, zorder=1)
            # named in the caption, not the legend -- see the note above the legend call
            CROSS_BAND[:] = [x[cross - 1], x[cross]]

        band = native_band()
        if band is None:
            raise SystemExit(
                f"{SPECTRUM} missing or carries no 128-d entry: the native band is claim 3 of "
                "this figure's own list, and dropping it silently leaves a figure that reads "
                "as a law relating usable width to tolerance.")
        if band:
            lo, hi = min(band.values()), max(band.values())
            ax.axvspan(lo, hi, color="#0072B2", alpha=0.14, lw=0, zorder=1)
            NATIVE_BAND[:] = [lo, hi]
        # legend is built after the data is plotted, below, so the series appear in it

        cps, is_curve = contrast_points(art["model"], art["corpus"], art["point"])
        if not cps:
            raise SystemExit(
                f"no PCA contrast points from {USABLE} / {LEDGER}. Without them the figure "
                "overclaims -- it reads as a law relating usable width to tolerance, which is "
                "more than the paper claims and more than is true.")
        if is_curve:
            # A connected trajectory: the whole point is that PCA and prefix reach the same d by
            # different routes and land at different usable widths, so the eye must be able to
            # follow each route. Only the endpoints are labelled -- six labels do not fit in
            # 1.28 inches, and the interior points carry no argument the ends do not.
            ax.plot([c[0] for c in cps], [c[1] for c in cps], "-D", color="#009E73",
                    markersize=4, zorder=3, clip_on=False, label="PCA rotation")
            for i in (0, len(cps) - 1):
                cx, cy, disp = cps[i]
                left = i == 0
                # Left label goes BELOW: at its x the three ladders converge on the label's
                # line and struck it through, while below is empty until the stars. Right label
                # goes ABOVE: the margin rule runs at the height it used to sit at.
                ax.annotate(f"$d$={disp}", xy=(cx, cy), xytext=(-4, -9) if left else (5, 6),
                            textcoords="offset points", ha="right" if left else "left",
                            va="center", fontsize=7.5, color="#00674c", zorder=4)
        else:
            ax.plot([c[0] for c in cps], [c[1] for c in cps], "D", color="#009E73",
                    markersize=4.5, zorder=3, clip_on=False,
                    label="PCA rotation (other family)")
            # Left of the leftmost, right of the rest: below would collide with the x axis (the
            # points sit near the margin, which is near zero) and stacking them centred would
            # run the two labels into each other.
            for i, (cx, cy, disp) in enumerate(cps):
                left = i == 0
                ax.annotate(disp, xy=(cx, cy), xytext=(-6 if left else 6, -3),
                            textcoords="offset points", ha="right" if left else "left",
                            va="center", fontsize=7.5, color="#00674c", zorder=4)

        ax.plot(x, y, "-o", color="#000000", zorder=3, clip_on=False,
                label="ColEmbed prefix")
        # Label every point with the width it was truncated to -- the manipulated variable.
        # All above the curve: below, the two flat rungs collide with the x tick labels.
        # Only the ends and the rung that crosses the margin. Labelling all six put "d=1,641"
        # on top of "d=4,096" at the flat end, where the rungs are closest together and the
        # labels carry least: the argument is where the curve crosses, not each rung's width.
        cross_row = next((r for r in rows if r["deficit"] >= margin), None)
        keep = {id(rows[0]), id(rows[-1])} | ({id(cross_row)} if cross_row else set())
        for r in rows:
            if id(r) not in keep:
                continue
            ax.annotate(f"$d$={r['width']}", xy=(r["usable_width_pct"], r["deficit"]),
                        xytext=(5, -3) if r is rows[-1] else (0, 7),
                        textcoords="offset points",
                        ha="left" if r is rows[-1] else "center", fontsize=7.5, zorder=4)

        # C23: the same ladder on the two other wide checkpoints, pre-registered in
        # runs/r1_cert/PREREGISTRATION_trunc_ladders.md and written by r1_gen_doseresp.py
        # --model. Drawn only where the artifact exists, so a tree without those runs reproduces
        # the one-ladder figure exactly. Each extra ladder is labelled once, at its 128 rung, and
        # its legend entry carries where it crosses the margin, so the reader sees at a glance
        # that NemoRet crosses inside ColEmbed's band and 4b-v2 far below it. Deficits above YCAP
        # (4b-v2 loses 0.18 at width 128) are drawn AT the cap with the value beside the largest:
        # extending the axis to 0.2 would squash the ColEmbed curve, which is the calibration,
        # into the bottom third of a 1.3-inch panel, and a clipped point would read as missing.
        YCAP = 0.10
        extra_x, extra_y = [], []
        for stem, disp, style, color in (("doseresp_nemoret", "NemoRet", "-s", "#56B4E9"),
                                         ("doseresp_nemoret1b", "NemoRet-1B", "-v", "#E69F00"),
                                         ("doseresp_colembed4b", "4b-v2", "-^", "#CC79A7")):
            pth = Path(f"runs/r1_cert/{stem}.json")
            if not pth.exists():
                continue
            er = sorted(json.loads(pth.read_text())["rows"], key=lambda r: -r["width"])
            ex = [r["usable_width_pct"] for r in er]
            ey = [min(r["deficit"], YCAP) for r in er]
            crossing = next(((a["usable_width_pct"], b["usable_width_pct"])
                             for a, b in zip(er, er[1:]) if a["deficit"] < margin <= b["deficit"]), None)
            # The crossing range used to ride in the legend label, which made the entries wide
            # enough that a three-column legend spanned the whole panel and sat on 4b-v2's rise.
            # The ranges are in the caption instead; the legend carries names only.
            lab = disp
            ax.plot(ex, ey, style, color=color, markersize=3.6, zorder=3, clip_on=False, label=lab)
            top = max(er, key=lambda r: r["deficit"])
            if top["deficit"] > YCAP:
                # Right of the capped point, not below it: below is where the legend sits and
                # the value was rendered half-hidden under "4b-v2".
                ax.annotate(f"{top['deficit']:.2f}", xy=(top["usable_width_pct"], YCAP),
                            xytext=(9, -16), textcoords="offset points", ha="left", va="center",
                            fontsize=7, color=color, zorder=5)
            extra_x += ex
            extra_y += ey
        # C37: the manipulation run BACKWARDS. Three narrow checkpoints scored on the hidden
        # states their heads read, plotted on the same axes as the prefixes that add a
        # projection. They belong here and nowhere else: the whole figure is deficit against
        # usable width, and these are the only points that arrive from the OTHER direction. They
        # land at 30-35% usable width, left of every native checkpoint and left of two of the
        # three wide ones, at deficits on the margin line -- which is the bidirectionality in one
        # glance. Drawn as open stars so they read as a different KIND of point, not another
        # ladder rung, and left unlabelled individually: the legend names them once and three
        # more labels do not fit in 1.28 inches.
        pre_x, pre_y = [], []
        for stem in ("colmodernvbert-pre", "colsmol-500m-pre", "colpali-v1.3-pre"):
            pth = Path(f"runs/r1_cert/widening_eval_{stem}.json")
            if not pth.exists():
                continue
            w = json.loads(pth.read_text())
            u = w["descriptors"]["pre"]["usable_width_pct"]
            if u is None:
                continue
            pre_x.append(u)
            pre_y.append(min(w["binarization"]["pre_deficit"], YCAP))
        if pre_x:
            ax.plot(pre_x, pre_y, "*", color="#7B3294", markersize=7.5, zorder=4,
                    clip_on=False, markerfacecolor="none", markeredgewidth=1.1,
                    label="heads removed")

        series, _ = ax.get_legend_handles_labels()
        # Two narrow columns in the upper left, which is the one region no curve enters: every
        # ladder is flat and near zero below 60% usable width. Three columns spanned the full
        # width and covered 4b-v2's rise and its 0.18 annotation.
        ax.legend(handles=series + handles, loc="upper left", frameon=False, handlelength=1.0,
                  borderpad=0.0, labelspacing=0.12, handletextpad=0.35,
                  ncol=2 if extra_y else 1, columnspacing=0.6, fontsize=6.8 if extra_y else 7.5)

        ax.set_xlabel("usable width $k_{90}/(d-1)$, int8 cache (%)")
        ax.set_ylabel("deficit at $8\\times$\n(nDCG@10 lost)")
        # Both series bound the axes now: with six PCA points the trajectory can leave the
        # prefix curve's range, and a clipped point would read as a missing one.
        # the pre-projection points can sit BELOW zero (removing a head can make binarization
        # help), so the y axis has to be allowed to, or they would silently clip to the floor.
        all_y = y + [c[1] for c in cps] + extra_y + pre_y
        ax.set_ylim(min(0.0, min(all_y) * 1.6), max(all_y) * 1.24)
        ax.set_xlim(min(x + [c[0] for c in cps] + extra_x + pre_x) - 4.5,
                    max(x + [c[0] for c in cps] + extra_x) + 3)
        ax.grid(axis="y", color="#dddddd", lw=0.5)
        ax.set_axisbelow(True)

        OUT.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT, bbox_inches="tight", pad_inches=0.01)
        if CROSS_BAND:
            print(f"   caption must name: ColEmbed crossing {CROSS_BAND[0]:.0f}-{CROSS_BAND[1]:.0f}%, "
                  f"native 128-d band {NATIVE_BAND[0]:.0f}-{NATIVE_BAND[1]:.0f}%")
        print(f"-> {OUT}  ({len(rows)} widths, "
              f"{x[0]:.1f}%..{x[-1]:.1f}% usable, deficit {y[0]:+.3f}..{y[-1]:+.3f})")
        if band:
            print("   native 128-d band: " + ", ".join(f"{m.split('-')[0]} {v:.1f}%"
                                                       for m, v in sorted(band.items())))


if __name__ == "__main__":
    main()
