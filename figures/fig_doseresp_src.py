"""Plot the truncation dose-response (Figure 1): compression tolerance against usable width.

Reads runs/r1_cert/doseresp*.json (the four prefix ladders), runs/r1_cert/widening_eval_*-pre.json
(the three head-removed checkpoints), runs/r1_cert/usable_width.json + runs/r1_frontier.csv
(ColEmbed's PCA trajectory, tag_suffix "pcacurve") and runs/r1_cert/spectrum.json (the native
128-d band). Run from a checkout that carries those artifacts (paper-assets-readable-figures):

    python scripts/r1_gen_doseresp_fig.py [OUT.pdf]

Design (2026-09-11 redesign, label pass 2026-09-12, truncation guides 2026-09-14):
  * Equal-truncation guides: a dotted line joins the rungs each ladder reaches at 2x, 4x, 8x
    and 16x truncation, labelled in a row above the frame. d is ladder-specific (ColEmbed
    reaches 1024 at 59.1% usable width, NemoRet-1B at 48.8%, 4b-v2 at 40.5%), so no single
    dimension axis can serve all four ladders; the guides do, and they show that ColEmbed,
    NemoRet and NemoRet-1B reach each ratio at nearly the same width while 4b-v2 gets there far
    narrower. They replace ColEmbed's in-plot d labels. The canvas is TOP_PT taller for the
    label row; the plot area is unchanged.
  * The key is a one-row strip UNDER the x label, outside the data area, and carries only
    the series names; inside the plot stay ColEmbed's rung labels and the off-frame value.
    The 7-entry in-plot legend this replaced covered a third of the panel and was struck
    through by 4b-v2's rise. (LEGEND=0 names each series beside its end instead, no key.)
  * The Nordic role palette of scripts/r1_palette.py: ColEmbed (the calibration ladder) is
    fjord, its PCA route the same hue hollow and dashed (same encoder, other route), the other
    ladders midnight / slate / mist, the head-removed points hollow midnight stars. Identity
    is carried by marker shape and label, so the figure survives greyscale.
  * 4b-v2 leaves the frame at YCAP: the line stops at the cap edge with a hollow marker and
    its top value to the right of it, instead of two rungs faked at the cap.
  * Geometry: the canvas is exactly 0.84\\linewidth (llncs \\textwidth 12.2 cm) and is saved
    WITHOUT a tight bbox, so the PDF page equals the canvas, the scale factor is 1 and the
    8 pt type prints at 8 pt. If main.tex changes the 0.84, change FIG_W with it.
  * The y axis is linear from zero: a log axis would flatter the curve by hiding how flat the
    wide end is, and the margin is an absolute quantity.
  * No text on anything. Every label sits in clear space with PAD_PT of clearance; a rule
    that a label is set on (the margin rule under the PCA rung label, the top gridline under
    the cap value) stops GAP_PT short of it on both sides, so no white box is ever painted
    over a wash. The strip below zero is STRIP_PT points tall, the room the wash labels need
    between the bottom spine and the zero line; the gridlines are drawn by hand so they can
    be gapped and audited. audit() checks every label against every line, marker (true path
    extent plus edge), spine, tick, tick label, axis label, the key, the canvas edge and every
    other label, and the script refuses to write the figure on a hit.
"""
import csv
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.markers import MarkerStyle  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):  # the report prints the "↑" of the cap label
    sys.stdout.reconfigure(errors="replace")

# Nordic palette, mirrored from scripts/r1_palette.py on repro-fixes.
MIDNIGHT = "#141A2A"
FJORD = "#2563EB"
SLATE = "#475569"
MIST = "#94A3B8"
WHITE = "#FFFFFF"

ART = Path("runs/r1_cert/doseresp.json")
SPECTRUM = Path("runs/r1_cert/spectrum.json")
USABLE = Path("runs/r1_cert/usable_width.json")
LEDGER = Path("runs/r1_frontier.csv")
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("paper/figures/fig_doseresp.pdf")

PCA_CURVE_KS = [1641, 1024, 512, 256, 192, 128]
PCA_SUFFIX = "pcacurve"
YCAP = 0.10

# Layout mode, env LEGEND: "2" (default, the paper's choice) draws a one-row marker key under
# the x label inside the canvas and keeps only rung labels in the plot; "0" drops the key and
# names each series beside its own end instead; "1" is "2" with the canvas grown by the key's
# height (costs the page ~10 pt, which tipped it to 13 pages).
MODE = os.environ.get("LEGEND", "2")

# Geometry contract: main.tex includes the figure at width=0.84\linewidth; llncs \textwidth is
# 12.2 cm = 4.803 in, so the figure prints 4.035 in wide. The canvas IS that size and is saved
# without a tight bbox, so the PDF page equals the canvas, the scale factor is exactly 1 and the
# 8 pt type prints at 8 pt. Height matches the on-page height of the current figure (no page cost).
FIG_W, FIG_H = 4.035, 1.277

XL, XR, YT = 27.5, 94.0, 0.108   # data window; the bottom (YB) follows from STRIP_PT
STRIP_PT = 10.5   # points below zero: spine + PAD_PT + a SMALL_FS wash label + PAD_PT + the
                  # reach of the markers that sit on zero (the PCA diamonds)
PAD_PT = 1.0      # clearance the audit demands around every label
GAP_PT = 1.2      # a rule stops this far short of a label set on it
TOP_PT = 11.5     # the guide-label row above the frame: tick room + label + clearance

RC = {
    "pdf.fonttype": 42,
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": MIDNIGHT,
    "axes.linewidth": 0.6,
    "axes.labelcolor": MIDNIGHT,
    "xtick.color": MIDNIGHT,
    "ytick.color": MIDNIGHT,
    "text.color": MIDNIGHT,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.pad": 2.0,
    "ytick.major.pad": 2.0,
    "axes.labelpad": 2.5,
}

LABEL_FS = 7.2      # in-plot series labels
SMALL_FS = 6.4      # band / margin labels
GRID = dict(color=MIST, alpha=0.35, lw=0.5, zorder=0.4)


def native_band():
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
    return out


def ledger_rows(model, dataset, point, suffix):
    return {r["method"]: r for r in csv.DictReader(LEDGER.open())
            if r["model"] == model and r["dataset"] == dataset and r["point"] == point
            and r["tag_suffix"].strip() == suffix}


def pca_curve(model, dataset, point):
    uw = json.loads(USABLE.read_text())
    curve = ledger_rows(model, dataset, point, PCA_SUFFIX)
    out = []
    for k in PCA_CURVE_KS:
        key, full_m, comp_m = f"{model}-pca{k}", f"pca{k}", f"bin-pca{k}"
        if key in uw and full_m in curve and comp_m in curve:
            deficit = float(curve[full_m]["ndcg10"]) - float(curve[comp_m]["ndcg10"])
            out.append((uw[key]["usable_width_pct"], deficit, k))
    return sorted(out)


def ladder(stem):
    pth = Path(f"runs/r1_cert/{stem}.json")
    rows = sorted(json.loads(pth.read_text())["rows"], key=lambda r: -r["width"])
    return [(r["usable_width_pct"], r["deficit"], r["width"]) for r in rows]


def stars():
    out = []
    for stem in ("colmodernvbert-pre", "colsmol-500m-pre", "colpali-v1.3-pre"):
        w = json.loads(Path(f"runs/r1_cert/widening_eval_{stem}.json").read_text())
        u = w["descriptors"]["pre"]["usable_width_pct"]
        if u is not None:
            out.append((u, w["binarization"]["pre_deficit"]))
    return out


def crossing(pts, margin):
    for (xa, ya, _), (xb, yb, _) in zip(pts, pts[1:]):
        if ya < margin <= yb:
            return xa, xb
    return None


def draw_ladder(ax, pts, color, marker, lw, ms, zorder):
    """Draw a ladder, clipping it at YCAP: the line stops where it leaves the frame and the
    series' own marker sits on the cap edge. Returns the cap point or None."""
    inside = [p for p in pts if p[1] <= YCAP]
    common = dict(color=color, markeredgecolor=WHITE, markeredgewidth=0.7, zorder=zorder,
                  clip_on=False, solid_capstyle="round")
    if len(inside) == len(pts):
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-" + marker, lw=lw, ms=ms, **common)
        return None
    (xa, ya, _), (xb, yb, _) = inside[-1], pts[len(inside)]
    xc = xa + (xb - xa) * (YCAP - ya) / (yb - ya)
    ax.plot([p[0] for p in inside] + [xc], [p[1] for p in inside] + [YCAP], "-" + marker,
            lw=lw, ms=ms, markevery=list(range(len(inside))), **common)
    # the cap point: the series marker, hollow, so it reads as "leaves the frame here"
    ax.plot([xc], [YCAP], marker, ms=ms + 0.6, color=color, markerfacecolor=WHITE,
            markeredgecolor=color, markeredgewidth=1.0, zorder=zorder + 0.1, clip_on=False)
    return xc, max(p[1] for p in pts)


def data_box(ax, t):
    """A text's window extent in data coordinates: x0, y0, x1, y1."""
    bb = t.get_window_extent(ax.figure.canvas.get_renderer())
    (x0, y0), (x1, y1) = ax.transData.inverted().transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
    return x0, y0, x1, y1


def hrule(ax, y, gaps=(), **style):
    """A horizontal rule across the data window that skips each (x0, x1) gap."""
    xs = [XL]
    for g0, g1 in sorted(gaps):
        xs += [g0, g1]
    xs.append(XR)
    for a, b in zip(xs[0::2], xs[1::2]):
        if b > a:
            ax.plot([a, b], [y, y], **style)


def marker_boxes(ln, px):
    """One display-space Bbox per point of a line: the true extent of its marker path plus
    the edge stroke. A square's corner and a diamond's vertex reach further than
    markersize/2, and a tick mark reaches only to one side of its point."""
    mk = ln.get_marker()
    if mk in (None, "", "None", " "):
        return []
    style = MarkerStyle(mk)
    ext = style.get_path().transformed(style.get_transform()).get_extents()
    size = ln.get_markersize() * px
    mew = ln.get_markeredgewidth() * px / 2   # the stroke straddles the path's edge
    xy = ln.get_transform().transform(ln.get_xydata())
    return [Bbox.from_extents(x + ext.x0 * size - mew, y + ext.y0 * size - mew,
                              x + ext.x1 * size + mew, y + ext.y1 * size + mew)
            for x, y in xy]


def audit(fig, ax, pad_pt=PAD_PT):
    """Every label box against every line, marker, spine, tick, tick label, axis label, the
    key, the canvas edge and every other label.

    'No text on anything' is a rule of this paper's figures; this makes it checkable instead
    of eyeballed. Returns a list of (label, what it hits) pairs; empty means clean.
    """
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    px = fig.dpi / 72.0
    texts = [t for t in ax.texts if t.get_text().strip()]
    raw = {id(t): t.get_window_extent(r) for t in texts}
    boxes = {id(t): raw[id(t)].padded(pad_pt * px) for t in texts}

    furniture = []
    for name, sp in ax.spines.items():
        if sp.get_visible():
            furniture.append((f"{name} spine", sp.get_window_extent(r)))
    for axis in (ax.xaxis, ax.yaxis):
        for tick in axis.get_major_ticks():
            if tick.tick1line.get_visible():
                for mb in marker_boxes(tick.tick1line, px):
                    furniture.append((f"tick {tick.label1.get_text()}", mb))
            if tick.label1.get_visible():
                furniture.append((f"tick label {tick.label1.get_text()}",
                                  tick.label1.get_window_extent(r)))
        furniture.append((axis.label.get_text().replace("\n", " "),
                          axis.label.get_window_extent(r)))
    for leg in fig.legends:
        furniture.append(("the key", leg.get_window_extent(r)))

    hits = []
    for t in texts:
        bb, rb = boxes[id(t)], raw[id(t)]
        name = t.get_text().replace("\n", " ")
        if not (fig.bbox.x0 <= rb.x0 and rb.x1 <= fig.bbox.x1
                and fig.bbox.y0 <= rb.y0 and rb.y1 <= fig.bbox.y1):
            hits.append((name, "the canvas edge"))
        for ln in ax.lines:
            what = ln.get_label() if not ln.get_label().startswith("_") else ln.get_color()
            xy = ln.get_transform().transform(ln.get_xydata())
            if len(xy) > 1 and ln.get_linestyle() not in ("None", "", " "):
                if MPath(xy).intersects_bbox(bb, filled=False):
                    hits.append((name, f"line {what}"))
            if any(bb.overlaps(mb) for mb in marker_boxes(ln, px)):
                hits.append((name, f"marker {ln.get_marker()} of {what}"))
        for fname, fbb in furniture:
            if bb.overlaps(fbb):
                hits.append((name, fname))
        for t2 in texts:
            if id(t2) > id(t) and bb.overlaps(boxes[id(t2)]):
                hits.append((name, "label " + t2.get_text().replace("\n", " ")))
    return hits


def main():
    art = json.loads(ART.read_text())
    margin = art["margin"]
    ce = ladder("doseresp")
    nr = ladder("doseresp_nemoret")
    nr1b = ladder("doseresp_nemoret1b")
    fb = ladder("doseresp_colembed4b")
    pca = pca_curve(art["model"], art["corpus"], art["point"])
    st = stars()
    band = native_band()
    nlo, nhi = min(band.values()), max(band.values())
    clo, chi = crossing(ce, margin)

    with plt.rc_context(RC):
        fig = plt.figure(figsize=(FIG_W, FIG_H))
        # The axes box. MODE 1 grows the canvas by the key's height; MODE 2 keeps the canvas
        # and takes the height out of the plot area instead. Fixed here, before anything is
        # measured against it.
        L, B, W, H = 0.150, 0.250, 0.845, 0.730
        if MODE in ("1", "2"):
            extra = 0.145  # inches the key needs below the axes (row + a 4 pt gap)
            grow = MODE == "1"
            h = (FIG_H + extra if grow else FIG_H) + TOP_PT / 72
            fig.set_size_inches(FIG_W, h)
            ax = fig.add_axes([L, (B * FIG_H + extra) / h, W,
                               (H * FIG_H - (0 if grow else extra)) / h])
        else:
            ax = fig.add_axes([L, B, W, H])
        ax_w_pt = ax.get_position().width * fig.get_figwidth() * 72
        ax_h_pt = ax.get_position().height * fig.get_figheight() * 72
        YB = -STRIP_PT * YT / (ax_h_pt - STRIP_PT)   # the strip below zero is STRIP_PT tall
        ppu = ax_h_pt / (YT - YB)                    # points per y unit
        upx = (XR - XL) / ax_w_pt                    # x units per point
        ax.set_xlim(XL, XR)
        ax.set_ylim(YB, YT)

        # --- reference layer: washes and their labels ------------------------------------
        ax.axvspan(clo, chi, color=FJORD, alpha=0.12, lw=0, zorder=1)
        ax.axvspan(nlo, nhi, color=MIST, alpha=0.30, lw=0, zorder=1)
        # Wash labels stand on the bottom spine, their box bottom PAD_PT clear of it, and the
        # strip is sized so their top clears the zero line and the diamonds that sit on it.
        yband = YB + (0.3 + PAD_PT + 0.1) / ppu
        ax.text((clo + chi) / 2, yband, "crossing", ha="center", va="bottom",
                fontsize=SMALL_FS, color=SLATE, zorder=5)
        ax.text((nlo + nhi) / 2, yband, "native 128-d", ha="center", va="bottom",
                fontsize=SMALL_FS, color=SLATE, zorder=5)

        # --- series --------------------------------------------------------------------
        # ColEmbed's PCA route: same encoder, same hue, hollow + dashed = the other route
        ax.plot([p[0] for p in pca], [p[1] for p in pca], "--D", color=FJORD, lw=0.9,
                ms=3.6, markerfacecolor=WHITE, markeredgecolor=FJORD, markeredgewidth=0.9,
                zorder=3, clip_on=False, dashes=(3, 2), label="PCA")
        draw_ladder(ax, fb, MIST, "^", 1.2, 4.0, 3.2)
        draw_ladder(ax, nr1b, SLATE, "v", 1.2, 4.0, 3.3)
        draw_ladder(ax, nr, MIDNIGHT, "s", 1.2, 3.8, 3.4)
        draw_ladder(ax, ce, FJORD, "o", 1.6, 4.4, 3.6)
        fb_cap = draw_ladder(ax, fb, MIST, "^", 1.2, 4.0, 3.2)  # redraw on top of others
        ax.plot([p[0] for p in st], [p[1] for p in st], "*", ms=7.0, color=MIDNIGHT,
                markerfacecolor=WHITE, markeredgecolor=MIDNIGHT, markeredgewidth=0.9,
                zorder=4, clip_on=False, ls="", label="heads removed")

        # --- direct labels ---------------------------------------------------------------
        T = dict(fontsize=LABEL_FS, zorder=6, clip_on=False)
        # With a key (MODE 1/2) the series NAMES live in the key and only the rung labels and
        # the off-frame value stay in the plot; without one (MODE 0), each series is named once
        # beside its own end.
        NAMES = MODE == "0"
        # ColEmbed's rungs are no longer labelled with d: the equal-truncation guides above the
        # frame carry the ratio for every ladder. Without a key (MODE 0) the series is named.
        xe, ye, _ = ce[-1]
        if NAMES:
            ax.annotate("ColEmbed", (xe, ye), xytext=(6, 0), textcoords="offset points",
                        ha="left", va="center", color=FJORD, **T)
        # NemoRet: below-right of its end, under ColEmbed's last segment
        xe, ye, _ = nr[-1]
        if NAMES:
            ax.annotate("NemoRet", (xe, ye), xytext=(7, -9), textcoords="offset points",
                        ha="left", va="center", color=MIDNIGHT, **T)
        # NemoRet-1B: left of its end, in the empty strip below the top edge
        xe, ye, _ = nr1b[-1]
        if NAMES:
            ax.annotate("NemoRet-1B", (xe, ye), xytext=(-6, 0), textcoords="offset points",
                        ha="right", va="center", color=SLATE, **T)
        # 4b-v2: right of the hollow marker where it leaves the frame, on the frame's top
        # edge; the top gridline is gapped behind it below.
        cap_label = None
        if fb_cap:
            xc, top = fb_cap
            cap_label = ax.annotate((f"4b-v2 " if NAMES else "") + f"↑{top:.2f}", (xc, YCAP),
                                    xytext=(5.5, 0), textcoords="offset points", ha="left",
                                    va="center", color=SLATE, **T)
        # PCA's last rung: right of the diamond, set on the margin rule (gapped behind it
        # below). It is the only clear space beside the point: the ColEmbed and NemoRet rungs
        # of the same width sit 9 pt above it and were where this label used to read from.
        xe, ye, ke = pca[-1]
        pca_label = ax.annotate(f"PCA, $d$={ke}" if NAMES else f"$d$={ke}", (xe, ye),
                                xytext=(4.5, -1.0), textcoords="offset points", ha="left",
                                va="center", color=FJORD, **T)
        # heads removed: above the stars, two lines so it clears d=4096
        sx = sum(p[0] for p in st) / len(st)
        if NAMES:
            ax.text(sx, 0.031, "heads\nremoved", ha="center", va="center", color=MIDNIGHT,
                    linespacing=1.0, **T)
        # The margin rule's name: under its right end, past the native band, where nothing
        # else is. (On the rule it needed a white knockout box, which notched the wash.)
        margin_label = ax.text(XR + 0.3, margin - (0.4 + PAD_PT + 0.2) / ppu,
                               f"margin $\\delta$={margin:g}", ha="right", va="top",
                               fontsize=SMALL_FS, color=SLATE, zorder=2.5)

        # --- axes ------------------------------------------------------------------------
        ax.set_xlabel("usable width $k_{90}/(d-1)$, int8 cache (%)")
        ax.set_ylabel("$8\\times$ deficit\n(nDCG@10)", linespacing=1.0)
        ax.set_xticks([30, 40, 50, 60, 70, 80])
        ax.set_yticks([0.0, 0.05, 0.10])
        ax.set_yticklabels(["0", "0.05", "0.10"])
        ax.spines["bottom"].set_bounds(XL, 82.5)
        ax.spines["left"].set_bounds(0, YCAP)

        # Equal-truncation guides: one dotted line per ratio through that ratio's rung on every
        # ladder still inside the frame. ColEmbed, NemoRet and NemoRet-1B bunch at nearly the
        # same usable width, so the label sits above the bunch (its median rung) with a faint
        # leader down to its highest rung; the guide then runs left to 4b-v2's rung.
        ladders = {"ColEmbed": ce, "NemoRet": nr, "NemoRet-1B": nr1b, "4b-v2": fb}
        for r in (2, 4, 8, 16):
            pts = [(x, y, name) for name, lad in ladders.items() for (x, y, dd) in lad
                   if lad[0][2] == r * dd and y <= YCAP]
            bunch = sorted((p for p in pts if p[2] != "4b-v2"), key=lambda p: -p[1])
            if not bunch:
                continue
            path = [p for p in pts if p[2] == "4b-v2"] + bunch
            ax.plot([p[0] for p in path], [p[1] for p in path], ls=(0, (1.2, 1.3)), color=SLATE,
                    lw=0.8, zorder=2.6, label=f"guide {r}x", clip_on=False)
            xm = sorted(p[0] for p in bunch)[len(bunch) // 2]
            ax.plot([xm, xm], [bunch[0][1], YT], ls=(0, (1.2, 1.3)), color=MIST, lw=0.6,
                    zorder=0.6, label=f"leader {r}x", clip_on=False)
            ax.annotate(f"{r}×", (xm, YT), xytext=(0, 6.5), textcoords="offset points",
                        ha="center", va="center", color=SLATE, fontsize=LABEL_FS, zorder=6,
                        clip_on=False)
        ax.annotate("truncation", (76.0, YT), xytext=(0, 6.5), textcoords="offset points",
                    ha="left", va="center", color=SLATE, fontsize=LABEL_FS, zorder=6,
                    clip_on=False)
        ax.grid(False)  # gridlines are drawn by hand below, so they can be gapped and audited

        # The one-row marker key under the x label (MODE 1/2).
        if MODE in ("1", "2"):
            mk = dict(markeredgecolor=WHITE, markeredgewidth=0.7)
            key = [Line2D([], [], color=FJORD, marker="o", ms=4.4, lw=1.6, label="ColEmbed", **mk),
                   Line2D([], [], color=MIDNIGHT, marker="s", ms=3.8, lw=1.2, label="NemoRet", **mk),
                   Line2D([], [], color=SLATE, marker="v", ms=4.0, lw=1.2, label="NemoRet-1B", **mk),
                   Line2D([], [], color=MIST, marker="^", ms=4.0, lw=1.2, label="4b-v2", **mk),
                   Line2D([], [], color=FJORD, marker="D", ms=3.6, lw=0.9, ls="--", dashes=(3, 2),
                          markerfacecolor=WHITE, markeredgecolor=FJORD, markeredgewidth=0.9,
                          label="PCA"),
                   Line2D([], [], color=MIDNIGHT, marker="*", ms=7.0, ls="", markerfacecolor=WHITE,
                          markeredgecolor=MIDNIGHT, markeredgewidth=0.9, label="heads removed")]
            fig.legend(handles=key, loc="lower center", ncol=6, frameon=False, fontsize=6.4,
                       handlelength=1.1, handletextpad=0.35, columnspacing=0.7, borderaxespad=0.0,
                       labelcolor=SLATE, bbox_to_anchor=(0.5, 0.0))

        # --- rules and gridlines, last: they stop short of the labels set on them --------
        fig.canvas.draw()

        def gap(t):
            gx0, _, gx1, _ = data_box(ax, t)
            return gx0 - GAP_PT * upx, gx1 + GAP_PT * upx

        hrule(ax, margin, gaps=[gap(pca_label)], color=SLATE, lw=0.8, ls=(0, (4, 2.5)),
              zorder=2, label="margin")
        for y in ax.get_yticks():
            if 0 < y < YCAP:
                hrule(ax, y, **GRID)
        hrule(ax, YCAP, gaps=[gap(cap_label)] if cap_label else (), **GRID)
        # the zero line runs under the data and stops at the native band's edge, short of
        # the margin label
        zend = min(nhi, data_box(ax, margin_label)[0] - (PAD_PT + 0.5) * upx)
        ax.plot([XL, zend], [0, 0], color=MIST, lw=0.5, zorder=0.5, label="zero")

        hits = audit(fig, ax)
        for name, what in hits:
            print(f"   OVERLAP: '{name}' hits {what}")
        for t in ax.texts:
            bx0, by0, bx1, by1 = data_box(ax, t)
            print(f"   {t.get_text().replace(chr(10), ' '):>14s}  x {bx0:6.2f}..{bx1:6.2f}"
                  f"  y {by0:8.4f}..{by1:8.4f}")
        if hits:
            raise SystemExit(f"{len(hits)} label collision(s); figure not written")
        fig.savefig(OUT)
        print(f"-> {OUT}  (label audit clean: {len(ax.texts)} labels, {len(ax.lines)} lines)")
        print(f"   crossing {clo:.0f}-{chi:.0f}%, native band {nlo:.0f}-{nhi:.0f}%, "
              f"4b-v2 cap {fb_cap}, y window {YB:.4f}..{YT}, {ppu:.0f} pt per unit")


if __name__ == "__main__":
    main()
