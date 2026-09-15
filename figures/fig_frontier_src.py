"""Plot the storage frontier (Figure 1): every checkpoint's index on a log byte axis, from its
native int8 form to its largest certified one, with the certified nDCG@10 as a column.

Reads paper/tables/storage.tex, so the figure cannot disagree with Table 2: every mark IS a cell
of that table. Run from the paper worktree:

    python figures/fig_frontier_src.py [OUT.pdf]          # DESIGN=rows (default)
    DESIGN=scatter python figures/fig_frontier_src.py     # the 2026-09-15 morning design

DESIGN=rows (the paper's choice, "version C" of three variants shown on 2026-09-15): one row
per released checkpoint, head-less rows first, hollow marker at the native index and a filled
one at the largest index certified under correction, joined by a path; the three checkpoints
that were also re-embedded without their heads carry a second, dotted path on the same row
(hollow circle = the head-less index uncompressed, star = binarized), 1.6 pt above the parent's
solid path because on two rows the star lies LEFT of the parent's hollow square -- the binarized
head-less index is smaller than the native projected one, which is Sec. 5's result. The dense
bi-encoder is a dashed vertical rule at 8 KB, its quality in the rule's label. The nDCG@10 column
prints the certified index's quality, and "a / b" on the three double rows = projected / head
removed. Groups are named by the marker key under the axis, not by title rows. 11 rows at a
6.6 pt pitch, canvas 1.71 in tall (the scatter was 1.62 in).

DESIGN=scatter: nDCG@10 against KB per page, native (hollow) -> certified (filled) per
checkpoint, stars for the bypassed indexes, a diamond for the dense index, direct labels.

Why it exists (2026-09-15, after the mock ECIR reviews): the least specialist reviewer asked for
one summary figure, bytes against quality, both groups and the bypassed points, and a plain
statement of the finding; the efficiency reviewer asked where the dense baseline sits. Table 2
holds the same numbers, but a reader sees the shape here in a second: head-less checkpoints
travel far (8x) and still end right of every projected one, the projected ones travel little and
end at 47-106 KB, two bypassed stars sit above their parents' filled squares, and the dense point
is the floor at 8 KB.

Design contract, as fig_doseresp_src.py: the Nordic role palette (fjord = the head-less group,
midnight = projected; identity otherwise by marker shape and direct label, so it survives
greyscale); canvas exactly 0.84\\linewidth (llncs \\textwidth 12.2 cm), saved without a tight
bbox so type prints at its nominal size; no text on anything, enforced by audit(), which refuses
to write the file on a hit. No key: the caption states the marker semantics and every series
the prose names is labelled directly. x is log (8 KB to 5.4 MB per page); y linear.
"""
import os
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.markers import MarkerStyle  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

MIDNIGHT = "#141A2A"
FJORD = "#2563EB"
SLATE = "#475569"
MIST = "#94A3B8"
WHITE = "#FFFFFF"

HERE = Path(__file__).resolve().parent
TABLE = HERE.parent / "tables" / "storage.tex"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "fig_frontier.pdf"

FIG_W, FIG_H = 4.035, 1.62
XL, XR = 5.6, 9000.0      # KB per page, log axis
YB, YT = 0.395, 0.678     # nDCG@10
PAD_PT = 1.0
GAP_PT = 1.5              # a gridline stops this far short of a label set on it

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
    "xtick.minor.size": 1.5,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4,
    "xtick.major.pad": 2.0,
    "ytick.major.pad": 2.0,
    "axes.labelpad": 2.5,
}
LABEL_FS = 7.0
SMALL_FS = 6.4


def num(cell):
    cell = cell.replace("{,}", "").replace("$", "").replace("\\textsuperscript{b}", "").strip()
    return float(cell)


def read_table():
    """Rows of storage.tex by group: (encoder, d, native_kb, native_ndcg, recipe, ratio,
    final_kb, final_ndcg)."""
    groups, cur = {}, None
    for line in TABLE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        m = re.match(r"\\multicolumn\{9\}.*\\emph\{([^:}]+)", line)
        if m:
            cur = m.group(1).strip()
            groups[cur] = []
            continue
        if (not line or line.startswith(("%", "\\", "&")) or "&" not in line
                or "\\multicolumn" in line or line.startswith("Encoder")):
            continue
        cells = [c.strip() for c in line.rstrip("\\").split("&")]
        assert len(cells) == 9 and cur, line
        enc = cells[0].replace("\\ ", " ")
        rec = cells[4]
        groups[cur].append((enc, num(cells[1]), num(cells[2]), num(cells[3]), rec,
                            None if rec == "--" else num(cells[5]), num(cells[6]), num(cells[7])))
    return groups


def data_box(ax, t):
    bb = t.get_window_extent(ax.figure.canvas.get_renderer())
    (x0, y0), (x1, y1) = ax.transData.inverted().transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
    return x0, y0, x1, y1


def marker_boxes(ln, px):
    mk = ln.get_marker()
    if mk in (None, "", "None", " "):
        return []
    style = MarkerStyle(mk)
    ext = style.get_path().transformed(style.get_transform()).get_extents()
    size = ln.get_markersize() * px
    mew = ln.get_markeredgewidth() * px / 2
    xy = ln.get_transform().transform(ln.get_xydata())
    return [Bbox.from_extents(x + ext.x0 * size - mew, y + ext.y0 * size - mew,
                              x + ext.x1 * size + mew, y + ext.y1 * size + mew)
            for x, y in xy]


def audit(fig, ax, pad_pt=PAD_PT):
    """Every label box against every line, marker, spine, tick, tick label, axis label, the
    canvas edge and every other label. Empty list = clean."""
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
        for tick in axis.get_major_ticks() + axis.get_minor_ticks():
            if tick.tick1line.get_visible():
                for mb in marker_boxes(tick.tick1line, px):
                    furniture.append((f"tick {tick.label1.get_text()}", mb))
            if tick.label1.get_visible() and tick.label1.get_text():
                furniture.append((f"tick label {tick.label1.get_text()}",
                                  tick.label1.get_window_extent(r)))
        furniture.append((axis.label.get_text().replace("\n", " "),
                          axis.label.get_window_extent(r)))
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


def scatter():
    g = read_table()
    headless = g["Head-less"]
    projected = g["Projected"]
    bypassed = g["Head bypassed"]
    dense = g["Reference"]
    assert len(headless) == 3 and len(projected) == 8 and len(bypassed) == 3 and len(dense) == 1

    with plt.rc_context(RC):
        fig = plt.figure(figsize=(FIG_W, FIG_H))
        ax = fig.add_axes([0.118, 0.205, 0.870, 0.770])
        ax.set_xscale("log")
        ax.set_xlim(XL, XR)
        ax.set_ylim(YB, YT)
        import math
        ppd = ax.get_position().width * FIG_W * 72 / math.log10(XR / XL)   # points per decade
        ppu = ax.get_position().height * FIG_H * 72 / (YT - YB)             # points per y unit

        # --- the released checkpoints: native (hollow) -> certified (filled) --------------
        def segment(row, color, marker, ms, z):
            enc, d, nkb, nnd, rec, ratio, fkb, fnd = row
            ax.plot([nkb, fkb], [nnd, fnd], "-", color=color, lw=0.9, alpha=0.75, zorder=z,
                    solid_capstyle="round", label=f"segment {enc}")
            ax.plot([nkb], [nnd], marker, ms=ms, color=color, markerfacecolor=WHITE,
                    markeredgecolor=color, markeredgewidth=0.9, zorder=z + 0.2, ls="",
                    label=f"native {enc}")
            ax.plot([fkb], [fnd], marker, ms=ms, color=color, markerfacecolor=color,
                    markeredgecolor=WHITE, markeredgewidth=0.7, zorder=z + 0.3, ls="",
                    label=f"certified {enc}")

        for row in projected:
            segment(row, MIDNIGHT, "s", 3.6, 3.0)
        for row in headless:
            segment(row, FJORD, "o", 4.4, 3.5)
        # --- heads removed and binarized: stars, as in the dose-response figure ----------
        for enc, d, nkb, nnd, rec, ratio, fkb, fnd in bypassed:
            ax.plot([fkb], [fnd], "*", ms=7.0, color=MIDNIGHT, markerfacecolor=WHITE,
                    markeredgecolor=MIDNIGHT, markeredgewidth=0.9, zorder=4.2, ls="",
                    label=f"star {enc}")
        # --- the dense bi-encoder ------------------------------------------------------
        (enc, d, nkb, nnd, rec, ratio, fkb, fnd), = dense
        ax.plot([fkb], [fnd], "D", ms=4.2, color=SLATE, markerfacecolor=SLATE,
                markeredgecolor=WHITE, markeredgewidth=0.7, zorder=4.1, ls="", label="dense")

        # --- direct labels --------------------------------------------------------------
        by = {r[0]: r for r in headless + projected}
        T = dict(fontsize=LABEL_FS, zorder=6, clip_on=False)

        def at(enc, dx_pt, dy_pt, ha, va, which="native", text=None, color=MIDNIGHT, fs=None):
            r = by[enc]
            x, y = (r[2], r[3]) if which == "native" else (r[6], r[7])
            kw = dict(T)
            if fs:
                kw["fontsize"] = fs
            return ax.annotate(text or enc, (x, y), xytext=(dx_pt, dy_pt),
                               textcoords="offset points", ha=ha, va=va, color=color, **kw)

        at("ColEmbed", 0, 5.0, "center", "bottom", color=FJORD)         # above its native
        at("NemoRet", 0, -5.0, "center", "top", color=FJORD)            # below its native
        at("4b-v2", 5.2, -1.9, "left", "center", color=FJORD, fs=SMALL_FS)  # right of its native,
        # between ColEmbed's native circle above and NemoRet's segment below (9.8 pt of room)
        at("Tomoro-8B", 0, 4.6, "center", "bottom", which="certified")  # above its certificate
        at("ColNomic", -4.6, -1.9, "right", "center", which="certified")  # under Tomoro-8B's square
        at("ColPali", -4.6, 0, "right", "center", which="certified")
        at("ColSmol", 4.6, 0, "left", "center", which="native")
        at("ColModernVBERT", 4.6, 0, "left", "center", which="native")
        ax.annotate("dense", (fkb, fnd), xytext=(4.6, -1.5), textcoords="offset points",
                    ha="left", va="center", color=SLATE, **T)
        star_cp = [r for r in bypassed if r[0] == "ColPali"][0]
        # right of the ColPali star and raised, so it clears ColSmol's label below-left
        ax.annotate("heads removed,\nbinarized", (star_cp[6], star_cp[7]), xytext=(6.0, 7.0),
                    textcoords="offset points", ha="left", va="center", color=MIDNIGHT,
                    linespacing=1.0, **T)

        # --- axes -----------------------------------------------------------------------
        ax.set_xlabel("index size, KB per page (log)")
        ax.set_ylabel("nDCG@10")
        ax.set_xticks([10, 100, 1000])
        ax.set_xticklabels(["10", "100", "1{,}000".replace("{,}", ",")])
        ax.set_xticks([20, 30, 40, 50, 60, 70, 80, 90, 200, 300, 400, 500, 600, 700, 800, 900,
                       2000, 3000, 4000, 5000, 6000, 7000, 8000], minor=True)
        ax.set_xticklabels([], minor=True)
        ax.set_yticks([0.40, 0.50, 0.60])
        ax.set_yticklabels(["0.40", "0.50", "0.60"])
        ax.spines["left"].set_bounds(0.40, 0.65)
        ax.spines["bottom"].set_bounds(XL, XR)
        ax.grid(False)

        # --- gridlines last, recessive, gapped GAP_PT short of any label set on them --------
        fig.canvas.draw()
        for y in (0.45, 0.50, 0.55, 0.60, 0.65):
            gaps = []
            for t in ax.texts:
                x0, y0, x1, y1 = data_box(ax, t)
                if y0 - (PAD_PT + 0.6) / ppu <= y <= y1 + (PAD_PT + 0.6) / ppu:
                    gaps.append((x0 / 10 ** (GAP_PT / ppd), x1 * 10 ** (GAP_PT / ppd)))
            xs = [XL]
            for g0, g1 in sorted(gaps):
                xs += [max(g0, XL), min(g1, XR)]
            xs.append(XR)
            for a, b in zip(xs[0::2], xs[1::2]):
                if b > a:
                    ax.plot([a, b], [y, y], color=MIST, alpha=0.35, lw=0.5, zorder=0.4,
                            label="grid")

        hits = audit(fig, ax)
        for name, what in hits:
            print(f"   OVERLAP: '{name}' hits {what}")
        for t in ax.texts:
            bx0, by0, bx1, by1 = data_box(ax, t)
            print(f"   {t.get_text().replace(chr(10), ' '):>24s}  x {bx0:8.1f}..{bx1:8.1f}"
                  f"  y {by0:6.3f}..{by1:6.3f}")
        if hits:
            raise SystemExit(f"{len(hits)} label collision(s); figure not written")
        fig.savefig(OUT)
        fig.savefig(OUT.with_suffix(".png"), dpi=300)
        print(f"-> {OUT}  (label audit clean: {len(ax.texts)} labels)")


def rows():
    g = read_table()
    headless, projected, bypassed = g["Head-less"], g["Projected"], g["Head bypassed"]
    (denc, dd, dnkb, dnnd, drec, dratio, dfkb, dfnd), = g["Reference"]
    assert len(headless) == 3 and len(projected) == 8 and len(bypassed) == 3
    bypass_of = {r[0]: r for r in bypassed}
    ROW, GAP = 6.6, 3.0                 # row pitch (5.8 pt names, 5.5 pt values), block gap
    blocks = [("head-less", headless), ("projected", projected)]
    n_rows = sum(len(b) for _, b in blocks)
    plot_pt = n_rows * ROW + (len(blocks) - 1) * GAP + 2
    top_pt, bottom_pt = 9.5, 36.0       # column header + dense label above; ticks, x label, key below
    fig_h = (plot_pt + top_pt + bottom_pt) / 72
    MK = dict(markeredgecolor=WHITE, markeredgewidth=0.7)
    DOTTED = (0, (1.0, 1.2))

    with plt.rc_context(RC):
        fig = plt.figure(figsize=(FIG_W, fig_h))
        L, R = 0.215, 0.835             # row names at the left, the nDCG@10 column at the right
        ax = fig.add_axes([L, bottom_pt / 72 / fig_h, R - L, plot_pt / 72 / fig_h])
        ax.set_xscale("log")
        ax.set_xlim(XL, XR)
        y, ticks, names, table, seps = plot_pt - 1, [], [], [], []
        for bi, (title, rws) in enumerate(blocks):
            if bi:
                seps.append(y - GAP / 2)
                y -= GAP
            for r in rws:
                y -= ROW / 2
                table.append((y, title, r))
                ticks.append(y)
                names.append(r[0])
                y -= ROW / 2
        ax.set_ylim(0, plot_pt)
        ax.set_yticks(ticks)
        ax.set_yticklabels(names, fontsize=5.8)
        ax.tick_params(axis="y", length=0, pad=3)
        for sy in seps:
            ax.plot([XL, XR], [sy, sy], color=MIST, alpha=0.5, lw=0.5, zorder=0.4, label="sep")
        # the dense index: one rule at 8 KB, its quality in the label
        ax.plot([dfkb, dfkb], [0, plot_pt], ls=(0, (4, 2.5)), color=SLATE, lw=0.8, zorder=1.5,
                label="dense")
        ax.text(dfkb * 1.12, plot_pt + 1.2, f"dense bi-encoder: {dfkb:.0f} KB, {dfnd:.3f}",
                ha="left", va="bottom", fontsize=SMALL_FS, color=SLATE, zorder=6)

        def path(yy, nkb, fkb, color, native_marker, final_marker, ms, enc, star=False):
            ax.plot([nkb, fkb], [yy, yy], ls=DOTTED if star else "-", color=color, lw=0.9,
                    alpha=0.75, zorder=2, solid_capstyle="round", label=f"segment {enc}")
            ax.plot([nkb], [yy], native_marker, ms=ms, color=color, markerfacecolor=WHITE,
                    markeredgecolor=color, markeredgewidth=0.9, zorder=3, ls="",
                    label=f"native {enc}")
            if star:
                ax.plot([fkb], [yy], final_marker, ms=6.0, color=color, markerfacecolor=WHITE,
                        markeredgecolor=color, markeredgewidth=0.9, zorder=4, ls="",
                        label=f"star {enc}")
            else:
                ax.plot([fkb], [yy], final_marker, ms=ms, color=color, markerfacecolor=color,
                        zorder=4, ls="", label=f"certified {enc}", **MK)

        for yy, title, r in table:
            enc, d, nkb, nnd, rec, ratio, fkb, fnd = r
            # a row that also carries its head-removed path gets the two paths 1.6 pt apart: the
            # parent's solid path below, the dotted head-removed one above
            dy = 0.8 if enc in bypass_of else 0.0
            if title == "head-less":
                path(yy, nkb, fkb, FJORD, "o", "o", 4.2, enc)
            else:
                path(yy - dy, nkb, fkb, MIDNIGHT, "s", "s", 3.4, enc)
            value = f"{fnd:.3f}"
            if enc in bypass_of:
                b = bypass_of[enc]
                path(yy + dy, b[2], b[6], MIDNIGHT, "o", "*", 4.0, enc + " no head", star=True)
                value += f" / {b[7]:.3f}"
            ax.text(1.02, yy, value, transform=ax.get_yaxis_transform(), ha="left", va="center",
                    fontsize=5.5, color=SLATE, zorder=6, clip_on=False)
        ax.text(1.02, plot_pt + 1.2, "nDCG@10", transform=ax.get_yaxis_transform(), ha="left",
                va="bottom", fontsize=SMALL_FS, color=SLATE, zorder=6, clip_on=False)
        ax.set_xlabel("index size, KB per page (log)")
        ax.set_xticks([10, 100, 1000])
        ax.set_xticklabels(["10", "100", "1,000"])
        ax.set_xticks([20, 30, 40, 50, 60, 70, 80, 90, 200, 300, 400, 500, 600, 700, 800, 900,
                       2000, 3000, 4000, 5000, 6000, 7000, 8000], minor=True)
        ax.set_xticklabels([], minor=True)
        ax.spines["left"].set_visible(False)
        ax.grid(False)
        fig.legend(handles=[
            Line2D([], [], color=FJORD, marker="o", ms=4.2, lw=0.9, label="head-less", **MK),
            Line2D([], [], color=MIDNIGHT, marker="s", ms=3.4, lw=0.9, label="projected", **MK),
            Line2D([], [], color=MIDNIGHT, marker="o", ms=4.2, ls="", markerfacecolor=WHITE,
                   markeredgecolor=MIDNIGHT, markeredgewidth=0.9, label="native"),
            Line2D([], [], color=MIDNIGHT, marker="s", ms=3.4, ls="", label="certified", **MK),
            Line2D([], [], color=MIDNIGHT, marker="*", ms=6.0, ls=DOTTED, lw=0.9,
                   markerfacecolor=WHITE, markeredgecolor=MIDNIGHT, markeredgewidth=0.9,
                   label="head removed, binarized")],
            loc="lower center", ncol=5, frameon=False, fontsize=6.4, handlelength=1.1,
            handletextpad=0.35, columnspacing=0.8, borderaxespad=0.0, labelcolor=SLATE,
            bbox_to_anchor=(0.5, 0.0))

        # value texts sit 6.6 pt apart, so the audit pad is 0.4 pt here (table leading), not 1 pt
        hits = audit(fig, ax, pad_pt=0.4)
        for name, what in hits:
            print(f"   OVERLAP: '{name}' hits {what}")
        if hits:
            raise SystemExit(f"{len(hits)} label collision(s); figure not written")
        fig.savefig(OUT)
        fig.savefig(OUT.with_suffix(".png"), dpi=300)
        print(f"-> {OUT}  (rows design, label audit clean: {len(ax.texts)} labels, "
              f"canvas {FIG_W:.3f} x {fig_h:.3f} in)")


def main():
    {"rows": rows, "scatter": scatter}[os.environ.get("DESIGN", "rows")]()


if __name__ == "__main__":
    main()
