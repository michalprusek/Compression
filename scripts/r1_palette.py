"""The study's one colour system, shared by every figure script (paper and diagnostics).

It is the Nordic palette of github.com/veselm73/sujbot-papers (paper/palette.py and
paper/colors.tex there are the source of truth; the THEME_* block below mirrors them and must
be kept in sync): a 60:30:10 scheme on paper white, with ONE accent. Midnight is structure
(ink, axes, the uncompressed reference), fjord blue is the signal (one highlighted series per
panel), slate and mist are support neutrals, and nothing else is ever introduced -- its chart
rule caps a panel at four colours, midnight / fjord / slate / mist, in that order.

So hue carries ROLE, not identity. What a line IS is carried by its marker shape and the legend
(the same marker for a family in every figure), and every figure therefore survives greyscale
print. The roles this paper gives the four colours:

    midnight   structure: the uncompressed run (full), the heaviest recipe in a panel (the 3-op
               stack), hollow for the PCA-rotation contrast points, and all text/axes
    fjord      signal: the sign code (binary) -- the recipe the paper's headline turns on
               (8x certifies on the wide encoder and fails on the narrow ones), the truncation
               curve of fig_doseresp, and the FDE-only collapse in the FDE panels (the
               "dangerous end carries the accent" rule of the theme)
    slate      the mid-weight recipe of a panel (EigQ-b, PCA->PQ), the margin rule, CI bands,
               secondary text
    mist       de-emphasised: the lightest recipe (pool50), the Haar-random control (hollow),
               grid lines, the neutral wash

Family -> (colour, marker):

    full    midnight        *    pool    mist            s     sign    fjord      o
    eq      slate           X    pca     midnight hollow v     pcapq   slate      ^
    stack   midnight        D    rq      mist hollow     P
    fde     FDE only fjord v, ->rescore-20 mist D, ->rescore-100 slate P  (safe -> dangerous
            reads slate, mist, fjord: rescoring recovers, the bare sketch collapses)

No panel puts two same-coloured filled series together without distinct markers, and the
paper's two figures use at most one of each: fig_deficit (a) mist/slate/fjord/midnight,
(b) mist/fjord/slate/midnight; fig_doseresp fjord curve + hollow midnight points.

The dataviz validator is not the right instrument for a role-based palette (it gates hue-coded
identity: the three neutrals fail its chroma floor and midnight its lightness band, by design).
What it does say, on white, all pairs (2026-08-21): worst CVD dE 20.3 (deutan, slate<->fjord),
worst normal-vision dE 20.4 -- the four are ordered by lightness and so separate under every
CVD simulation -- and mist is 2.56:1 against white, so it never carries a series alone: it is
always paired with its marker and a legend entry (the relief the validator asks for).
"""

# ---- the Nordic palette, mirrored from sujbot-papers/paper/palette.py -----------------------
THEME_ARCTIC = "#FFFFFF"       # 60% dominant: paper white
THEME_MIDNIGHT = "#141A2A"     # 30% structural: midnight (body, axes, ink)
THEME_FJORD = "#2563EB"        # 10% accent: fjord blue (focal series, signal)
THEME_DEEP_ARCTIC = "#EDF0F5"  # zebra rows, light callout fills
THEME_SLATE = "#475569"        # secondary text, CI bands, mid neutral
THEME_MIST = "#94A3B8"         # grid lines, de-emphasised, lightest neutral
THEME_PARCHMENT = "#FCFDFE"    # near-white callout backdrop

# ---- chrome -------------------------------------------------------------------------------
INK = THEME_MIDNIGHT    # primary: axis labels, point labels, the full-reference line
INK2 = THEME_SLATE      # secondary: legend text, the margin rule, annotations
MUTED = THEME_MIST      # de-emphasised series, the rq control, "other", axis baseline
GRID = THEME_MIST       # grid lines (drawn at low alpha, see RC_CHROME)
AXIS = THEME_MIST       # zero line / baseline
SURFACE = THEME_ARCTIC  # the printed page

# ---- roles ------------------------------------------------------------------------------------
C_SIGNAL = THEME_FJORD
C_STRUCTURE = THEME_MIDNIGHT
C_MID = THEME_SLATE
C_LIGHT = THEME_MIST

# ---- family colours ---------------------------------------------------------------------------
C_FULL = C_STRUCTURE
C_POOL = C_LIGHT
C_SIGN = C_SIGNAL
C_EQ = C_MID
C_PCA = C_STRUCTURE      # drawn HOLLOW (see HOLLOW)
C_PCAPQ = C_MID
C_STACK = C_STRUCTURE
C_RQ = C_LIGHT           # drawn HOLLOW
C_BASELINE = C_MID
C_OTHER = C_LIGHT

# Families drawn as hollow markers (white face, coloured edge): the contrast points and the
# control, so they read as "not a recipe on the same footing" even where a colour repeats.
HOLLOW = {"pca", "rq"}

# FDE family: three depths of one recipe, ordered safe -> dangerous as slate, mist, fjord.
FDE_RAMP = {"fde": C_SIGNAL, "fde-rs20": C_LIGHT, "fde-rs100": C_MID}
M_FDE = {"fde": "v", "fde-rs20": "D", "fde-rs100": "P"}

# References and washes.
C_MARGIN = C_MID                  # the certification margin: a dashed neutral rule
LS_MARGIN = (0, (4, 2.5))
C_REF = C_STRUCTURE               # the uncompressed run drawn as a dashed line
WASH_NEUTRAL, A_NEUTRAL = C_LIGHT, 0.35    # a reference interval (native 128-d band)
WASH_SIGNAL, A_SIGNAL = C_SIGNAL, 0.14     # the located result (margin-crossing band)
A_SEED_BAND = 0.18                # min-max over seeds behind a trajectory line

# ---- families: (colour, marker, legend label) --------------------------------------------------
FAMILY = {
    "full":  (C_FULL, "*", "full (int8)"),
    "pool":  (C_POOL, "s", "pool50"),
    "sign":  (C_SIGN, "o", "sign (bin/xb)"),
    "eq":    (C_EQ, "X", "EigQ-$b$"),
    "pca":   (C_PCA, "v", "PCA"),
    "pcapq": (C_PCAPQ, "^", "PCA$\\to$PQ"),
    "stack": (C_STACK, "D", "3-op stack"),
    "rq":    (C_RQ, "P", "rq-$b$ (control)"),
}
HUE = {k: v[0] for k, v in FAMILY.items()}
MARKER = {k: v[1] for k, v in FAMILY.items()}

# Fixed order for anything that is not a recipe family (one line per (model, dataset) pair in
# the diagnostics): the theme's series order, assigned in sequence and never cycled; past four,
# fold into C_OTHER.
CATEGORICAL = [C_STRUCTURE, C_SIGNAL, C_MID, C_LIGHT]

BASELINE_METHODS = {"dense", "dense_rerank"}


def family_of(method: str) -> str:
    """Map a MethodSpec.name (scripts/r1_grid.py's expand_grid) to its family. Order
    matters: 'pcapq...' must be tested before the plain 'pca...' prefix, and 'stack-...'
    before the operators it is built from."""
    if method == "full":
        return "full"
    if method in BASELINE_METHODS:
        return "baseline"
    if method.startswith("stack"):
        return "stack"
    if method.startswith("fde"):
        return "fde"
    if method.startswith("pcapq") or method.startswith("pq"):
        return "pcapq"
    if method.startswith("pca"):
        return "pca"
    if method.startswith("bin") or method.startswith("xb"):  # bin, binsym, bin-pcaN, xb2
        return "sign"
    if method.startswith("pool"):
        return "pool"
    if method.startswith("eq"):
        return "eq"
    if method.startswith("rq"):
        return "rq"
    return "other"


def hue_of(method: str) -> str:
    """Colour for a method name; the FDE variants resolve to their ramp step."""
    fam = family_of(method)
    if fam == "fde":
        for key in ("fde-rs100", "fde-rs20"):
            if method.endswith(key[3:]):  # "-rs100" / "-rs20" suffix
                return FDE_RAMP[key]
        return FDE_RAMP["fde"]
    if fam == "baseline":
        return C_BASELINE
    return HUE.get(fam, C_OTHER)


# ---- matplotlib chrome shared by every figure ----------------------------------------------
# Mirrors apply_rc_defaults() in sujbot-papers (midnight axes, labels and ticks; top/right
# spines off; white surface). Font sizes are NOT here: each figure sets its own against its
# on-page scale (see the geometry contracts in r1_paper_assets.py / r1_gen_doseresp_fig.py).
RC_CHROME = {
    "pdf.fonttype": 42,          # TrueType, not Type 3: Springer rejects Type 3
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": THEME_MIDNIGHT,
    "axes.linewidth": 0.6,
    "axes.labelcolor": THEME_MIDNIGHT,
    "axes.titlecolor": THEME_MIDNIGHT,
    "xtick.color": THEME_MIDNIGHT,
    "ytick.color": THEME_MIDNIGHT,
    "text.color": THEME_MIDNIGHT,
    "axes.facecolor": THEME_ARCTIC,
    "figure.facecolor": THEME_ARCTIC,
    "savefig.facecolor": THEME_ARCTIC,
    "grid.color": THEME_MIST,
    "grid.alpha": 0.35,
    "grid.linewidth": 0.5,
    "legend.labelcolor": THEME_MIDNIGHT,
}
