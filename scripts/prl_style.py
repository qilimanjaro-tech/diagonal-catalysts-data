"""Shared figure style for the diagonal-catalyst PRL Letter (revtex4-2).

Matches the compiled manuscript: Computer Modern serif text + CM math
(``mathtext.fontset='cm'``), so axis/tick/label fonts are consistent with the body
text and equations rather than matplotlib's sans-serif default. Order curves use a
colorblind-safe Okabe-Ito palette (keeping the blue->green->orange->red progression),
with the H_P / reinforced-problem baseline in black and dashed (redundant encoding, so
the figures read in grayscale too). Fonts are embedded as Type42 for Overleaf
portability.

This adapts the scientific-visualization skill's principles (final-size point sizes,
minimal chart junk, colorblind palette, vector output) to a *serif* PRL rather than the
skill's sans-serif Nature default -- the request was consistency with this paper's text.
"""
import matplotlib as mpl

# Okabe-Ito colorblind-safe palette, ordered to preserve the familiar
# blue -> green -> orange -> red progression across catalyst orders.
ORDER_COLORS = {2: "#0072B2", 3: "#009E73", 4: "#E69F00", 5: "#D55E00"}
BASELINE_COLOR = "black"          # H_P / reinforced-problem control (always dashed)


def apply_prl_style():
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["cmr10", "STIX Two Text", "DejaVu Serif"],
        "mathtext.fontset": "cm",            # Computer Modern math, matches revtex
        "axes.formatter.use_mathtext": True,  # tick numbers via CM math (proper minus sign)
        "axes.unicode_minus": False,
        "axes.linewidth": 0.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.45,
        "ytick.minor.width": 0.45,
        "grid.linewidth": 0.4,
        "grid.alpha": 0.3,
        "legend.frameon": False,
        "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.0,
        "pdf.fonttype": 42,                  # embed TrueType (Type42): portable on Overleaf
        "ps.fonttype": 42,
    })
