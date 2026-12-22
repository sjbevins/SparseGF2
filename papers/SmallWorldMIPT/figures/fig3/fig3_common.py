"""Shared by the panel scripts: the colors, the figure's size and style, where each panel goes, the dashed link between
(a) and (c), and saving.

To change a color, edit COLORS below and rerun `python make_fig3.py` (or one panel's script). Any matplotlib color
works: "#0F2E66", "navy", "0.4" (a gray), (0.1, 0.2, 0.4).
"""
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.transforms import Affine2D, Bbox, ScaledTranslation

logging.getLogger("fontTools").setLevel(logging.ERROR)  # quiet font-subsetting notes

# COLORS. RAMP0 and RAMP1 follow Fig. 2's rule: the beta's color mixed with white, 30% of it for the smallest
# size, all of it for the largest
RAMP0 = ("#bcd7f6", "#2079e0")  # beta = 0 in (a), (b), (d): lightest shade and the full color
RAMP1 = ("#facace", "#ef4f5a")  # beta = 1 in (a), (b), (d): lightest shade and the full color
HALF_LINE = "#666666"           # (a): the dashed line at Phi_n = 1/2
ZERO_LINE = "0.4"               # (b): the dashed line at u = 0
COLORMAP = "YlOrBr"             # (c): the map of <l | k > 0>/n
BELOW_MAP = "#B3D2EE"           # (c): below 1/n (fewer than one exposed qubit per code on average)
NO_CODE = "#D2D2D2"             # (c): where no circuit holds a code
HATCH = "#8C8C8C"               # (c): the hatch over it
TENC = "#5DB6E6"                # (c): T_enc (as Fig. 1(c))
T1N_LINE = "#111111"            # (c): T_1/n, and the markers' edges
KEY_EDGE = "#8C8C8C"            # (c): the key's frame
LINK = "#E2489E"                # (a), (c): the dashed link and its stars, (c)'s p_c/2 line and its tick label
LINK_EDGE = "#3A1630"           # (a), (c): the stars' edges
ARROW = "#404040"               # the (a) -> (b) arrow, "rescale"
KEY_MARKER = "#7A7A7A"          # (d): the markers of the graph-count key


def shades(colors, k):
    """k colors from colors[0] (lightest) to colors[1] (darkest), evenly spaced"""
    light, dark = np.array(to_rgb(colors[0])), np.array(to_rgb(colors[1]))
    return [tuple(light + (dark - light) * t) for t in [i / (k - 1) for i in range(k)]]


SIZE = (3.375, 3.15)  # inches: one PRL column
RECT = {"a": [0.12510288065843622, 0.5806349206349206, 0.3426806646714054, 0.36412698412698413],  # each panel's axes:
        "b": [0.6327835453298416, 0.5806349206349206, 0.3532246851228333, 0.36412698412698413],   # [x0, y0, width,
        "c": [0.12510288065843622, 0.0934920634920635, 0.3426806646714054, 0.36412698412698413],  # height], fractions
        "d": [0.6591435964584113, 0.0934920634920635, 0.3268646339942636, 0.36412698412698413]}   # of the figure
LABEL_DX = {"a": -26.061750000000004, "b": -26.863650000000003, "c": -26.061750000000004,  # the letter's left edge,
            "d": -24.858900000000002}                                                      # pt left of the axes
CROP = {"a": (0.0, 129.84, 115.44, 226.8), "b": (126.24, 110.28, 243.0, 226.8),  # each panel's own file: its part
        "c": (0.0, 0.0, 134.16, 118.68), "d": (134.64, 0.0, 243.0, 114.96)}      # of the figure, (x0, y0, x1, y1), pt

plt.rcParams.update({  # Computer Modern from matplotlib's own fonts, no LaTeX
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.unicode_minus": False,
    "axes.formatter.use_mathtext": True, "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.minor.width": 0.45, "ytick.minor.width": 0.45, "xtick.major.size": 2.6,
    "ytick.major.size": 2.6, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5, "xtick.direction": "in",
    "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "lines.linewidth": 1.0, "savefig.dpi": 300,
    "pdf.fonttype": 42, "legend.frameon": False, "axes.labelpad": 2.0})

# the dashed link (magenta, 0.8 pt, on a white casing 1 pt wider) and its stars
LINK_LINE = dict(color=LINK, lw=0.8, ls=(0, (3.0, 1.6)), dash_capstyle="butt", zorder=7,
                 path_effects=[pe.Stroke(linewidth=1.8, foreground="white"), pe.Normal()])
STAR = dict(marker="*", ms=7.0, mfc=LINK, mec=LINK_EDGE, mew=0.5, ls="none", zorder=12, clip_on=False)


def figure():
    return plt.figure(figsize=SIZE)


def points(ax, corner=(0, 1)):
    """A transform for positions in points from a point of the axes (corner, in axes fractions; (0, 1): upper left),
    x to the right, y up. E.g. ax.text(3, -2, "a", transform=points(ax)): 3 pt right of and 2 pt below the upper left."""
    return Affine2D().scale(1 / 72) + ax.figure.dpi_scale_trans + ScaledTranslation(*corner, ax.transAxes)


def panel_label(ax, letter):
    """(letter) above the axes' upper left corner, its left edge LABEL_DX pt from the axes' left edge"""
    ax.text(0.0, 1.02, f"({letter})", transform=ax.transAxes + ScaledTranslation(
        LABEL_DX[letter] / 72, 0, ax.figure.dpi_scale_trans), ha="left", va="bottom", fontsize=8)


def link(ax, T, y_from, y_to, star_y, zorder=7):
    """the dashed link at depth T from y_from to y_to, and its star at (T, star_y)"""
    ax.plot([T, T], [y_from, y_to], **dict(LINK_LINE, zorder=zorder))
    ax.plot([T], [star_y], **STAR)


def save(fig, stem, panel=None):
    """stem.pdf, .svg and .png (600 dpi), cut to the panel's part of the figure if one is given; no dates, so reruns
    give the same files"""
    box = None if panel is None else Bbox.from_extents(*[v / 72 for v in CROP[panel]])
    with plt.rc_context({"svg.hashsalt": "fig3"}):
        fig.savefig(f"{stem}.pdf", bbox_inches=box, metadata={"CreationDate": None})
        fig.savefig(f"{stem}.svg", bbox_inches=box, metadata={"Date": None})
        fig.savefig(f"{stem}.png", bbox_inches=box, dpi=600)
