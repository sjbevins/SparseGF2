"""What the panel scripts share: the canvas of the whole figure (one row of two panels, (a) 1.15 times as wide as (b)),
its style, the colors (the Letter's Fig. 4: plum for the sizes, green for the pooled curve), the tint rule of the sizes
and their strip key, the panel labels, and how the files are saved."""
import logging
import math

import matplotlib

matplotlib.use("Agg")
logging.getLogger("fontTools").setLevel(logging.ERROR)  # quiet notes from font subsetting
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402

STYLE = {  # the paper's style: Computer Modern from matplotlib's own fonts, no LaTeX
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.unicode_minus": False,
    "axes.formatter.use_mathtext": True,
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.45,
    "ytick.minor.width": 0.45, "xtick.major.size": 2.6, "ytick.major.size": 2.6, "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
    "ytick.right": True, "lines.linewidth": 1.0, "savefig.dpi": 300, "pdf.fonttype": 42,
    "legend.frameon": False, "axes.labelpad": 2.0,
}
plt.rcParams.update(STYLE)

FS = 7  # the base font size of the panels
W, H = 8.194266927083335, 2.15  # in: the canvas on which the SM's figure, cut to its bounding box, is 6.8 in wide (exact)
PLUM, GREEN = "#762A83", "#1B7837"  # the Letter's Fig. 4 colors: the sizes in (a), the pooled curve in (b)
SIZES = [64, 96, 128, 160, 192, 224, 256, 384, 512]
SLO = 0.3  # the tint rule of the Letter's Figs. 2-4: the smallest size is the color mixed with white, SLO of it
DOT_J = 10  # the angle marked in (b): theta_10 = 10 pi/98, beta = 0.099


def tint(h, f):
    """the color h ("#rrggbb") mixed with white, f of it"""
    return "#" + "".join(format(int(math.floor(255 - f * (255 - int(h[i:i + 2], 16)) + 0.5)), "02x") for i in (1, 3, 5))


SHADE = {n: to_rgb(tint(PLUM, SLO + (1 - SLO) * k / (len(SIZES) - 1))) for k, n in enumerate(SIZES)}  # light = small n


def figure():
    """The whole figure: (a) the ratio against 2 n beta, (b) the share of the drop against theta."""
    fig, axs = plt.subplots(1, 2, figsize=(W, H), gridspec_kw={"wspace": 0.33, "width_ratios": [1.15, 1]})
    return fig, axs


def read(path):
    """A panel CSV as a structured array, one field per column."""
    return np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")


def strip(ax, cols, rect, lo, hi, fs):
    """the sizes' colors as one strip (as the Letter's Fig. 4 size key), in axes fraction rect; lo and hi under its ends"""
    k = ax.inset_axes(rect)
    k.imshow(np.array([[to_rgb(c) for c in cols]]), aspect="auto", interpolation="nearest")
    k.set_xticks([])
    k.set_yticks([])
    for sp in k.spines.values():
        sp.set_visible(False)
    ax.text(rect[0], rect[1] - 0.03, lo, transform=ax.transAxes, ha="left", va="top", fontsize=fs)
    ax.text(rect[0] + rect[2], rect[1] - 0.03, hi, transform=ax.transAxes, ha="right", va="top", fontsize=fs)


def finish(ax, s, y, va):
    """the tick sizes of every panel, and its label (s) at the right"""
    ax.tick_params(which="both", labelsize=FS - 0.5, pad=1.5, length=2)
    ax.tick_params(which="minor", length=1.2)
    ax.text(0.96, y, f"({s})", transform=ax.transAxes, ha="right", va=va, fontsize=8)


def _save(fig, stem, box, pad):
    with plt.rc_context({"svg.hashsalt": "figS7"}):  # fixed SVG ids and no dates: the same figure gives the same files
        fig.savefig(f"{stem}.pdf", bbox_inches=box, pad_inches=pad, metadata={"CreationDate": None})
        fig.savefig(f"{stem}.svg", bbox_inches=box, pad_inches=pad, metadata={"Date": None})
        fig.savefig(f"{stem}.png", bbox_inches=box, pad_inches=pad, dpi=300)


def save(fig, stem):
    """The whole figure: stem.pdf, .svg (vector) and .png (300 dpi), cut to its bounding box with 0.02 in around it."""
    _save(fig, stem, "tight", 0.02)


def save_panel(fig, ax, stem):
    """A panel's part of the whole figure, cut to its labels; the other panel is hidden so that none shows inside."""
    for a in fig.axes:
        a.set_visible(a is ax)
    fig.canvas.draw()  # the top axis of (b) is placed at draw time
    box = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted()).padded(0.02)
    _save(fig, stem, box, 0)
