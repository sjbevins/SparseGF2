"""What the panel scripts share: the canvas of the whole figure ((a) wide on the left, with the ring on the left axis and
beta = 1 on a twin right axis; (b) above (c) on the right, sharing one n axis), its style, the colors of the two ends
(the main text's: the ring blue, beta = 1 red), the line styles of the two fit forms, the panel labels, and how the
files are saved."""
import logging

import matplotlib

matplotlib.use("Agg")
logging.getLogger("fontTools").setLevel(logging.ERROR)  # quiet notes from font subsetting
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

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
W, H = 8.228330867475965, 2.3  # in: the canvas of the SM's figure (exact), cut to its bounding box when saved
ENDS = [0, 1]  # beta = 0 (the ring), then beta = 1: the order in which the SM's figure draws them
COLOR = {0: "#2079E0", 1: "#EF4F5A"}  # the main text's colors of the two ends
LS = {"power": "-", "log": (0, (3, 1.5))}  # the fit forms: A n^eta solid, a + mu ln n dashed
FAVORED = {0: "power", 1: "log"}  # the form each end selects, whose derivatives (b) and (c) draw
NT = [64, 512, 4096, 32768]  # the labeled sizes
XLIM = (50, 42000)  # the n range of every panel


def figure():
    """The whole figure: the axes "a" (ring, left axis) and "a2" (beta = 1, its twin), "b", and "c" (sharing b's n)."""
    fig = plt.figure(figsize=(W, H))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[2.1, 1], wspace=0.24, hspace=0.08)
    a = fig.add_subplot(gs[:, 0])
    b = fig.add_subplot(gs[0, 1])
    c = fig.add_subplot(gs[1, 1], sharex=b)
    return fig, {"a": a, "b": b, "c": c, "a2": a.twinx()}


def read(path):
    """A panel CSV as a structured array, one field per column (empty cells read as nan)."""
    return np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")


def label(ax, s, x, y, va):
    ax.text(x, y, f"({s})", transform=ax.transAxes, ha="left", va=va, fontsize=8)


def _save(fig, stem, box, pad):
    with plt.rc_context({"svg.hashsalt": "figS6"}):  # fixed SVG ids and no dates: the same figure gives the same files
        fig.savefig(f"{stem}.pdf", bbox_inches=box, pad_inches=pad, metadata={"CreationDate": None})
        fig.savefig(f"{stem}.svg", bbox_inches=box, pad_inches=pad, metadata={"Date": None})
        fig.savefig(f"{stem}.png", bbox_inches=box, pad_inches=pad, dpi=300)


def save(fig, stem):
    """The whole figure: stem.pdf, .svg (vector) and .png (300 dpi), cut to its bounding box with 0.02 in around it."""
    _save(fig, stem, "tight", 0.02)


def save_panel(fig, axes, stem):
    """A panel's part of the whole figure, cut to its labels; the other panels are hidden so that none shows inside."""
    for a in fig.axes:
        a.set_visible(a in axes)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    box = Bbox.union([a.get_tightbbox(r) for a in axes]).transformed(fig.dpi_scale_trans.inverted()).padded(0.02)
    _save(fig, stem, box, 0)
