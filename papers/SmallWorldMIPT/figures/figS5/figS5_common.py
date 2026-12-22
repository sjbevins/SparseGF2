"""What the panel scripts share: the canvas of the whole figure (one row of two panels, (b) 1.2 times as wide as (a)),
its style, the colors of the two ends (the main text's: the ring blue, beta = 1 red), their keys, the panel labels, and
how the files are saved."""
import logging

import matplotlib

matplotlib.use("Agg")
logging.getLogger("fontTools").setLevel(logging.ERROR)  # quiet notes from font subsetting
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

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
W, H = 8.064492851562502, 2.1  # in: the canvas on which the SM's figure, cut to its bounding box, is 6.8 in wide (exact)
ENDS = [0, 1]  # beta = 0 (the ring), then beta = 1: the order in which the SM's figure draws them
COLOR = {0: "#2079E0", 1: "#EF4F5A"}  # the main text's colors of the two ends
KEY = {0: r"$\beta=0$, $p=0.0728$", 1: r"$\beta=1$, $p=0.1779$"}  # p ~ p_c/2


def figure():
    """The whole figure: (a) <A*>/n against n, (b) the distribution of A*/n."""
    fig, axs = plt.subplots(1, 2, figsize=(W, H), gridspec_kw={"wspace": 0.34, "width_ratios": [1, 1.2]})
    return fig, axs


def read(path):
    """A panel CSV as a structured array, one field per column."""
    return np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")


def label(ax, s, x, ha):
    ax.text(x, 0.96, f"({s})", transform=ax.transAxes, ha=ha, va="top", fontsize=8)


def _save(fig, stem, box, pad):
    with plt.rc_context({"svg.hashsalt": "figS5"}):  # fixed SVG ids and no dates: the same figure gives the same files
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
    fig.canvas.draw()
    box = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted()).padded(0.02)
    _save(fig, stem, box, 0)
