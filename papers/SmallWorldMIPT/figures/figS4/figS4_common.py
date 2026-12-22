"""What the panel scripts share: the canvas of the whole figure (one row of three panels against the depth T, log scale),
its style, the seven angles with their colors (the Letter's Fig. 2), the two sizes (n = 96 light and dashed, n = 256
full and solid), the panel labels, and how the files are saved."""
import logging

import matplotlib

matplotlib.use("Agg")
logging.getLogger("fontTools").setLevel(logging.ERROR)  # quiet notes from font subsetting
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator, NullFormatter  # noqa: E402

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
W = 8.261120238715277  # in: the canvas on which the SM's figure, cut to its bounding box, is 6.8 in wide (exact)
TLIM = (16, 1536)  # the depth axis
ROW = [0, 10, 13, 18, 23, 30, 49]  # the angles theta_j = j pi/98 of the Letter's Fig. 2
COLOR = {0: "#2079e0", 10: "#656ee6", 13: "#9063df", 18: "#b259cc", 23: "#ce51ae", 30: "#e34c87", 49: "#ef4f5a"}
SIZES = {96: (0.45, (0, (3, 1.5))), 256: (1.0, "-")}  # n: (its share of the angle's color, its dash)


def col(j, f=1.0):
    """The color of angle j, mixed with white to the share f (f = 1: the color itself)."""
    c = np.array(to_rgb(COLOR[j]))
    return tuple(1 - f * (1 - c))


def figure():
    """The whole figure: three panels sharing the log depth axis."""
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.0), gridspec_kw={"wspace": 0.36})
    for ax in axs:
        ax.set_xscale("log")
        ax.set_xlim(*TLIM)
        ax.set_xticks([30, 100, 300, 1000], ["30", "100", "300", "1000"])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel(r"$T$", fontsize=FS + 1, labelpad=1)
        ax.tick_params(which="both", labelsize=FS - 0.5, pad=1.5, length=2)
        ax.tick_params(which="minor", length=1.2)
    return fig, axs


def curves(d, value):
    """The rows of one panel CSV as (j, n, T, value) per curve, in the order the SM's figure draws them."""
    for j in ROW:
        for n in SIZES:
            m = (d["j"] == j) & (d["n"] == n)
            yield j, n, d["T"][m], d[value][m]


def alpha_ticks(ax):
    """Exponent ticks every 0.5, minor every 0.25."""
    ax.yaxis.set_major_locator(MultipleLocator(0.5))
    ax.yaxis.set_minor_locator(MultipleLocator(0.25))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:.1f}$"))


def label(ax, s, x=0.04, y=0.95, ha="left", va="top"):
    ax.text(x, y, f"({s})", transform=ax.transAxes, ha=ha, va=va, fontsize=8)


def _save(fig, stem, box, pad):
    with plt.rc_context({"svg.hashsalt": "figS4"}):  # fixed SVG ids and no dates: the same figure gives the same files
        fig.savefig(f"{stem}.pdf", bbox_inches=box, pad_inches=pad, metadata={"CreationDate": None})
        fig.savefig(f"{stem}.svg", bbox_inches=box, pad_inches=pad, metadata={"Date": None})
        fig.savefig(f"{stem}.png", bbox_inches=box, pad_inches=pad, dpi=300)


def save(fig, stem):
    """The whole figure: stem.pdf, .svg (vector) and .png (300 dpi), cut to its bounding box with 0.02 in around it."""
    _save(fig, stem, "tight", 0.02)


def save_panel(fig, ax, stem):
    """A panel's part of the whole figure, cut to its labels; the other panels are hidden so that none shows inside."""
    for a in fig.axes:
        a.set_visible(a is ax)
    fig.canvas.draw()
    box = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted()).padded(0.02)
    _save(fig, stem, box, 0)
