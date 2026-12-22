"""What the panel scripts share: the canvas of the whole figure (one row of three panels against theta, beta on top), its
style, the colors and dashes of the five depth families, the lines with their error bands, the panel labels, and how
the files are saved."""
import logging
from math import pi

import matplotlib

matplotlib.use("Agg")
logging.getLogger("fontTools").setLevel(logging.ERROR)  # quiet notes from font subsetting
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402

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
W = 8.242026577717988  # in: the canvas on which the SM's figure, cut to its bounding box, is 6.8 in wide (exact)
FAM = ["4log2n", "8log2n", "16log2n", "n", "4n"]  # the depth families T(n)
T256 = {"4log2n": 32, "8log2n": 64, "16log2n": 128, "n": 256, "4n": 1024}  # each family's depth at n = 256
TEX = {"4log2n": r"$4\log_2n$", "8log2n": r"$8\log_2n$", "16log2n": r"$16\log_2n$", "n": r"$n$", "4n": r"$4n$"}
COLOR = {"4log2n": "#80cdc1", "8log2n": "#35978f", "16log2n": "#01665e", "n": "#dfa340", "4n": "#a6611a"}
DASH = {m: ("-" if "log" in m else (0, (3.5, 1.5))) for m in FAM}  # logarithmic depths solid, linear ones dashed


def figure():
    """The whole figure: three panels sharing the theta axis below and the beta axis on top."""
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.0), gridspec_kw={"wspace": 0.36})
    for ax in axs:
        ax.set_xlim(-0.03, pi / 2 + 0.03)
        ax.set_xticks([0, pi / 4, pi / 2], ["0", r"$\pi/4$", r"$\pi/2$"])
        ax.set_xticks([pi / 8, 3 * pi / 8], minor=True)
        ax.set_xlabel(r"$\theta$", fontsize=FS + 1, labelpad=1)
        top = ax.secondary_xaxis("top", functions=(lambda t: np.sin(np.clip(t, 0, pi / 2)) ** 2,
                                                   lambda b: np.arcsin(np.sqrt(np.clip(b, 0, 1)))))
        top.set_xticks([0, 0.1, 0.5, 1], ["0", "0.1", "0.5", "1"])
        top.tick_params(labelsize=FS - 1, pad=1, length=1.5)
        top.set_xlabel(r"$\beta$", fontsize=FS, labelpad=1)
        ax.tick_params(which="both", labelsize=FS - 0.5, pad=1.5, length=2)
        ax.tick_params(which="minor", length=1.2)
    return fig, axs


def curve(ax, theta, y, m, se=None):
    """One family's line (and, with se, its band of one standard error)."""
    if se is not None:
        ax.fill_between(theta, y - se, y + se, color=COLOR[m], alpha=0.2, lw=0, zorder=1)
    ax.plot(theta, y, color=COLOR[m], lw=0.8, ls=DASH[m], zorder=2)


def zero_line(ax):
    """A gray line at 0, drawn after the curves: then it leaves the y range of (b), set by its curves, as it is."""
    ax.axhline(0, color="0.5", lw=0.5, zorder=0)


def alpha_axis(ax, ylabel):
    """The exponent panels (a), (c): a gray dashed line at 1 (an extensive distance), ticks every 0.5."""
    ax.axhline(1, color="0.5", lw=0.5, ls=(0, (3, 2)), zorder=0)
    ax.yaxis.set_major_locator(MultipleLocator(0.5))
    ax.yaxis.set_minor_locator(MultipleLocator(0.25))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:.1f}$"))
    ax.set_ylim(-0.6, 1.5)
    ax.set_ylabel(ylabel, fontsize=FS + 1, labelpad=1)


def label(ax, s):
    ax.text(0.04, 0.95, f"({s})", transform=ax.transAxes, ha="left", va="top", fontsize=8)


def _save(fig, stem, box, pad):
    with plt.rc_context({"svg.hashsalt": "figS3"}):  # fixed SVG ids and no dates: the same figure gives the same files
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
    fig.canvas.draw()  # the top axis is placed at draw time
    box = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted()).padded(0.02)
    _save(fig, stem, box, 0)
