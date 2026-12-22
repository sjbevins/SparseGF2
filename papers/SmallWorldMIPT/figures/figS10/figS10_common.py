"""What the panel scripts share: the canvas of the whole figure (three panels in a row: p_c, nu, and z), its style, the
colors (the main text's Fig. 4 colors, the largest sizes as tints), the y ranges, the drawing of one panel, and how the
files are saved."""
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

FS = 7  # the base font size
W, H = 8.21820854587131, 1.95  # in: the canvas of the SM's figure (exact)
WSPACE = 0.32  # between the panels, in units of the mean axes width
NMAX = [256, 512, 1024]  # the largest size of each fit, drawn in this order
KEYS = ["p_c", "nu", "z"]  # the panels (a), (b), (c)
LAB = {"p_c": r"$p_c$", "nu": r"$\nu$", "z": r"$z$"}
BASE = {"p_c": "#000000", "nu": "#762A83", "z": "#1B7837"}  # the main text's Fig. 4: p_c black, nu plum, z green
TINT = {256: 0.3, 512: 0.65, 1024: 1.0}  # the share of the color mixed with white: n <= 256 light, n <= 1024 full
LIMS = {"p_c": (0.13, 0.40), "nu": (1.0, 4.0), "z": (-0.4, 1.2)}  # the y ranges drawn
LEGEND_LOC = {"p_c": "lower right", "nu": "upper right", "z": "upper right"}


def color(key, nm):
    """the panel's color mixed with white: 1 - t (1 - c) in sRGB, t = TINT[nm]"""
    c = np.array(to_rgb(BASE[key]))
    return tuple(1 - TINT[nm] * (1 - c))


def figure():
    """The whole figure: axes A[0], A[1], A[2] for p_c, nu, and z."""
    fig, A = plt.subplots(1, 3, figsize=(W, H), gridspec_kw={"wspace": WSPACE})
    return fig, A


def read(path):
    """A panel CSV as a structured array, one field per column."""
    return np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")


def draw(ax, key, d):
    """one panel (d: its CSV): for each n_max, the 16-84% band of the refits (alpha 0.3) and the fit (line), against
    theta, with beta = sin^2 theta on the top axis; the y range LIMS[key], the legend, and the panel label"""
    for nm in NMAX:
        c = color(key, nm)
        ax.fill_between(d["theta"], d[f"q16_n{nm}"], d[f"q84_n{nm}"], color=c, alpha=0.3, lw=0,
                        zorder=1 + 0.1 * TINT[nm])
        ax.plot(d["theta"], d[f"fit_n{nm}"], color=c, lw=0.8, zorder=2 + 0.1 * TINT[nm], label=rf"$n\leq{nm}$")
    ax.set_xlim(0, math.pi / 2)
    ax.set_xticks([0, math.pi / 8, math.pi / 4, 3 * math.pi / 8, math.pi / 2])
    ax.set_xticklabels(["0", r"$\pi/8$", r"$\pi/4$", r"$3\pi/8$", r"$\pi/2$"])
    ax.set_xlabel(r"$\theta$", fontsize=FS + 1, labelpad=1)
    ax.set_ylabel(LAB[key], fontsize=FS + 1, labelpad=1)
    ax.tick_params(which="both", labelsize=FS - 0.5, pad=1.5, length=2, top=False)
    tx = ax.secondary_xaxis("top", functions=(lambda t: np.sin(t) ** 2, lambda b: np.arcsin(np.sqrt(np.clip(b, 0, 1)))))
    tx.set_xticks([0, 0.1, 0.5, 1])
    tx.set_xticklabels(["0", "0.1", "0.5", "1"])
    tx.tick_params(labelsize=FS - 1.5, pad=1, length=1.5)
    tx.set_xlabel(r"$\beta$", fontsize=FS, labelpad=1)
    ax.set_ylim(*LIMS[key])
    ax.legend(fontsize=FS - 1.5, frameon=False, loc=LEGEND_LOC[key], handlelength=1.3, labelspacing=0.15,
              borderaxespad=0.2)
    ax.text(0.04, 0.95, f"({'abc'[KEYS.index(key)]})", transform=ax.transAxes, ha="left", va="top", fontsize=8)


def _save(fig, stem, box, pad):
    with plt.rc_context({"svg.hashsalt": "figS10"}):  # fixed SVG ids and no dates: the same figure gives the same files
        fig.savefig(f"{stem}.pdf", bbox_inches=box, pad_inches=pad, metadata={"CreationDate": None})
        fig.savefig(f"{stem}.svg", bbox_inches=box, pad_inches=pad, metadata={"Date": None})
        fig.savefig(f"{stem}.png", bbox_inches=box, pad_inches=pad, dpi=300)


def save(fig, stem):
    """The whole figure: stem.pdf, .svg (vector) and .png (300 dpi), cut to its bounding box with 0.02 in around it."""
    _save(fig, stem, "tight", 0.02)


def save_panel(fig, ax, stem):
    """One panel of the whole figure, cut to its labels with 0.02 in around them; the other panels are hidden."""
    for a in fig.axes:
        a.set_visible(a is ax)
    fig.canvas.draw()
    box = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted()).padded(0.02)
    _save(fig, stem, box, 0)
