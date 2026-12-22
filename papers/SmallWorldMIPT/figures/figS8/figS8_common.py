"""What the panel scripts share: the canvas of the whole figure (two rows of seven axes, one column per angle), its
style, the colors (the main text's Fig. 2: one color per angle, the sizes as its tints), the strip key of the sizes, the
two axes of a column (top: med tau_1 against p; bottom: the collapse against x, with its inset against p), and how the
files are saved."""
import logging
import math

import matplotlib

matplotlib.use("Agg")
logging.getLogger("fontTools").setLevel(logging.ERROR)  # quiet notes from font subsetting
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.ticker import FixedLocator, LogLocator, MaxNLocator, NullFormatter  # noqa: E402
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
FSI = FS - 1.5  # the insets' and the size key's font size
W, H = 8.305093272569442, 2.85  # in: the canvas of the SM's figure (exact)
ANGLES = [0, 10, 13, 18, 23, 30, 49]  # theta_j = j pi/98: the seven angles of the main text's Fig. 2, one per column
COLOR = {0: "#2079e0", 10: "#656ee6", 13: "#9063df", 18: "#b259cc", 23: "#ce51ae", 30: "#e34c87",
         49: "#ef4f5a"}  # the main text's Fig. 2 color of each angle
SIZES = [64, 96, 128, 160, 192, 224, 256, 512, 1024]
SLO = 0.3  # the tint rule of the Letter's Figs. 2-4: the smallest size is the color mixed with white, SLO of it
DASH = (0, (2, 1.5))  # p_c
INSET = [0.47, 0.47, 0.5, 0.5]  # the bottom axes' inset, in its axes fraction
INSET_TICKS = (0.15, 0.2, 0.3, 0.35, 0.4)  # the inset's p ticks: the first two at least 0.015 inside its window


def tint(h, f):
    """the color h ("#rrggbb") mixed with white, f of it"""
    return "#" + "".join(format(int(math.floor(255 - f * (255 - int(h[i:i + 2], 16)) + 0.5)), "02x") for i in (1, 3, 5))


def shades(j):
    """the nine sizes of angle j, light (n = 64) to the full color (n = 1024)"""
    return [to_rgb(tint(COLOR[j], SLO + (1 - SLO) * k / (len(SIZES) - 1))) for k in range(len(SIZES))]


def beta_label(j, beta):
    return r"$\beta=0$" if j == 0 else r"$\beta=1$" if j == 49 else rf"$\beta={beta:.3f}$"


def figure():
    """The whole figure: axes A[0, c] (top) and A[1, c] (bottom) for the angle ANGLES[c]."""
    fig, A = plt.subplots(2, len(ANGLES), figsize=(W, H), gridspec_kw={"wspace": 0.34, "hspace": 0.4})
    return fig, A


def read(path):
    """A panel CSV as a structured array, one field per column."""
    return np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")


def strip(ax, cols, rect):
    """the sizes' colors as one strip (as the Letter's Fig. 4 size key), in axes fraction rect"""
    k = ax.inset_axes(rect)
    k.imshow(np.array([[to_rgb(c) for c in cols]]), aspect="auto", interpolation="nearest")
    k.set_xticks([])
    k.set_yticks([])
    for sp in k.spines.values():
        sp.set_visible(False)


def ticks(ax):
    ax.tick_params(which="both", labelsize=FS - 1, pad=1.2, length=2)
    ax.tick_params(which="minor", length=1.1)


def top(ax, j, d, c, f):
    """med tau_1 against p (log axis) at each size: the cells with their error bars (d), the fit (c, lines), p_c
    (dashed) and its 16-84% range over the graph resamples (gray, f); the angle's label and its size key above."""
    sh, first = shades(j), j == ANGLES[0]
    n, p = d["n"], d["p"]
    ax.axvspan(float(f["p_c_q16"]), float(f["p_c_q84"]), color="0.8", lw=0, zorder=0)
    ax.axvline(float(f["p_c"]), color="0.35", lw=0.45, ls=DASH, zorder=0)
    for i, N in enumerate(SIZES):
        m, k = n == N, c["n"] == N
        o = np.argsort(p[m])
        ax.plot(c["p"][k], c["med_tau1_fit"][k], color=sh[i], lw=0.45, zorder=2 + 0.01 * i)
        ax.errorbar(p[m][o], d["med_tau1"][m][o], [d["err_lo"][m][o], d["err_hi"][m][o]], fmt="o", ms=1.3, lw=0.4,
                    capsize=0, color=sh[i], mew=0, zorder=3 + 0.01 * i)
    ax.set_yscale("log")
    ax.set_ylim(6, 1.6e4)
    ax.yaxis.set_major_locator(FixedLocator([10, 100, 1000, 10000]))
    ax.yaxis.set_minor_locator(LogLocator(subs=range(2, 10)))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 5, 10]))
    ax.set_xlabel(r"$p$", fontsize=FS, labelpad=0.5)
    if not first:
        ax.tick_params(labelleft=False)
    ax.set_title(beta_label(j, float(f["beta"])), fontsize=FS, pad=16.5, color=COLOR[j])
    strip(ax, sh, [0.0, 1.13, 1.0, 0.065])
    if first:  # the sizes' values under the first strip, and its title
        ax.text(0.0, 1.115, r"$64$", transform=ax.transAxes, ha="left", va="top", fontsize=FSI)
        ax.text(1.0, 1.115, r"$1024$", transform=ax.transAxes, ha="right", va="top", fontsize=FSI)
        ax.text(-0.05, 1.1625, r"$n$", transform=ax.transAxes, ha="right", va="center", fontsize=FS)
        ax.set_ylabel(r"$\mathrm{med}\,\tau_1$", fontsize=FS, labelpad=1)
    ticks(ax)


def bottom(ax, j, d, f):
    """the collapse med tau_1/(n^z e^{n^-omega G}) against x (log axis), points only; inset: the same against p (lines),
    with p_c dashed, over the ring's whole window, or at beta > 0 over p_c - 0.045 to p_c + 0.055, up to 1.8 times the
    crossing height exp F(0)."""
    sh, first = shades(j), j == ANGLES[0]
    n, p, Y = d["n"], d["p"], d["collapse"]
    for i, N in enumerate(SIZES):
        m = n == N
        ax.errorbar(d["x"][m], Y[m], [d["collapse_lo"][m], d["collapse_hi"][m]], fmt="o", ms=1.3, lw=0.4, capsize=0,
                    color=sh[i], mew=0, zorder=3 + 0.01 * i)
    ax.set_yscale("log")
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 5, 10]))
    ax.set_xlabel(r"$(\delta+b\delta^2)\,n^{1/\nu}$" if first else r"$x$", fontsize=FS, labelpad=0.5)
    ia = ax.inset_axes(INSET)
    for i, N in enumerate(SIZES):
        m = n == N
        o = np.argsort(p[m])
        ia.plot(p[m][o], Y[m][o], "-", lw=0.45, color=sh[i])
    pc = float(f["p_c"])
    ia.axvline(pc, color="0.35", lw=0.4, ls=DASH)
    ia.set_yscale("log")
    if j == 0:
        x0, x1 = p.min(), p.max()
        ylo, yhi = Y.min() / 1.08, Y.max() * 1.08
    else:
        x0, x1 = pc - 0.045, pc + 0.055
        ylo, yhi = Y[(p >= x0) & (p <= x1)].min() / 1.05, 1.8 * float(f["exp_F0"])
    ia.set_xlim(x0, x1)
    ia.set_ylim(ylo, yhi)
    ia.set_xticks([t for t in INSET_TICKS if x0 + 0.015 < t < x1 - 0.015][:2])
    ia.set_xticklabels([f"{t:g}" for t in ia.get_xticks()])
    ia.set_yticks([])
    ia.set_yticks([], minor=True)
    ia.tick_params(axis="x", labelsize=FSI - 0.5, pad=0.8, length=1.3, top=False)
    ia.set_xlabel(r"$p$", fontsize=FSI, labelpad=0.5)
    ia.tick_params(axis="y", which="both", length=0)
    for sp in ia.spines.values():
        sp.set_linewidth(0.45)
    if first:
        ax.set_ylabel(r"$\mathrm{med}\,\tau_1/(n^{z}e^{n^{-\omega}G})$", fontsize=FS - 0.5, labelpad=1)
    ticks(ax)


def _save(fig, stem, box, pad):
    with plt.rc_context({"svg.hashsalt": "figS8"}):  # fixed SVG ids and no dates: the same figure gives the same files
        fig.savefig(f"{stem}.pdf", bbox_inches=box, pad_inches=pad, metadata={"CreationDate": None})
        fig.savefig(f"{stem}.svg", bbox_inches=box, pad_inches=pad, metadata={"Date": None})
        fig.savefig(f"{stem}.png", bbox_inches=box, pad_inches=pad, dpi=300)


def save(fig, stem):
    """The whole figure: stem.pdf, .svg (vector) and .png (300 dpi), cut to its bounding box with 0.02 in around it."""
    _save(fig, stem, "tight", 0.02)


def save_panel(fig, axes, stem):
    """A column's part of the whole figure, cut to its labels; the other columns are hidden so that none shows inside."""
    for a in fig.axes:
        a.set_visible(a in axes)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    box = Bbox.union([a.get_tightbbox(r) for a in axes]).transformed(fig.dpi_scale_trans.inverted()).padded(0.02)
    _save(fig, stem, box, 0)
