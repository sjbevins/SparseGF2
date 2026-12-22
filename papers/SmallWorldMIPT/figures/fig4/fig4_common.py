"""Fig. 4: the canvas, the style, the colors, the drawing helpers, and the saving that the four panel scripts share.

The figure is 243 x 250.5 pt (one PRL column). Every length below is in points, measured from the figure's lower
left corner.
"""
import csv
import logging
import math
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

logging.getLogger("fontTools").setLevel(logging.ERROR)  # quiet notes from font subsetting
HERE = Path(__file__).resolve().parent
W, H = 243.0, 250.5  # the figure, pt

# the four plots: [left, bottom, width, height] in pt; (a) and (b) on top, (c) and (d) below
RECTS = {"a": [31.0, 127.0, 81.5, 95.0], "b": [141.5, 127.0, 81.5, 95.0],
         "c": [31.0, 22.0, 81.5, 80.0], "d": [141.5, 22.0, 81.5, 80.0]}
# each panel's own files are the whole canvas cut to its cell: [x0, y0, x1, y1] in pt (the cell runs from the figure's
# outer edges to the panel's ink plus 1 pt on its inner sides, so neighboring cells overlap a little)
CELLS = {"a": [0.0, 106.8, 117.84, 250.5], "b": [113.28, 106.8, 243.0, 250.5],
         "c": [0.0, 0.0, 113.52, 113.58], "d": [113.28, 0.0, 243.0, 113.58]}

FS_TICK, FS_LABEL, FS_INSET, FS_NOTE = 7.0, 8.0, 6.0, 6.5  # font sizes, pt

BETA0, BETA1 = "#2079E0", "#EF4F5A"  # the ring (beta = 0), blue; fully rewired graphs (beta = 1), red
NU_COLOR, Z_COLOR = "#762A83", "#1B7837"  # (b): nu (plum, left axis) and z (green, right axis)
SIZES = [64, 96, 128, 160, 192, 224, 256, 512, 1024]  # the sizes of the finite-size scaling
BAND_ALPHA = 0.28  # the 16-84% bands of (a) and (b)
END_LINE = dict(lw=0.6, ls=(0, (3.0, 2.0)), zorder=1)  # the dashed lines at the two ends' p_c in (a)

# the style of the paper's figures: Computer Modern from matplotlib's own fonts (no LaTeX needed), ticks inside
STYLE = {
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.unicode_minus": False,
    "axes.formatter.use_mathtext": True,
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.45,
    "ytick.minor.width": 0.45, "xtick.major.size": 2.6, "ytick.major.size": 2.6, "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
    "ytick.right": True, "lines.linewidth": 1.0, "savefig.dpi": 300, "pdf.fonttype": 42,
    "legend.frameon": False, "axes.labelpad": 2.0,
}


def read(name):
    """A CSV of the package as {column: values}: numbers as float arrays (empty fields NaN), text as lists."""
    with open(HERE / name, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for key in rows[0]:
        vals = [r[key] for r in rows]
        try:
            out[key] = np.array([float(v) if v != "" else np.nan for v in vals])
        except ValueError:
            out[key] = vals
    return out


def records(name):
    """A CSV of the package as a list of rows ({column: text})."""
    with open(HERE / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def tint(color, share):
    """color mixed with white, `share` of it (a hex color, rounded to whole levels)"""
    return "#" + "".join(format(int(np.floor(255 - share * (255 - int(color[i:i + 2], 16)) + 0.5)), "02x")
                         for i in (1, 3, 5))


def shades(end_color, k):
    """k colors for the sizes, lightest (30% of the color, for the smallest n) to the full color, evenly in sRGB"""
    lo, hi = np.array(to_rgb(tint(end_color, 0.3))), np.array(to_rgb(end_color.lower()))
    return [tuple(lo + (hi - lo) * (i / (k - 1))) for i in range(k)]


def viridis_sizes(k):
    """the inset of (a): k colors of viridis, light (small n) to dark (large n)"""
    cm = plt.get_cmap("viridis")
    return [cm(0.92 - 0.85 * i / (k - 1)) for i in range(k)]


def bars(ax, x, v, lo, hi, color, ms=1.6, mfc=None, mec=None, z=3, lw=0.5, clip=True, mew=0.4):
    """Points with error bars from lo to hi (no caps)."""
    v, lo, hi = (np.asarray(a, float) for a in (v, lo, hi))
    e = ax.errorbar(x, v, yerr=[np.clip(v - lo, 0, None), np.clip(hi - v, 0, None)], fmt="o", ms=ms,
                    mfc=mfc or color, mec=mec or color, mew=mew, ecolor=mec or color, elinewidth=lw, capsize=0,
                    zorder=z)
    for a in e.get_children():
        a.set_clip_on(clip)
    return e


def band(ax, x, v, lo, hi, color, lw=0.9, z=3):
    """A line through all 50 angles with its 16-84% band."""
    ax.fill_between(x, lo, hi, color=color, alpha=BAND_ALPHA, lw=0, zorder=z - 0.5)
    ax.plot(x, v, color=color, lw=lw, zorder=z, solid_capstyle="round")


def theta_axis(ax):
    """The rewiring angle theta below, 0 to pi/2, and beta = sin^2 theta on the top axis."""
    ax.set_xlim(-0.03, np.pi / 2 + 0.03)
    ax.set_xticks([0, np.pi / 8, np.pi / 4, 3 * np.pi / 8, np.pi / 2])
    ax.set_xticklabels([r"$0$", r"$\pi/8$", r"$\pi/4$", r"$3\pi/8$", r"$\pi/2$"])
    ax.set_xlabel(r"$\theta$", labelpad=2.2, fontsize=FS_LABEL)
    top = ax.secondary_xaxis("top", functions=(lambda t: np.sin(np.clip(t, 0, np.pi / 2)) ** 2,
                                               lambda b: np.arcsin(np.sqrt(np.clip(b, 0, 1)))))
    top.set_xticks([0.01, 0.1, 0.5, 1])
    top.set_xticklabels([r"$0.01$", r"$0.1$", r"$0.5$", r"$1$"])
    top.tick_params(labelsize=FS_NOTE, pad=1, length=2)
    top.get_xticklabels()[0].set_horizontalalignment("right")
    top.set_xlabel(r"$\beta$", fontsize=FS_LABEL - 0.5, labelpad=4.4)
    ax.tick_params(top=False)


def size_key(ax, colors, lo, hi, rect, above=False):
    """A strip of the size colors (light = small n) at rect (axes fraction), lo and hi at its ends, and "n"."""
    k = ax.inset_axes(rect)
    k.imshow(np.array([[to_rgb(c) for c in colors]]), aspect="auto", interpolation="nearest")
    k.set_xticks([])
    k.set_yticks([])
    for sp in k.spines.values():
        sp.set_visible(False)
    y, va = (rect[1] + rect[3] + 0.012, "bottom") if above else (rect[1] - 0.012, "top")
    ax.text(rect[0], y, lo, transform=ax.transAxes, ha="left", va=va, fontsize=FS_INSET)
    ax.text(rect[0] + rect[2], y, hi, transform=ax.transAxes, ha="right", va=va, fontsize=FS_INSET)
    ax.text(rect[0] + rect[2] + 0.03, rect[1] + 0.5 * rect[3], r"$n$", transform=ax.transAxes, ha="left",
            va="center", fontsize=FS_INSET)


def collapse(ax, panel, beta_label, end_color, key_rect, key_above, inset_xlim, inset_xticks, inset_ylim=None,
             inset_yticks=None):
    """(c) or (d): the scaling collapse at one end. Main plot: med tau_1 / (n^z e^{n^-omega G}) against
    x = (delta + b delta^2) n^(1/nu), one color per size (light: small n), 16-84% bars over the graph resamples; inset:
    the same quantity against p, crossing at the fitted p_c (gray dashed). From <panel>/fig4<panel>_points.csv,
    _inset.csv, and _fit.csv."""
    pts = read(f"{panel}/fig4{panel}_points.csv")
    ins = read(f"{panel}/fig4{panel}_inset.csv")
    fit = read(f"{panel}/fig4{panel}_fit.csv")
    colors = shades(end_color, len(SIZES))
    for i, n in enumerate(SIZES):
        m = pts["n"] == n
        if m.any():
            bars(ax, pts["x"][m], pts["y"][m], pts["bar_lo"][m], pts["bar_hi"][m], colors[i], ms=1.3, lw=0.4,
                 z=3 + 0.01 * i)
    ax.set_yscale("log")
    ax.set_xlabel(r"$(\delta+b\delta^2)\,n^{1/\nu}$", labelpad=1, fontsize=FS_LABEL)
    ax.set_ylabel(r"$\mathrm{med}\,\tau_1/(n^{z}e^{n^{-\omega}G})$", labelpad=2, fontsize=FS_LABEL - 0.5)
    ax.text(0.0, 1.0 + 2.5 / RECTS[panel][3], beta_label, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=FS_LABEL - 1, color=end_color)  # above the plot, beside the panel letter
    size_key(ax, colors, r"$%d$" % SIZES[0], r"$%d$" % SIZES[-1], key_rect, above=key_above)
    ax.yaxis.set_minor_formatter(NullFormatter())

    ia = ax.inset_axes([0.45, 0.45, 0.50, 0.50])
    for i, n in enumerate(SIZES):
        m = ins["n"] == n
        if m.any():
            ia.plot(ins["p"][m], ins["y"][m], "-", lw=0.55, color=colors[i])  # the CSV's rows run in p
    ia.axvline(float(fit["inset_p_c_line"][0]), color="0.35", lw=0.45, ls=(0, (2, 1.5)))
    ia.set_yscale("log")
    ia.set_xlabel(r"$p$", fontsize=FS_INSET, labelpad=1.1)
    ia.set_xlim(*inset_xlim)
    ia.set_xticks(inset_xticks)
    ia.set_xticklabels([r"$%g$" % v for v in inset_xticks])
    ia.set_ylim(*(inset_ylim if inset_ylim is not None else ia.get_ylim()))
    y0, y1 = ia.get_ylim()
    if inset_yticks is not None:  # less than a decade: plain ticks, no minor ticks
        ia.set_yticks(inset_yticks)
        ia.set_yticklabels([r"$%g$" % v for v in inset_yticks])
        ia.set_yticks([], minor=True)
    else:  # the decades inside the view, labeled 10^k, and the minor ticks between them
        dec = [10.0 ** e for e in range(math.ceil(math.log10(y0) - 1e-9), math.floor(math.log10(y1) + 1e-9) + 1)]
        ia.set_yticks(dec)
        ia.set_yticklabels([r"$10^{%d}$" % round(math.log10(v)) for v in dec])
        ia.set_yticks([m * 10.0 ** e for e in range(math.floor(math.log10(y0)), math.ceil(math.log10(y1)) + 1)
                       for m in range(2, 10) if y0 <= m * 10.0 ** e <= y1], minor=True)
    ia.yaxis.set_minor_formatter(NullFormatter())
    ia.tick_params(labelsize=FS_INSET, pad=1, length=1.5, which="both", top=False, right=False)
    ia.tick_params(which="minor", length=0.9)
    for sp in ia.spines.values():
        sp.set_linewidth(0.5)


def figure(panels="abcd"):
    """The canvas with the plots of the given panels; returns (fig, {panel: axes})."""
    plt.rcdefaults()
    plt.rcParams.update(STYLE)
    fig = plt.figure(figsize=(W / 72, H / 72))
    ax = {}
    for k in panels:
        r = RECTS[k]
        ax[k] = fig.add_axes([r[0] / W, r[1] / H, r[2] / W, r[3] / H])
        ax[k].tick_params(labelsize=FS_TICK, pad=1.5)
    return fig, ax


def letter(fig, k):
    """The panel letter: (a), (b) at the figure's top edge; (c), (d) just above their plots."""
    r = RECTS[k]
    y, va = (H - 1.0, "top") if k in "ab" else (r[1] + r[3] + 2.5, "bottom")
    fig.text((r[0] - 27.0) / W, y / H, f"({k})", ha="left", va=va, fontsize=8)


def save(fig, stem, cell=None):
    """stem.pdf, .svg, and .png (600 dpi), without date stamps, so that a second run gives the same bytes; cell (pt)
    cuts out one panel."""
    kw = {} if cell is None else {"bbox_inches": Bbox.from_extents(*(v / 72 for v in cell))}
    fig.savefig(f"{stem}.pdf", metadata={"CreationDate": None}, **kw)
    with plt.rc_context({"svg.hashsalt": "fig4"}):
        fig.savefig(f"{stem}.svg", metadata={"Date": None}, **kw)
    fig.savefig(f"{stem}.png", dpi=600, **kw)
