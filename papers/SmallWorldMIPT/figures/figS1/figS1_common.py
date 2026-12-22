"""What the panel scripts share: the canvas of the whole figure (two rows of four panels), its style, the colors of the
sizes, the lines with their error bands, the panel labels, and how the files are saved."""
import logging
from math import pi

import matplotlib

matplotlib.use("Agg")
logging.getLogger("fontTools").setLevel(logging.ERROR)  # quiet notes from font subsetting
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402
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

SIZES = [64, 96, 128, 160, 192, 224, 256, 512, 1024]
CMAP = LinearSegmentedColormap.from_list("blues_part", plt.get_cmap("Blues")(np.linspace(0.35, 1.0, 256)))
NORM = LogNorm(SIZES[0], SIZES[-1])  # color: logarithmic in n
B_TICKS = [0, 0.1, 0.5, 0.9, 1]  # the beta scale along the top of the upper row
PANELS = "abcdefgh"  # (a)-(d) the upper row, (e)-(h) the lower row
LABEL_X = {"a": 0.80, "b": 0.80, "f": 0.80, "g": 0.80}  # the panel letter in the corner free of curves; else 0.04


def theta_to_beta(t):
    """beta = sin^2(theta), continued oddly past 0 and pi/2 so that it keeps increasing over the axis margins"""
    t = np.asarray(t, dtype=float)
    return np.where(t < 0, -np.sin(t) ** 2, np.where(t > pi / 2, 2 - np.sin(t) ** 2, np.sin(t) ** 2))


def beta_to_theta(b):
    b = np.asarray(b, dtype=float)
    return np.where(b < 0, -np.arcsin(np.sqrt(np.clip(-b, 0, 1))),
                    np.where(b > 1, pi - np.arcsin(np.sqrt(np.clip(2 - b, 0, 1))), np.arcsin(np.sqrt(np.clip(b, 0, 1)))))


def figure():
    """The whole figure (7.0 x 2.8 in): two rows of four square panels sharing their axes, the beta scale on top of the
    upper row only, theta below the lower row only, and the size key from the bottom of the lower row to the top of the
    upper."""
    fig, axs = plt.subplots(2, 4, figsize=(7.0, 2.8), gridspec_kw={"wspace": 0.6, "hspace": 0.12})
    for r, row in enumerate(axs):
        for ax in row:
            ax.set_box_aspect(1)  # square panels
            ax.set_xlim(-0.03, pi / 2 + 0.03)
            ax.set_xticks([0, pi / 4, pi / 2], ["0", r"$\pi/4$", r"$\pi/2$"])
            ax.set_xticks([pi / 8, 3 * pi / 8], minor=True)
            ax.tick_params(which="both", direction="out", top=False, right=False)  # ticks outward, none opposite
            if r == 0:
                ax.tick_params(axis="x", which="both", labelbottom=False)
                top = ax.secondary_xaxis("top", functions=(theta_to_beta, beta_to_theta))
                top.set_xticks(B_TICKS, [f"{b:g}" for b in B_TICKS])
                top.tick_params(which="both", direction="out", pad=1.5)
                top.set_xlabel(r"$\beta$", labelpad=3.5)
            else:
                ax.set_xlabel(r"$\theta$")
    fig.canvas.draw()  # the square boxes are placed at draw time
    p_top, p_bot = axs[0, 3].get_position(), axs[1, 3].get_position()
    cax = fig.add_axes([p_top.x1 + 0.012, p_bot.y0, 0.011, p_top.y1 - p_bot.y0])
    cb = fig.colorbar(ScalarMappable(norm=NORM, cmap=CMAP), cax=cax)
    cb.set_ticks([64, 128, 256, 512, 1024], labels=["64", "128", "256", "512", "1024"])
    cb.ax.minorticks_off()
    for n in SIZES:
        cb.ax.axhline(n, color="white", lw=0.6)  # a mark at every simulated size
    cb.ax.tick_params(labelsize=6, length=2, direction="out")
    cb.set_label(r"$n$", labelpad=1)
    return fig, axs.ravel(), cb


def curves(ax, csv):
    """One panel's lines: columns n, j, theta, beta, value, se; one color per size (lighter for smaller n), the line
    through the means and a band of one standard error on either side."""
    d = np.genfromtxt(csv, delimiter=",", names=True)
    for n in SIZES:
        r = d[d["n"] == n]
        c, z = CMAP(NORM(n)), 2 + n / 1e4
        ax.fill_between(r["theta"], r["value"] - r["se"], r["value"] + r["se"], color=c, alpha=0.3, lw=0, zorder=z - 0.5)
        ax.plot(r["theta"], r["value"], color=c, lw=0.9, zorder=z)


def label(ax, s):
    ax.text(LABEL_X.get(s, 0.04), 0.95, f"({s})", transform=ax.transAxes, ha="left", va="top", fontsize=8)


def _save(fig, stem, box):
    with plt.rc_context({"svg.hashsalt": "figS1"}):  # fixed SVG ids and no dates: the same figure gives the same files
        fig.savefig(f"{stem}.pdf", bbox_inches=box, metadata={"CreationDate": None})
        fig.savefig(f"{stem}.svg", bbox_inches=box, metadata={"Date": None})
        fig.savefig(f"{stem}.png", bbox_inches=box, dpi=300)


def save(fig, stem):
    """The whole figure: stem.pdf, .svg (vector) and .png (300 dpi)."""
    _save(fig, stem, "tight")


def save_panel(fig, ax, stem, extra=None):
    """A panel's part of the whole figure (with extra, e.g. the size key), cut to its labels; the other panels are
    hidden so that none shows inside the cut."""
    keep = {ax} | ({extra} if extra is not None else set())
    for a in fig.axes:
        a.set_visible(a in keep)
    r = fig.canvas.get_renderer()
    boxes = [a.get_tightbbox(r) for a in keep]
    box = Bbox.union(boxes).transformed(fig.dpi_scale_trans.inverted()).padded(0.02)
    _save(fig, stem, box)
