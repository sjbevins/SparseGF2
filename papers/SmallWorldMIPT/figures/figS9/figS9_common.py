"""What the panel scripts share: the canvas of the whole figure (the ten pairs as rows in two blocks of five, side by side,
each block's columns the seven angles), its style, the color scale, the angles' title colors (the main text's Fig. 2
colors at a darker lightness), the drawing of one angle's ten maps, the color bar, and how the files are saved."""
import logging
import math

import matplotlib

matplotlib.use("Agg")
logging.getLogger("fontTools").setLevel(logging.ERROR)  # quiet notes from font subsetting
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm, to_hex, to_rgb  # noqa: E402
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec  # noqa: E402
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

FS = 7  # the base font size
W, H = 7.812601456433503, 2.75  # in: the canvas of the SM's figure (exact)
ANGLES = [0, 10, 13, 18, 23, 30, 49]  # theta_j = j pi/98: the seven angles of the main text's Fig. 2, one per column
PAIRS = [("p_c", "nu"), ("p_c", "omega"), ("p_c", "b"), ("p_c", "z"), ("nu", "omega"), ("nu", "b"), ("nu", "z"),
         ("omega", "b"), ("omega", "z"), ("b", "z")]  # (x, y) of each row: the first five the left block
LAB = {"p_c": r"$p_c$", "nu": r"$\nu$", "omega": r"$\omega$", "b": r"$b$", "z": r"$z$"}
LIM = 3.2  # the common frame, +-LIM: the smallest reach of any grid from its best fit (3.277 s), rounded down
NORM = LogNorm(vmin=0.1, vmax=30)  # Delta chi^2, one scale for all maps; below 0.1 drawn as 0.1
LEVELS = [2.30, 6.18]  # contours: the nominal 68% and 95% regions of two parameters
COLOR = {0: "#2079e0", 10: "#656ee6", 13: "#9063df", 18: "#b259cc", 23: "#ce51ae", 30: "#e34c87",
         49: "#ef4f5a"}  # the main text's Fig. 2 color of each angle

# Oklab (Ottosson): linear sRGB -> LMS, LMS^(1/3) -> Lab
M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
               [0.0883024619, 0.2817188376, 0.6299787005]])
M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
               [0.0259040371, 0.7827717662, -0.8086757660]])


def dark(h, L=0.42):
    """h's Oklch hue and chroma at the lightness L, the chroma lowered (bisection) only as far as sRGB needs; as hex"""
    c = np.array(to_rgb(h))
    lab = M2 @ np.cbrt(M1 @ np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4))
    C, hue = math.hypot(lab[1], lab[2]), math.atan2(lab[2], lab[1])

    def lin(k):  # linear sRGB of (L, k, hue)
        return np.linalg.solve(M1, np.linalg.solve(M2, np.array([L, k * np.cos(hue), k * np.sin(hue)])) ** 3)

    def fits(r):
        return np.all(r >= -1e-9) and np.all(r <= 1 + 1e-9)

    r = lin(C)
    if not fits(r):
        lo, hi = 0.0, C
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if fits(lin(mid)) else (lo, mid)
        r = lin(lo)
    r = np.clip(r, 0, 1)
    return to_hex(np.where(r <= 0.0031308, 12.92 * r, 1.055 * r ** (1 / 2.4) - 0.055))


DARK = {j: dark(COLOR[j]) for j in ANGLES}  # the column titles' colors


def beta_value(j):
    return "0" if j == 0 else "1" if j == 49 else f"{math.sin(j * math.pi / 98) ** 2:.3f}"


def figure():
    """The whole figure: axes A[q, c] for the pair PAIRS[q] (block q // 5, row q % 5) and the angle ANGLES[c]."""
    fig = plt.figure(figsize=(W, H))
    outer = GridSpec(1, 2, figure=fig, wspace=0.2)
    A = np.empty((len(PAIRS), len(ANGLES)), dtype=object)
    for bi in range(2):
        g = GridSpecFromSubplotSpec(5, len(ANGLES), subplot_spec=outer[bi], wspace=0.05, hspace=0.05)
        for r in range(5):
            for c in range(len(ANGLES)):
                A[5 * bi + r, c] = fig.add_subplot(g[r, c])
    return fig, A


def read(path):
    """A panel CSV as a structured array, one field per column."""
    return np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")


def draw_maps(axes, j, d):
    """angle j's ten maps (d: its CSV) in axes[q], q over PAIRS: Delta chi^2 (color), its contours at LEVELS (white,
    solid and dashed), and the best fit (red cross) at the origin; returns the last map, for the color bar."""
    c = ANGLES.index(j)
    for q, (kx, ky) in enumerate(PAIRS):
        ax, r = axes[q], q % 5
        m = (d["kx"] == kx) & (d["ky"] == ky)
        u, v = d["u"][m][:41], d["v"][m][::41]  # the rows run over u fastest: 41 x 41 points
        D = np.clip(d["dchi2"][m].reshape(41, 41), NORM.vmin, None)
        im = ax.pcolormesh(u, v, D, cmap="viridis", norm=NORM, shading="gouraud", rasterized=True)
        ax.contour(u, v, D, levels=LEVELS, colors="w", linewidths=[0.55, 0.45], linestyles=["-", (0, (2.5, 1.5))])
        ax.plot(0.0, 0.0, "+", color="#ff5a5a", ms=3.5, mew=0.7)
        ax.set_xlim(-LIM, LIM)
        ax.set_ylim(-LIM, LIM)
        ax.set_xticks([-2, 0, 2])
        ax.set_yticks([-2, 0, 2])
        ax.tick_params(which="both", labelsize=FS - 2.5, pad=0.8, length=1.2, labelbottom=(r == 4),
                       labelleft=(c == 0))
        if r == 0:  # the angle's beta on top of each block; "beta =" once, left of the first column
            ax.set_title(rf"${beta_value(j)}$", fontsize=FS, pad=2, color=to_rgb(DARK[j]))
            if c == 0:
                ax.text(-0.08, 1.0, r"$\beta=$", transform=ax.transAxes, ha="right", va="bottom", fontsize=FS,
                        color="0.15")
        if c == 0:
            ax.set_ylabel(f"{LAB[kx]}, {LAB[ky]}", fontsize=FS, labelpad=2)
    return im


def colorbar(fig, A, im):
    """the color scale right of the second block, its full height, with the observable (tau_1) above it"""
    top, bot = A[5, -1].get_position(), A[9, -1].get_position()
    fig.text(top.x1 + 0.03, top.y1 + 0.012, r"$\tau_1$", fontsize=FS + 1, ha="center", va="bottom")
    cax = fig.add_axes([top.x1 + 0.01, bot.y0, 0.009, top.y1 - bot.y0])
    cb = fig.colorbar(im, cax=cax, orientation="vertical")
    cb.set_label(r"$\Delta\chi^2$", fontsize=FS, labelpad=2)
    cb.ax.tick_params(labelsize=FS - 1.5, length=1.5)


def _save(fig, stem, box, pad):
    with plt.rc_context({"svg.hashsalt": "figS9"}):  # fixed SVG ids and no dates: the same figure gives the same files
        fig.savefig(f"{stem}.pdf", bbox_inches=box, pad_inches=pad, metadata={"CreationDate": None})
        fig.savefig(f"{stem}.svg", bbox_inches=box, pad_inches=pad, metadata={"Date": None})
        fig.savefig(f"{stem}.png", bbox_inches=box, pad_inches=pad, dpi=300)


def save(fig, stem):
    """The whole figure: stem.pdf, .svg (vector, the maps rasterized at 300 dpi) and .png (300 dpi), cut to its bounding
    box with 0.02 in around it."""
    _save(fig, stem, "tight", 0.02)


def save_panel(fig, axes, stem):
    """An angle's part of the whole figure (its column in both blocks, axes[:5] and axes[5:]), cut to its labels; the
    other columns are hidden, and the second block's column is moved left to the first's, at the blocks' own spacing."""
    gap = fig.axes[35].get_position().x0 - fig.axes[6].get_position().x1  # first block's last column to the second's first
    dx = axes[5].get_position().x0 - axes[0].get_position().x1 - gap
    for a in axes[5:]:
        p = a.get_position()
        a.set_position([p.x0 - dx, p.y0, p.width, p.height])
    for a in fig.axes:
        a.set_visible(a in axes)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    box = Bbox.union([a.get_tightbbox(r) for a in axes]).transformed(fig.dpi_scale_trans.inverted()).padded(0.02)
    _save(fig, stem, box, 0)
