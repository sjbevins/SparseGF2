"""What the Fig. S2 scripts share: the paper's style, the whole figure's layout (four columns of maps, the ring on top and
fully rewired graphs below, one color bar per column), each column's color scale, and how a map is drawn from its CSV.

A panel's CSV holds one row per measurement rate p and one column per depth T (header: p, then the depths); an empty
cell is drawn white (fewer than 10% of the circuits hold a code)."""
import logging

import matplotlib

matplotlib.use("Agg")
logging.getLogger("fontTools").setLevel(logging.ERROR)  # quiet notes from font subsetting
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, LogNorm, SymLogNorm  # noqa: E402
from matplotlib.transforms import ScaledTranslation  # noqa: E402

# where fewer than 10% of the circuits hold a code (empty CSV cells): the Letter's "no code" style, gray with hatching
NOCODE, HATCH_COLOR, HATCH, HATCH_LW = "#D2D2D2", "#8C8C8C", "////", 0.4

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

PAGE = 7.0  # in: the page width
G = 1000  # circuits per rate (one on each of 1000 graphs)
P_LIM, P_TICKS = (0.0475, 0.9525), [0.1, 0.2, 0.5]  # the rate axis of the Letter's maps (Fig. 1(c), 3(c))
T_TICKS = [1, 10, 100, 1000]
COLS = ["k", "d", "phi", "var"]
PANELS = {  # letter: (column, beta, n)
    "a": ("k", "0", 256), "b": ("d", "0", 256), "c": ("phi", "0", 2048), "d": ("var", "0", 2048),
    "e": ("k", "1", 256), "f": ("d", "1", 256), "g": ("phi", "1", 2048), "h": ("var", "1", 2048)}
LABEL = {"k": r"$\langle k\rangle/n$", "d": r"$\langle d_{\mathrm{cont}}\,|\,k>0\rangle/n$", "phi": r"$\Phi_n$",
         "var": r"$\Phi_n(1-\Phi_n)$"}
N_KD = 256  # the size of the k and d_cont columns (their scales start at 1/n)
TICKS = {"k": ([0, 1 / N_KD, 0.01, 0.1, 1], ["0", r"$1/n$", r"$10^{-2}$", r"$10^{-1}$", "1"]),
         "d": ([1 / N_KD, 0.01, 0.1], [r"$1/n$", r"$10^{-2}$", r"$10^{-1}$"]),
         "phi": ([1e-3, 1e-2, 1e-1, 1], [r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$", "1"]),
         "var": ([1e-3, 1e-2, 1e-1], [r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$"])}


def norm(q):
    """the column's color scale: <k>/n symlog (linear below 1/n); the others logarithmic"""
    return {"k": SymLogNorm(linthresh=1 / N_KD, linscale=0.5, vmin=0, vmax=1, base=10), "d": LogNorm(1 / N_KD, 0.5),
            "phi": LogNorm(1 / G, 1), "var": LogNorm(1 / G, 0.25)}[q]


def cmap(q):
    """the column's colors; white where a cell is empty; Phi's columns take their lowest color below 10^-3"""
    if q == "d":  # Fig. 1(c)'s: inferno, cut at 86% of its range
        c = LinearSegmentedColormap.from_list("inferno_to_086", plt.get_cmap("inferno")(np.linspace(0, 0.86, 256)))
    else:
        c = plt.get_cmap({"k": "viridis", "phi": "cividis", "var": "magma"}[q]).copy()
    if q in ("phi", "var"):
        c.set_under(c(0.0))
    c.set_bad("white")
    return c


def load(csv):
    """p (rates), T (depths), V (rates x depths, float32; NaN where the CSV cell is empty)"""
    with open(csv, encoding="utf-8") as f:
        T = np.array([int(t) for t in f.readline().strip().split(",")[1:]])
    a = np.genfromtxt(csv, delimiter=",", skip_header=1)
    return a[:, 0], T, a[:, 1:].astype(np.float32)


def edges(p, T):
    """cell edges: geometric midpoints between neighboring rates (the outer edges at the axis limits) and layers"""
    pe = np.r_[P_LIM[0], np.sqrt(p[1:] * p[:-1]), P_LIM[1]]
    te = np.r_[0.8, np.sqrt(T[1:] * T[:-1]), T[-1] * np.sqrt(T[-1] / T[-2])]
    return te, pe


def draw(ax, letter, csv, xlabel=True, ylabel=True):
    """one panel from its CSV; returns the color mapping, for the color bar"""
    q, b, n = PANELS[letter]
    p, T, V = load(csv)
    if q in ("phi", "var"):  # exact zeros (none of the 1000 circuits): below the scale, its lowest color
        V = np.where(V <= 0, 0.5e-3, V)
    te, pe = edges(p, T)
    m = ax.pcolormesh(te, pe, V, cmap=cmap(q), norm=norm(q), shading="flat", rasterized=True)
    bad = ~np.isfinite(V)
    if q in ("d", "phi", "var") and bad.any():  # the cells left out: gray, hatched
        ax.pcolormesh(te, pe, np.ma.masked_where(~bad, np.ones(bad.shape)), cmap=ListedColormap([NOCODE]),
                      shading="flat", rasterized=True, zorder=1.2)
        with plt.rc_context({"hatch.color": HATCH_COLOR, "hatch.linewidth": HATCH_LW}):
            ax.contourf(np.sqrt(te[1:] * te[:-1]), p, bad.astype(float), levels=[0.5, 1.5], colors="none",
                        hatches=[HATCH], zorder=1.4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(te[0], te[-1])
    ax.set_ylim(*P_LIM)
    ax.set_xticks(T_TICKS, [r"$10^{%d}$" % i for i in range(4)])
    ax.set_yticks(P_TICKS, [f"{x:g}" for x in P_TICKS])
    ax.minorticks_off()
    ax.tick_params(axis="x", which="both", direction="out", top=False)  # the depth ticks outward, at the bottom only
    ax.tick_params(axis="y", which="both", direction="out", right=False)  # the rate ticks outward, at the left only
    ax.text(0.0, 1.0, rf"$\beta={b},\ n={n}$", ha="left", va="bottom", fontsize=7,  # just above the upper left corner
            transform=ax.transAxes + ScaledTranslation(0, 2.5 / 72, ax.figure.dpi_scale_trans))
    ax.text(-0.04, 1.015, f"({letter})", transform=ax.transAxes, ha="right", va="bottom", fontsize=8)
    if xlabel:
        ax.set_xlabel(r"depth $T$")
    else:
        ax.tick_params(labelbottom=False)
    if ylabel:
        ax.set_ylabel(r"measurement rate $p$")
    else:
        ax.tick_params(labelleft=False)
    return m


def colorbar(fig, cax, m, q):
    """the column's color bar, its label above it"""
    cb = fig.colorbar(m, cax=cax, extend="min" if q in ("phi", "var") else "neither")
    cb.ax.set_title(LABEL[q], fontsize=7, pad=14, loc="right")  # above the notes
    cb.set_ticks(TICKS[q][0], labels=TICKS[q][1])
    cb.minorticks_off()
    cb.ax.tick_params(which="both", direction="out")  # the color-bar ticks outward
    return cb


# the whole figure's layout, in inches: one block per column of [panel, gap, color bar spanning both rows, label room]
LEFT, BOTTOM, TOP, ROWGAP = 0.56, 0.42, 0.42, 0.26  # TOP: room for the notes above the panels
CB_GAP, CB_W, CB_ROOM, BLOCK_GAP = 0.05, 0.075, 0.31, 0.20
PW = (PAGE - LEFT - 4 * (CB_GAP + CB_W + CB_ROOM) - 3 * BLOCK_GAP) / 4
PH = 1.2


def figure():
    """the whole figure: axes by panel letter, and the four color bars' axes by column"""
    H = BOTTOM + TOP + ROWGAP + 2 * PH
    fig = plt.figure(figsize=(PAGE, H))
    ax, cax = {}, {}
    for c, q in enumerate(COLS):
        x0 = LEFT + c * (PW + CB_GAP + CB_W + CB_ROOM + BLOCK_GAP)
        for r in range(2):
            ax["abcdefgh"[4 * r + c]] = fig.add_axes([x0 / PAGE, (BOTTOM + (1 - r) * (PH + ROWGAP)) / H, PW / PAGE,
                                                      PH / H])
        cax[q] = fig.add_axes([(x0 + PW + CB_GAP) / PAGE, BOTTOM / H, CB_W / PAGE, (2 * PH + ROWGAP) / H])
    return fig, ax, cax


def panel_figure():
    """one panel on its own, with its column's color bar"""
    W, H = LEFT + PW + CB_GAP + CB_W + CB_ROOM + 0.1, BOTTOM + TOP + PH
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([LEFT / W, BOTTOM / H, PW / W, PH / H])
    cax = fig.add_axes([(LEFT + PW + CB_GAP) / W, BOTTOM / H, CB_W / W, PH / H])
    return fig, ax, cax


def save(fig, stem):
    """stem.pdf and .svg (vector, maps rasterized at 300 dpi) and .png (600 dpi), with no dates or random ids"""
    with plt.rc_context({"svg.hashsalt": "figS2"}):
        fig.savefig(f"{stem}.pdf", metadata={"CreationDate": None})
        fig.savefig(f"{stem}.svg", metadata={"Date": None})
        fig.savefig(f"{stem}.png", dpi=600)
