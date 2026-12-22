"""Fig. 1(c): the (T, p) plane at n = 256, beta = 1 (fully rewired graphs), p = 0.01-0.95, from fig1c_map.csv,
fig1c_curves.csv, fig1c_tau1_edge.csv and fig1c_pc.csv.
    python plot_fig1c.py  ->  fig1c.pdf, .svg, .png"""
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import patheffects as pe
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.path import Path as BPath
from matplotlib.transforms import Affine2D, ScaledTranslation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fig1_common import H_PX, PT, SIZE, W_PX, figure, save  # noqa: E402

CROP = (1.57, 0.0, SIZE[0], 1.99)  # (c)'s part of the whole figure, inches
CYAN, MAGENTA = "#5DB6E6", "#E2489E"
# the purified region, as Fig. 3(c)'s "no code" region: gray, hatched "////" in a darker gray, 0.4 pt lines
GRAY, HATCH, HATCH_COLOR, HATCH_LW = "#D2D2D2", "////", "#8C8C8C", 0.4


def read(name):
    return np.genfromtxt(HERE / name, delimiter=",", names=True)


def cased(color, lw, case="#111111", extra=1.0, **kw):
    """A line with a darker casing, extra pt wider, under it."""
    return dict(color=color, lw=lw, path_effects=[pe.Stroke(linewidth=lw + extra, foreground=case), pe.Normal()], **kw)


def color_map(ax, x, y, v, cmap, norm):
    """The map v (rows: rates, columns: layers; NaN: left white) as vector rectangles on the cell edges x (T) and y (p),
    each run of same-colored cells in a row one rectangle. Returns the color scale, for the color bar."""
    # no seams in viewers that smooth edges: a rectangle runs on under the rest of its colored stretch and under the
    # row below, and the rectangles drawn later (left to right, top row down) cover those parts
    rgba = cmap(norm(np.ma.masked_invalid(v)))
    verts, colors = [], []
    for i in range(v.shape[0] - 1, -1, -1):
        row, ok = rgba[i], np.isfinite(v[i])
        cut = np.flatnonzero(np.any(row[1:] != row[:-1], axis=1) | (ok[1:] != ok[:-1])) + 1
        runs = list(zip(np.r_[0, cut], np.r_[cut, len(row)]))
        stretch_end, end = {}, None
        for a, b in reversed(runs):  # where each run's colored stretch ends
            end = (b if end is None else end) if ok[a] else None
            stretch_end[a] = end
        y0 = y[i - 1] if i > 0 else y[0]
        for a, b in runs:
            if ok[a]:
                e = stretch_end[a]
                verts.append([(x[a], y0), (x[e], y0), (x[e], y[i + 1]), (x[a], y[i + 1])])
                colors.append(row[a])
    ax.add_collection(PolyCollection(verts, facecolors=colors, edgecolors="none", antialiased=False, zorder=0),
                      autolim=False)
    return ScalarMappable(norm=norm, cmap=cmap)


def purified(ax, x, y, v):
    """The cells the map leaves white (fewer than 10% of the circuits hold a code), gray and hatched as Fig. 3(c)'s
    "no code" region: the gray is the plot's background, the hatching one patch over exactly those cells."""
    white = ~np.isfinite(v)
    ax.set_facecolor(GRAY)
    verts, codes = [], []
    for i in range(v.shape[0]):
        cut = np.flatnonzero(np.diff(np.r_[0, white[i].astype(int), 0]))  # starts and ends of the white runs
        for a, b in zip(cut[::2], cut[1::2]):
            verts += [(x[a], y[i]), (x[b], y[i]), (x[b], y[i + 1]), (x[a], y[i + 1]), (x[a], y[i])]
            codes += [BPath.MOVETO, BPath.LINETO, BPath.LINETO, BPath.LINETO, BPath.CLOSEPOLY]
    if verts:
        with plt.rc_context({"hatch.color": HATCH_COLOR, "hatch.linewidth": HATCH_LW}):  # read when the patch is made
            ax.add_patch(PathPatch(BPath(verts, codes), facecolor="none", edgecolor="none", lw=0, hatch=HATCH,
                                   zorder=1))


def draw(fig, grid):
    ax = fig.add_axes([754 / W_PX, 1 - 1044 / H_PX, (1205 - 754) / W_PX, (1044 - 492) / H_PX])  # the plot, grid px
    m, c, p_c = read("fig1c_map.csv"), read("fig1c_curves.csv"), float(read("fig1c_pc.csv")["p_c"])

    # the map: <d_cont | k > 0> where at least 10% of the circuits hold a code, gray and hatched elsewhere (purified);
    # one cell per (p, T), p +- 0.005, in T between the geometric midpoints of neighboring layers; the color scale from
    # 1 to the largest value
    p, T = np.unique(m["p"]), np.unique(m["T"]).astype(int)
    d = np.where(m["alive"] >= 0.1, m["d_cont"], np.nan).reshape(len(p), len(T))
    cmap = LinearSegmentedColormap.from_list("inferno_to_085", plt.get_cmap("inferno")(np.linspace(0, 0.86, 256)))
    cmap.set_bad("white")
    t_edges, p_edges = np.r_[0.8, np.sqrt(T[1:] * T[:-1]), T[-1] * 1.0002], np.r_[p - 0.005, p[-1] + 0.005]
    mesh = color_map(ax, t_edges, p_edges, d, cmap, LogNorm(1, float(np.nanmax(d))))
    purified(ax, t_edges, p_edges, d)

    # the curves, each where it is defined (the CSV ends T_enc, column T_c, and its band at p = 0.37, the last rate
    # where T_enc < med tau_0), and p_c (Fig. 4's fit at beta = 1)
    def curve(key, **kw):
        ok = np.isfinite(c[key])
        ax.plot(c[key][ok], c["p"][ok], **kw)
        return ok

    band = np.isfinite(c["T_c"]) & np.isfinite(c["T_25"]) & np.isfinite(c["T_75"])
    ax.fill_betweenx(c["p"][band], c["T_25"][band], c["T_75"][band], color="white", alpha=0.22, lw=0, zorder=2)
    ok = curve("T_c", zorder=6, solid_capstyle="round", **cased(CYAN, 1.9))
    # med tau_1, white in a dark casing, where it is defined and on to the frame's right edge (fig1c_tau1_edge.csv:
    # where the share of circuits with tau_1 <= T crosses 1/2 between the two rates around it)
    tau1 = dict(solid_capstyle="round", **cased("white", 1.5))
    edge, k1 = read("fig1c_tau1_edge.csv"), np.isfinite(c["tau1"])
    ax.plot(np.r_[float(edge["T"]), c["tau1"][k1]], np.r_[float(edge["p"]), c["p"][k1]], zorder=4, **tau1)
    ax.axhline(p_c, zorder=3, ls=(0, (5.5, 1.8, 1.2, 1.8)), dash_capstyle="butt",
               **cased(MAGENTA, 1.25, case="#3A1630", extra=0.7))
    ax.text(1.6, p_c * 1.03, r"$p_c$", color=MAGENTA, fontsize=8, ha="left", va="bottom", zorder=8)

    # p on Fig. 3(c)'s axis, 0.0475-0.9525 (the CSVs' rates p = 0.01-0.04 lie below it)
    ax.set_xscale("log")
    ax.set_xlim(1, 4096)
    ax.set_yscale("log")
    ax.set_ylim(0.0475, 0.9525)
    ax.set_yticks([0.1, 0.2, 0.5])
    ax.set_yticklabels(["0.1", "0.2", "0.5"])
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel(r"depth $T$ (layers)", fontsize=8, labelpad=1.5)
    ax.set_ylabel(r"measurement rate $p$", fontsize=8, labelpad=2)
    ax.tick_params(which="both", labelsize=7, color="#2A2A2A")
    # the regions' labels; "purified" on a box of the region's gray, as Fig. 3(c)'s "no code"
    box = dict(boxstyle="square,pad=0.15", facecolor=GRAY, edgecolor="none")
    for x, y, s, color, bbox in ((5.2, 0.25, "exposed\n" + r"$d=1$", "white", None),
                                 (520, 0.165, "encoded\n" + r"$d\geq 2$", "#111111", None),
                                 (600, 0.62, "purified\n" + r"$k=0$", "#111111", box)):
        ax.text(x, y, s, color=color, fontsize=7.5, ha="center", va="center", linespacing=1.15, zorder=8, bbox=bbox)
    # the encoding time T_enc's label (column T_c), just left of its curve, between the key and "exposed"
    tc = float(np.interp(0.13, c["p"][ok], c["T_c"][ok]))
    ax.text(tc * 0.78, 0.13, r"$T_{\mathrm{enc}}$", color=CYAN, fontsize=8.5, ha="right", va="center", zorder=8)

    # the key, clear of the inward ticks and of T_enc's casing
    leg = ax.legend([Line2D([], [], **tau1)], [r"med $\tau_1$"], loc="lower left", bbox_to_anchor=(0.01, 0.01),
                    bbox_transform=ax.transAxes + ScaledTranslation(1.0 / 72, 1.75 / 72, fig.dpi_scale_trans),
                    frameon=True, fancybox=False, framealpha=1, fontsize=6.0,
                    handlelength=(1.7 * 3 + 1.25 * 1.7 * 2) / 6.0, handletextpad=0.3, borderpad=0.2,
                    labelspacing=0.2, borderaxespad=0)
    leg.get_frame().set_facecolor("#B4B5B7")
    leg.get_frame().set_edgecolor("none")
    leg.set_zorder(9)

    # the color bar, as Fig. 3(c)'s, its title's baseline 5.5 pt above it
    cax = ax.inset_axes([1.03, 0.0, 0.05, 1.0])
    cb = fig.colorbar(mesh, cax=cax)
    cb.set_ticks([1, 2, 4, 8, 16, 32, 64])
    cb.set_ticklabels(["1", "2", "4", "8", "16", "32", "64"])
    cb.minorticks_off()
    cax.text(1.0, 1.0, r"$\langle d_{\mathrm{cont}}\,|\,k>0\rangle$", transform=cax.transAxes + ScaledTranslation(
        0.0, 5.5 / 72, fig.dpi_scale_trans), ha="right", va="baseline", fontsize=6.5)
    cb.ax.tick_params(labelsize=6.0, length=1.5, pad=1.0)

    # the size note, as Fig. 3(c)'s, 2.5 pt above the plot's upper left corner
    corner = Affine2D().scale(1 / 72) + fig.dpi_scale_trans + ScaledTranslation(0, 1, ax.transAxes)
    ax.text(0.0, 2.5, r"$n=256$" + "\n" + r"$\beta=1$", transform=corner, ha="left", va="bottom", fontsize=6.5,
            linespacing=1.15)

    # the panel letter, in grid pixels: on the baseline of the bar's title, at the x of the y label (level with (b))
    grid.text(632, 492 - 5.5 * PT, "(c)", fontsize=8, ha="left", va="baseline")


if __name__ == "__main__":
    fig, grid = figure()
    draw(fig, grid)
    save(fig, HERE / "fig1c", CROP)
