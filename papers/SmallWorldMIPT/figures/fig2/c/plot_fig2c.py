"""Fig. 2(c): the tension difference D(beta, 0.1, n) of the Gaussian interface model (Supplemental Material, Sec. S5.D)
against n = 64-32768, for the seven beta of (a), in their colors (beta bar on the label row), mean over graphs with one
standard error (mostly smaller than the points). Insets: Fig. 1(a)'s graphs W(16, beta) at beta = 0 and 1 with a pinned
arc A of 4 qubits (gold) and the bonds between A and the rest at full strength, the others faded; each with an arrow
to its curve. From fig2c_D.csv, fig2c_colors.csv, fig2c_insets.csv, fig2c_inset_bonds.csv and fig2c_inset_vertices.csv.
    python plot_fig2c.py  ->  fig2c.pdf, .png, .svg"""
import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, PathPatch
from matplotlib.path import Path as MPath
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, NullFormatter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fig2_common import CELLS, KEY_FS, LABEL_DY, PANEL_H, PANEL_W, arrow, figure, read, save  # noqa: E402

POINT, POINT_EDGE, LINE_W = 2.6, 0.5, 0.6  # pt: the markers, their edges, the lines between them
YLIM = (-4.9, 2.6)  # D in units of 10^-2
MULT_DX = -7.0  # pt: the multiplier "x 10^-2" from the y axis, over the tick labels
BAR = {"w": 38.0, "h": 2.8, "lift": 0.4, "gap": 1.6, "tick": 1.4, "tick_lw": 0.4}  # pt: the beta bar
ROW_LIFT, ONE_DROP = 1.4, 0.35  # pt: the label row's baseline above the other panels'; the bar's "1" lowered onto it
GRAPH = {"R": 13.0, "dot": 1.02, "dot_A": 1.22, "pad": 0.6, "z": 5}  # pt: the insets' circle, vertices, margin
GOLD, NAVY = "#E6A400", "#273445"  # A's vertices, the others


def draw_D(ax, colors):
    data = read(HERE / "fig2c_D.csv")
    ax.axhline(0, color="0.45", lw=0.6, ls=(0, (3, 2)), zorder=0)
    for j, c in colors.items():
        d = data[data["j"] == j]
        ax.plot(d["n"], 100 * d["D_mean"], color=c, lw=LINE_W, zorder=1)
        ax.errorbar(d["n"], 100 * d["D_mean"], 100 * d["D_se"], fmt="o", ms=POINT, color=c, mew=POINT_EDGE,
                    elinewidth=0.5, capsize=0, zorder=2)
    ax.set_xscale("log")
    ax.set_xlim(45, 46000)
    ax.xaxis.set_major_locator(FixedLocator([1e2, 1e3, 1e4]))
    ax.xaxis.set_major_formatter(LogFormatterMathtext())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks([-4, -2, 0, 2], ["$-4$", "$-2$", "$0$", "$2$"])
    ax.set_ylim(*YLIM)
    ax.set_xlabel(r"$n$", labelpad=1.0)
    ax.set_ylabel(r"$\mathcal{D}(\beta,0.1,n)$", labelpad=1.5)


def beta_bar(ax, colors, betas):
    """on the label row: "x 10^-2" over the y tick labels, and at the right "beta = 0 [bar] 1", the bar colored through
    the seven curves' colors at their own beta, with a tick at each"""
    fig, w, h = ax.figure, PANEL_W, PANEL_H
    base = 1.0 + (LABEL_DY * 72 + ROW_LIFT) / (72 * h)  # the row's baseline, axes fraction
    T = ax.transAxes
    fig.text(MULT_DX / (72 * w), base, r"$\times10^{-2}$", transform=T, ha="left", va="baseline", fontsize=KEY_FS)
    one = fig.text(1.0, base - ONE_DROP / (72 * h), "$1$", transform=T, ha="right", va="baseline", fontsize=KEY_FS)
    fig.canvas.draw()
    w1 = one.get_window_extent().width / fig.dpi * 72  # pt
    bx1 = 1.0 - (w1 + BAR["gap"]) / (72 * w)
    bx0 = bx1 - BAR["w"] / (72 * w)
    fig.text(bx0 - BAR["gap"] / (72 * w), base, r"$\beta=0$", transform=T, ha="right", va="baseline", fontsize=KEY_FS)
    cax = ax.inset_axes([bx0, base + BAR["lift"] / (72 * h), BAR["w"] / (72 * w), BAR["h"] / (72 * h)])
    cmap = LinearSegmentedColormap.from_list("beta", [(betas[j], colors[j]) for j in sorted(colors)])
    cax.imshow(np.linspace(0, 1, 512)[None, :], cmap=cmap, aspect="auto", extent=(0, 1, 0, 1), interpolation="bilinear")
    for j in sorted(colors):
        cax.plot([betas[j]] * 2, [0, BAR["tick"] / BAR["h"]], color="k", lw=BAR["tick_lw"], solid_capstyle="butt")
    cax.set_xlim(0, 1)
    cax.set_ylim(0, 1)
    cax.set_xticks([])
    cax.set_yticks([])
    for s in cax.spines.values():
        s.set_linewidth(0.4)


def graph(ia, beta):
    """W(16, beta) in points around (0, 0): each bond a straight line or a cubic Bezier curve (as Fig. 1(a) draws it),
    the bonds that touch A in full color over the faded others, then the vertices"""
    lim = GRAPH["R"] + GRAPH["dot_A"] + GRAPH["pad"]
    ia.set_xlim(-lim, lim)
    ia.set_ylim(-lim, lim)
    ia.set_aspect("equal")
    ia.axis("off")
    z = GRAPH["z"]
    for b in read(HERE / "fig2c_inset_bonds.csv"):
        if str(b["beta"]) != beta:
            continue
        if b["shape"] == "line":
            path = MPath([(b["x0"], b["y0"]), (b["x1"], b["y1"])], [MPath.MOVETO, MPath.LINETO])
        else:
            path = MPath([(b["x0"], b["y0"]), (b["x1"], b["y1"]), (b["x2"], b["y2"]), (b["x3"], b["y3"])],
                         [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4])
        ia.add_patch(PathPatch(path, fill=False, ec=str(b["color"]), lw=b["width_pt"], capstyle="round",
                               zorder=z + (3 if b["touches_A"] else 2)))
    for v in read(HERE / "fig2c_inset_vertices.csv"):
        if str(v["beta"]) != beta:
            continue
        ia.add_patch(Circle((v["x"], v["y"]), GRAPH["dot_A"] if v["in_A"] else GRAPH["dot"],
                            fc=GOLD if v["in_A"] else NAVY, ec="none", zorder=z + 4))


def draw(ax):
    cl = read(HERE / "fig2c_colors.csv")
    colors = {int(j): str(c) for j, c in zip(cl["j"], cl["color"])}
    betas = {int(j): float(b) for j, b in zip(cl["j"], cl["beta"])}
    draw_D(ax, colors)
    beta_bar(ax, colors, betas)
    for r in read(HERE / "fig2c_insets.csv"):  # each graph at its box, then its arrow to its curve
        ia = ax.inset_axes([r["box_x0"], r["box_y0"], r["box_w"], r["box_h"]])
        graph(ia, str(r["beta"]))
        arrow(ax, (r["start_x_axes"], r["start_y_axes"]), (r["to_n"], r["to_D_x100"]), 0.0, r["stop_pt"])


if __name__ == "__main__":
    fig, ax = figure()
    for s in "abd":
        ax[s].remove()
    draw(ax["c"])
    save(fig, HERE / "fig2c", CELLS["c"])
