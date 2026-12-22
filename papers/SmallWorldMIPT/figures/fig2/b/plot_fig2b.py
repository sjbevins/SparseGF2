"""Fig. 2(b): how much of the encoded information the first |A| qubits hold. <I(A:R)/2k | k > 0> against |A|/n, at
p ~ p_c/2 and T = 8 log2 n, n = 96-256 (lighter for smaller n), the ring (blue) and fully rewired graphs (red); ticks
under the axis: each curve's mean decoupling size A*/n. Cartoons (hand-drawn, soupcans.pdf): the circuit's
spacetime between the reference R (bottom) and the qubits A and A-bar (top), the domain wall free in the bulk (upper
left: A protected) or bound to the top (lower right: A exposed), with arrows to the parts of the beta = 1 curve they
depict. From fig2b_curves.csv, fig2b_onsets.csv, fig2b_arrows.csv, fig2b_cans.csv and fig2b_cartoon_labels.csv.
    python plot_fig2b.py  ->  fig2b.pdf, .png, .svg   (needs PyMuPDF for the cartoons)"""
import sys
from pathlib import Path

import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fig2_common import CELLS, NOTE_FS, arrow, figure, read, save  # noqa: E402

LINE_W, TICK_W = 0.9, 1.0  # pt: the curves, the A* ticks
Y_LO = -0.025  # the y axis starts below 0, room for the A* ticks
SIZE_KEY = {"xy": (0.05, 0.812), "cell": 3.0, "h": 1.9, "gap": 0.7, "pad": 1.6, "fs": 6.0}  # pt (xy: axes fraction)
INK = "#231f20"  # the cartoons' outline color (the depth arrow)


def size_key(ax, sizes, rows):
    """"n = 96 [strips] 256": one cell per size, the beta = 0 shades over the beta = 1 shades, after the first text"""
    K, fig = SIZE_KEY, ax.figure
    pos = ax.get_position()
    W, H = pos.width * fig.get_figwidth() * 72, pos.height * fig.get_figheight() * 72  # the panel in pt
    L = K["cell"] * len(sizes)
    t0 = ax.text(0, 0, rf"$n={sizes[0]}$", fontsize=K["fs"], transform=ax.transAxes, ha="right", va="center")
    t1 = ax.text(0, 0, rf"${sizes[-1]}$", fontsize=K["fs"], transform=ax.transAxes, ha="left", va="center")
    fig.canvas.draw()
    w0 = t0.get_window_extent(fig.canvas.get_renderer()).width * 72 / fig.dpi  # the first text's width, pt
    xs = K["xy"][0] * W + w0 + K["pad"]  # the strips' left end, pt
    yc = K["xy"][1] * H
    t0.set_position(((xs - K["pad"]) / W, yc / H))
    t1.set_position(((xs + L + K["pad"]) / W, yc / H))
    top = yc + K["gap"] / 2 + K["h"]
    for i, colors in enumerate(rows):
        y = top - i * (K["h"] + K["gap"]) - K["h"]
        for q, c in enumerate(colors):
            ax.add_patch(Rectangle(((xs + q * K["cell"]) / W, y / H), K["cell"] / W, K["h"] / H, transform=ax.transAxes,
                                   facecolor=c, edgecolor="none", zorder=20, clip_on=False))


def draw(ax):
    ax.set_xscale("linear")
    ax.set_xlim(0.0, 0.5)
    ax.set_ylim(Y_LO, 0.515)
    d, on = read(HERE / "fig2b_curves.csv"), read(HERE / "fig2b_onsets.csv")
    sizes = [int(n) for n in np.unique(d["n"])]
    for zi, b in enumerate((0, 1)):  # beta = 1 on top
        for i, n in enumerate(sizes):
            c = d[(d["beta"] == b) & (d["n"] == n)]
            color = str(c["color"][0])
            ax.plot(c["A_over_n"], c["I_over_2k"], color=color, lw=LINE_W, ls="-", solid_capstyle="butt",
                    dash_capstyle="butt", solid_joinstyle="round", dash_joinstyle="round", zorder=3 + zi + i / 100)
            xa = float(on["Astar_over_n"][(on["beta"] == b) & (on["n"] == n)][0])
            ax.plot([xa, xa], [Y_LO, 0.0], color=color, lw=TICK_W, solid_capstyle="butt", clip_on=False, zorder=5)
    ax.set_xlabel(r"$|A|/n$")
    ax.set_ylabel(r"$\langle I(A{:}R)/2k\,|\,k>0\rangle$")
    shades = [[str(d["color"][(d["beta"] == b) & (d["n"] == n)][0]) for n in sizes] for b in (0, 1)]
    size_key(ax, sizes, shades)
    ax.text(0.05, 0.955, r"$p\simeq p_c/2$", transform=ax.transAxes, ha="left", va="top", fontsize=NOTE_FS, zorder=20)
    # the cartoons' arrows: each from beside its cartoon to the stretch of the n = 256, beta = 1 curve it depicts
    for a in read(HERE / "fig2b_arrows.csv"):
        arrow(ax, (a["start_x_axes"], a["start_y_axes"]), (a["to_A_over_n"], a["to_I_over_2k"]), a["bend"], a["stop_pt"])
    # the upper-left cartoon's labels and its depth arrow (figure fractions); the cartoons themselves are placed by
    # fig2_common.save (PyMuPDF), at the rectangles of fig2b_cans.csv
    fig = ax.figure
    for r in read(HERE / "fig2b_cartoon_labels.csv"):
        if r["kind"] == "text":
            fig.text(r["x"], r["y"], str(r["text"]), fontsize=r["fontsize"], ha=str(r["ha"]), va=str(r["va"]),
                     zorder=30)
        else:
            fig.add_artist(FancyArrowPatch((r["x"], r["y"]), (r["x_end"], r["y_end"]), transform=fig.transFigure,
                                           arrowstyle="<|-|>", mutation_scale=3.2, lw=0.45, color=INK, shrinkA=0,
                                           shrinkB=0, zorder=30))


if __name__ == "__main__":
    fig, ax = figure()
    for s in "acd":
        ax[s].remove()
    draw(ax["b"])
    save(fig, HERE / "fig2b", CELLS["b"], cans=True)
