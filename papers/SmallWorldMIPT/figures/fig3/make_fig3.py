"""Fig. 3 from its four panel scripts, with the two marks between the panels: the dashed link's piece from (a) down to
(c), and the arrow "rescale, T -> u" from (a) to (b).    python make_fig3.py  ->  fig3.pdf, .svg, .png"""
import sys
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)] + [str(HERE / s) for s in "abcd"]
from fig3_common import ARROW, LINK_LINE, RECT, figure, save
import plot_fig3a
import plot_fig3b
import plot_fig3c
import plot_fig3d


def between(fig, ax):
    """the link's piece between (a)'s bottom edge and (c)'s top edge, at T_enc; the arrow in the gap between (a) and
    (b), 80% up their height, "rescale" above it and "T -> u" below"""
    T_enc = float(np.genfromtxt(HERE / "fig3_link.csv", delimiter=",", names=True)["T_enc"])
    to_fig = fig.transFigure.inverted()
    x, ya = to_fig.transform(ax["a"].transData.transform((T_enc, ax["a"].get_ylim()[0])))
    _, yc = to_fig.transform(ax["c"].transData.transform((T_enc, ax["c"].get_ylim()[1])))
    fig.add_artist(Line2D([x, x], [ya, yc], transform=fig.transFigure, **LINK_LINE))
    W, H = fig.get_size_inches() * 72
    fa, fb = ax["a"].get_position(), ax["b"].get_position()
    x0, x1 = fa.x1 + 2.5 / W, fb.x0 - 1.5 / W
    y = fa.y0 + 0.80 * (fa.y1 - fa.y0)
    fig.add_artist(FancyArrowPatch((x0, y), (x1, y), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=6.0,
                                   lw=0.8, color=ARROW, shrinkA=0, shrinkB=0))
    fig.text(0.5 * (x0 + x1), y + 1.6 / H, "rescale", ha="center", va="bottom", fontsize=6.0, color=ARROW)
    fig.text(0.5 * (x0 + x1), y - 1.6 / H, r"$T\to u$", ha="center", va="top", fontsize=6.5, color=ARROW)


if __name__ == "__main__":
    fig = figure()
    ax = {s: fig.add_axes(RECT[s]) for s in "abcd"}
    for s, mod in zip("abcd", (plot_fig3a, plot_fig3b, plot_fig3c, plot_fig3d)):
        mod.draw(ax[s])
    between(fig, ax)
    save(fig, HERE / "fig3")
