"""Fig. 4(a): the critical measurement rate p_c against the rewiring angle theta (beta = sin^2 theta), from the ring
(theta = 0) to fully rewired graphs (theta = pi/2), with its 16-84% band over 2000 graph resamples; the two ends
marked and labeled with their values; inset: the mean algebraic connectivity relative to the ring's,
lambda_2(theta)/lambda_2(0), for n = 64-256.
    python plot_fig4a.py  ->  fig4a.pdf, .svg, .png (the panel's cell of the whole figure)
"""
import sys
from pathlib import Path

import numpy as np
from matplotlib.ticker import NullFormatter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fig4_common import (CELLS, END_LINE, FS_INSET, FS_LABEL, FS_NOTE, band, bars, figure, letter, read,  # noqa: E402
                         records, save, size_key, theta_axis, viridis_sizes)


def draw(ax):
    pc = read("a/fig4a_pc.csv")
    ends = records("a/fig4a_ends.csv")  # beta = 0 and beta = 1: value, bar, marker colors, label and its position

    # p_c at all 50 angles: a line with its 16-84% band
    band(ax, pc["theta"], pc["p_c"], pc["p_c_q16"], pc["p_c_q84"], "k")
    # the two ends: larger points in the end colors, black edges, unclipped
    for e in ends:
        bars(ax, [float(e["theta"])], [float(e["value"])], [float(e["bar_lo"])], [float(e["bar_hi"])],
             e["marker_face"], ms=3.0, mfc=e["marker_face"], mec="k", z=6, clip=False, mew=0.8)
    # dashed lines at the two ends' p_c
    for e in ends:
        ax.axhline(float(e["dashed_line"]), color=e["dashed_color"], **END_LINE)
    ax.set_ylim(0.12, 0.42)
    ax.set_yticks([0.15, 0.25, 0.35])
    # each end's value (one error: statistical and systematic combined) above its line, at the right
    for e in ends:
        ax.text(float(e["label_x"]), float(e["label_y"]), e["label"], ha="right", va="bottom", fontsize=FS_NOTE,
                color=e["label_color"])
    ax.set_ylabel(r"$p_c$", labelpad=1, fontsize=FS_LABEL)
    theta_axis(ax)

    # the inset: lambda_2(theta)/lambda_2(0), one line per size, viridis from light (n = 64) to dark (n = 256)
    lam = read("a/fig4a_inset.csv")
    sizes = list(dict.fromkeys(int(n) for n in lam["n"]))  # in the CSV's order: 64, 96, ..., 256
    colors = viridis_sizes(len(sizes))
    ia = ax.inset_axes([0.45, 0.30, 0.45, 0.30])
    for n, color in zip(sizes, colors):
        m = lam["n"] == n
        ia.plot(lam["theta"][m], lam["gain"][m], "-", lw=0.6, color=color, zorder=2)
    ia.set_yscale("log")
    ia.set_xlim(0, np.pi / 2)
    ia.set_ylim(0.8, 300)
    ia.set_xticks([0, np.pi / 4, np.pi / 2])
    ia.set_xticklabels(["", "", ""])  # the same theta as the main axis below
    ia.set_yticks([1, 10, 100])
    ia.set_yticklabels([r"$1$", r"$10$", r"$10^2$"])
    ia.yaxis.set_minor_formatter(NullFormatter())
    ia.tick_params(labelsize=FS_INSET, pad=1, length=1.5, which="both", top=False, right=False)
    ia.tick_params(which="minor", length=0.9)
    ia.set_title(r"$\lambda_2(\theta)/\lambda_2(0)$", fontsize=FS_NOTE, pad=3.2)
    size_key(ax, colors, r"$%d$" % sizes[0], r"$%d$" % sizes[-1], [0.55, 0.257, 0.30, 0.028])  # under the inset
    for sp in ia.spines.values():
        sp.set_linewidth(0.5)


if __name__ == "__main__":
    fig, ax = figure("a")
    draw(ax["a"])
    letter(fig, "a")
    save(fig, HERE / "fig4a", CELLS["a"])
