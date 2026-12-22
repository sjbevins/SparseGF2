"""Fig. 2(a): the rate-distance trade-off. <d_cont | k > 0>/n against the code rate <k | k > 0>/n, one point per
measurement rate p, at n = 256 and T = 8 log2 n = 64, for seven beta from the ring (blue) to fully rewired graphs (red);
black rings: p ~ p_c/2 on each curve. Inset: beta = 0 and 1 at n = 96-256 (lighter for smaller n).
From fig2a_curves.csv and fig2a_half_pc.csv.
    python plot_fig2a.py  ->  fig2a.pdf, .png, .svg"""
import sys
from pathlib import Path

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.transforms import offset_copy

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fig2_common import CELLS, LABEL_DY, NOTE_FS, PANEL_H, figure, read, save  # noqa: E402

LINE_W, ERR_W, CAP_LEN, CAP_W, MARKER_EDGE = 0.6, 0.6, 1.2, 0.6, 0.5  # pt: the curves, error bars, caps, markers
MARKER_SIZE = 1.6  # pt
INSET_BOX = [0.52, 0.44, 0.44, 0.5]  # the inset's place in the panel (axes fraction)
RING = {"size": 5.0, "edge": 0.6, "line": "0.35", "line_w": 0.6, "dash": [2.2, 1.6], "label_dxy": (4.0, -2.0)}


def curves(ax, d):
    """each (n, beta) curve of d: +- 1 standard error bars with caps, then the line through the points with markers;
    curves stacked by beta (the ring lowest) and, within a beta, by n (the largest on top)"""
    for n in np.unique(d["n"]):
        for j in np.unique(d["j"]):
            c = d[(d["n"] == n) & (d["j"] == j)]
            if not len(c):
                continue
            x, y, e = c["rate"], c["distance"], c["distance_se"]
            color, z = str(c["color"][0]), 3.0 + int(c["beta_rank"][0]) + int(c["size_rank"][0]) / 100
            lo, hi = y - e, y + e
            ax.add_collection(LineCollection([[(a, b), (a, t)] for a, b, t in zip(x, lo, hi)], colors=[color],
                                             linewidths=ERR_W, capstyle="butt", zorder=z))
            ax.plot(np.concatenate([x, x]), np.concatenate([lo, hi]), ls="none", marker="_", color=color,
                    ms=2 * CAP_LEN, mew=CAP_W, zorder=z)
            ax.plot(x, y, ls="-", lw=LINE_W, color=color, marker=str(c["marker"][0]), ms=MARKER_SIZE,
                    mew=MARKER_EDGE, mfc=color, mec=color, solid_capstyle="butt", solid_joinstyle="round",
                    zorder=z + 0.1)


def draw(ax):
    d = read(HERE / "fig2a_curves.csv")
    main, small = d[d["panel"] == "main"], d[d["panel"] == "inset"]
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(0.0, 0.16)
    curves(ax, main)

    # the inset: beta = 0 and 1 at every size, on a white face over the main curves; the corner's 0 labeled once
    ia = ax.inset_axes(INSET_BOX, zorder=55.0)
    ia.set_facecolor("#ffffff")
    ia.set_xlim(-0.03, 1.03)
    ia.set_ylim(0.0, 0.16)
    ia.set_xticks([0.0, 0.5, 1.0], ["0", "0.5", "1"])
    ia.set_yticks([0.0, 0.1], ["", "0.1"])
    ia.tick_params(length=1.8, width=0.45, labelsize=6.0, pad=1.0)
    for sp in ia.spines.values():
        sp.set_linewidth(0.45)
    ia.grid(color="0.9", lw=0.4, zorder=0)
    ia.set_axisbelow(True)
    curves(ia, small)

    ax.set_xlabel(r"rate $\langle k\,|\,k>0\rangle/n$", labelpad=1.5)
    ax.set_ylabel(r"$\langle d_{\rm cont}\,|\,k>0\rangle/n$", labelpad=2)
    ax.grid(color="0.9", lw=0.45, zorder=0)
    ax.set_axisbelow(True)

    # the conditions, once for the whole figure, on the panel's label row
    ax.text(1.0, 1.0 + LABEL_DY / PANEL_H, r"$n=256,\ T=8\log_2 n$", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=NOTE_FS)
    # p ~ p_c/2: a ring on each curve's point at that rate, the rings joined by a dashed line, labeled once at beta = 1
    r = read(HERE / "fig2a_half_pc.csv")
    for x, y in zip(r["rate"], r["distance"]):
        ax.plot([x], [y], ls="none", marker="o", ms=RING["size"], mfc="none", mec="k", mew=RING["edge"], zorder=13)
    ax.plot(r["rate"], r["distance"], color=RING["line"], lw=RING["line_w"], ls=(0, RING["dash"]),
            dash_capstyle="butt", zorder=12.5)
    tr = offset_copy(ax.transData, fig=ax.figure, x=RING["label_dxy"][0], y=RING["label_dxy"][1], units="points")
    ax.text(r["rate"][-1], r["distance"][-1], r"$p\simeq p_c/2$", transform=tr, ha="left", va="bottom",
            fontsize=NOTE_FS, zorder=13)


if __name__ == "__main__":
    fig, ax = figure()
    for s in "bcd":
        ax[s].remove()
    draw(ax["a"])
    save(fig, HERE / "fig2a", CELLS["a"])
