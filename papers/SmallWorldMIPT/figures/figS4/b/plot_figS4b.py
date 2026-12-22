"""Fig. S4(b): the growth of the codes with depth, gamma = d ln<d_cont | k > 0>/d ln T, against T, at the seven angles
and at n = 96 (light, dashed) and n = 256 (solid), from figS4b.csv; the keys of beta and of the sizes.
    python plot_figS4b.py  ->  figS4b.pdf, .svg, .png (its part of the whole figure)"""
import sys
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from figS4_common import FS, ROW, SIZES, col, curves, figure, label, save_panel  # noqa: E402


def draw(ax):
    d = np.genfromtxt(HERE / "figS4b.csv", delimiter=",", names=True)
    for j, n, T, y in curves(d, "gamma"):
        f, ls = SIZES[n]
        ax.plot(T, y, color=col(j, f), lw=0.6, ls=ls, zorder=2 + f)
    ax.axhline(0, color="0.5", lw=0.5, zorder=0)
    ax.set_ylim(-0.3, 5.3)
    ax.set_ylabel(r"$\gamma$", fontsize=FS + 1, labelpad=1)
    label(ax, "b")
    # the beta key (two columns), and the sizes below it
    beta = {j: d["beta"][d["j"] == j][0] for j in ROW}
    labs = ["0" if j == 0 else "1" if j == 49 else f"{beta[j]:.3f}" for j in ROW]
    key = ax.legend([Line2D([], [], color=col(j), lw=1.2) for j in ROW], labs, loc="upper right", ncol=2,
                    fontsize=FS - 1, handlelength=1.2, handletextpad=0.3, columnspacing=0.8, labelspacing=0.15,
                    borderaxespad=0.3, title=r"$\beta$", title_fontsize=FS - 0.5)
    ax.add_artist(key)
    ax.legend([Line2D([], [], color="0.5", lw=0.8, ls=SIZES[96][1]), Line2D([], [], color="0.15", lw=0.8)],
              [r"$n=96$", r"$n=256$"], loc="upper right", bbox_to_anchor=(1.0, 0.5), fontsize=FS - 1,
              handlelength=1.6, handletextpad=0.3, labelspacing=0.15, borderaxespad=0.3)


if __name__ == "__main__":
    fig, axs = figure()
    draw(axs[1])
    save_panel(fig, axs[1], HERE / "figS4b")
