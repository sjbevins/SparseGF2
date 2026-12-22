"""Fig. S4(a): the mean contiguous distance per qubit, <d_cont | k > 0>/n at the code rate r = 0.25, against the depth
T, at the seven angles and at n = 96 (light, dashed) and n = 256 (solid), from figS4a.csv.
    python plot_figS4a.py  ->  figS4a.pdf, .svg, .png (its part of the whole figure)"""
import sys
from pathlib import Path

import numpy as np
from matplotlib.ticker import NullFormatter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from figS4_common import FS, SIZES, col, curves, figure, label, save_panel  # noqa: E402


def draw(ax):
    d = np.genfromtxt(HERE / "figS4a.csv", delimiter=",", names=True)
    for j, n, T, y in curves(d, "dcont_over_n"):
        f, ls = SIZES[n]
        ax.plot(T, y, color=col(j, f), lw=0.6, ls=ls, zorder=2 + f)
    ax.set_yscale("log")
    ax.set_ylim(3.0e-3, None)  # the top from the curves
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel(r"$\langle d_{\mathrm{cont}}\,|\,k>0\rangle/n$", fontsize=FS + 1, labelpad=1)
    label(ax, "a")


if __name__ == "__main__":
    fig, axs = figure()
    draw(axs[0])
    save_panel(fig, axs[0], HERE / "figS4a")
