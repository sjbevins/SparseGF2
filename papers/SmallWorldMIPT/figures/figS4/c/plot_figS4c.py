"""Fig. S4(c): the exponent alpha_T of <d_cont | k > 0> ~ n^alpha_T at a depth T shared by all sizes (fit over
n = 96-256), against T, at the seven angles, with its fit error as a band, from figS4c.csv.
    python plot_figS4c.py  ->  figS4c.pdf, .svg, .png (its part of the whole figure)"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from figS4_common import FS, ROW, alpha_ticks, col, figure, label, save_panel  # noqa: E402


def draw(ax):
    d = np.genfromtxt(HERE / "figS4c.csv", delimiter=",", names=True)
    for j in ROW:
        m = d["j"] == j
        T, a, s = d["T"][m], d["alpha_T"][m], d["se"][m]
        ax.fill_between(T, a - s, a + s, color=col(j), alpha=0.2, lw=0, zorder=1)
        ax.plot(T, a, color=col(j), lw=0.6, zorder=2)
    ax.axhline(1, color="0.5", lw=0.5, ls=(0, (3, 2)), zorder=0)  # an extensive distance
    ax.axhline(0, color="0.5", lw=0.5, zorder=0)
    alpha_ticks(ax)
    ax.set_ylim(-0.7, 1.25)
    ax.set_ylabel(r"$\alpha_T$", fontsize=FS + 1, labelpad=1)
    label(ax, "c", x=0.96, y=0.06, ha="right", va="bottom")


if __name__ == "__main__":
    fig, axs = figure()
    draw(axs[2])
    save_panel(fig, axs[2], HERE / "figS4c")
