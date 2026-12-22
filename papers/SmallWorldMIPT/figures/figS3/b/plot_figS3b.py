"""Fig. S3(b): the growth of the codes with depth, gamma = d ln<d_cont | k > 0>/d ln T, along each depth family
(averaged over n = 96-256), against theta, from figS3b.csv; the key of the families.
    python plot_figS3b.py  ->  figS3b.pdf, .svg, .png (its part of the whole figure)"""
import sys
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from figS3_common import COLOR, DASH, FAM, FS, TEX, curve, figure, label, save_panel, zero_line  # noqa: E402


def draw(ax):
    d = np.genfromtxt(HERE / "figS3b.csv", delimiter=",", names=True)
    for m in FAM:
        curve(ax, d["theta"], d[f"gamma_{m}"], m)
    zero_line(ax)
    ax.set_ylabel(r"$\gamma$", fontsize=FS + 1, labelpad=1)
    label(ax, "b")
    ax.legend([Line2D([], [], color=COLOR[m], lw=1.0, ls=DASH[m]) for m in FAM], [TEX[m] for m in FAM],
              loc="center right", bbox_to_anchor=(1.0, 0.56), fontsize=FS - 0.5, handlelength=1.8,
              handletextpad=0.4, labelspacing=0.25, borderaxespad=0.3, title=r"$T$, $96\leq n\leq256$",
              title_fontsize=FS - 0.5, alignment="left")


if __name__ == "__main__":
    fig, axs = figure()
    draw(axs[1])
    save_panel(fig, axs[1], HERE / "figS3b")
