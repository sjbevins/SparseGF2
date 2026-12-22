"""Fig. S7(b): the share of the drop made by beta, Delta T_enc(beta)/Delta T_enc(1) with Delta T_enc(beta) = T_enc(0) -
T_enc(beta), against theta (beta = sin^2 theta on top): the median over the 171 pairs (n, p) (line) and their quartiles
(band) at the 50 angles (figS7b.csv); a dot at theta_10 (beta = 0.099).
    python plot_figS7b.py  ->  figS7b.pdf, .svg, .png (its part of the whole figure)"""
import math
import sys
from pathlib import Path

import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from figS7_common import DOT_J, FS, GREEN, figure, finish, read, save_panel  # noqa: E402


def draw(ax):
    d = read(HERE / "figS7b.csv")
    ax.fill_between(d["theta"], d["q25"], d["q75"], color=GREEN, alpha=0.22, lw=0, zorder=1)
    ax.plot(d["theta"], d["median"], color=GREEN, lw=1.0, zorder=2)
    dot = d[d["j"] == DOT_J][0]
    ax.plot(dot["theta"], dot["median"], "o", ms=3.0, color=GREEN, mew=0, zorder=3)
    ax.axhline(1, color="0.6", lw=0.5, zorder=0)
    ax.set_xlim(0, math.pi / 2)
    ax.set_ylim(-0.04, 1.08)
    ax.set_xticks([0, math.pi / 4, math.pi / 2], ["0", r"$\pi/4$", r"$\pi/2$"])
    ax.set_xticks([math.pi / 8, 3 * math.pi / 8], minor=True)
    ax.yaxis.set_major_locator(FixedLocator([0, 0.5, 1]))
    ax.yaxis.set_minor_locator(FixedLocator([0.25, 0.75]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel(r"$\theta$", fontsize=FS + 0.5, labelpad=1)
    ax.set_ylabel(r"$\Delta T_{\mathrm{enc}}(\beta)/\Delta T_{\mathrm{enc}}(1)$", fontsize=FS + 0.5, labelpad=1.5)
    top = ax.secondary_xaxis("top", functions=(lambda t: np.sin(np.clip(t, 0, math.pi / 2)) ** 2,
                                               lambda b: np.arcsin(np.sqrt(np.clip(b, 0, 1)))))
    top.set_xticks([0.01, 0.1, 0.5, 1], ["0.01", "0.1", "0.5", "1"])
    top.tick_params(labelsize=FS - 1, pad=1, length=1.5)
    top.set_xlabel(r"$\beta$", fontsize=FS, labelpad=1)
    ax.tick_params(axis="x", which="both", top=False)
    finish(ax, "b", 0.05, "bottom")


if __name__ == "__main__":
    fig, axs = figure()
    draw(axs[1])
    save_panel(fig, axs[1], HERE / "figS7b")
