"""Fig. 3(b): the encoding fronts Phi_n(T) = P(tau_enc <= T) of (a) against u = (T - T_enc)/w at p ~ p_c/2 for beta = 0
(azure) and beta = 1 (coral, drawn on top), n = 256 ... 4096 light to full color; inset: Phi_n (1 - Phi_n). Reads
fig3b_fronts.csv; writes fig3b.pdf, .svg, .png. Colors: fig3_common.py."""
import sys
from pathlib import Path

import numpy as np
from matplotlib.ticker import FixedLocator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fig3_common import RAMP0, RAMP1, RECT, ZERO_LINE, figure, panel_label, points, save, shades

DATA = np.genfromtxt(HERE / "fig3b_fronts.csv", delimiter=",", names=True)
SIZES = [256, 512, 1024, 2048, 4096]
COLORS = {0: shades(RAMP0, len(SIZES)), 1: shades(RAMP1, len(SIZES))}  # per beta, light to full color with n


def draw(ax):
    inset = ax.inset_axes([0.60, 0.13, 0.37, 0.38])
    for beta in (0, 1):  # beta = 1 on top
        for n, color in zip(SIZES, COLORS[beta]):
            d = DATA[(DATA["beta"] == beta) & (DATA["n"] == n)]
            ax.plot(d["u"], d["Phi"], color=color, lw=0.9, zorder=3)
            inset.plot(d["u"], d["Phi"] * (1 - d["Phi"]), color=color, lw=0.7)
    for a in (ax, inset):
        a.axvline(0.0, color=ZERO_LINE, lw=0.6, ls=(0, (2.0, 1.5)), zorder=1)  # u = 0: T = T_enc
    ax.set(xlim=(-2.5, 3.5), ylim=(-0.02, 1.02))
    ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.yaxis.set_minor_locator(FixedLocator([0.25, 0.75]))
    ax.set_xlabel(r"$u=(T-T_{\mathrm{enc}})/w$")
    ax.set_ylabel(r"$\Phi_n$")
    inset.set(xlim=(-2.0, 3.0), xticks=[0, 2], ylim=(0.0, 0.27), yticks=[0, 0.25])
    inset.tick_params(labelsize=6.0, length=1.5, pad=1)
    inset.text(0, 8.5, r"$\Phi_n(1-\Phi_n)$", transform=points(inset, (0.04, 0.95)), ha="left", va="top", fontsize=6.0)

    # the rate note and the key, in points from a corner 3% from the left and 97% up: per beta its label, then a strip
    # of its sizes' colors 6 pt lower (rows 11.5 pt apart); the n range under the last strip
    corner = points(ax, (0.03, 0.97))
    ax.text(0, -1.0, r"$p\simeq p_c/2$", transform=corner, ha="left", va="top", fontsize=6.5)
    for k, beta in enumerate((0, 1)):
        ax.text(0, -12.5 - 11.5 * k, rf"$\beta={beta}$", transform=corner, ha="left", va="center", fontsize=6.5,
                color=COLORS[beta][-1], zorder=4)
        for j, color in enumerate(COLORS[beta]):
            ax.plot([23.5 * j / 5, 23.5 * (j + 1) / 5], [-18.5 - 11.5 * k] * 2, transform=corner, color=color, lw=1.8,
                    solid_capstyle="butt", clip_on=False, zorder=4)
    for x, ha, s in ((0, "left", "$256$"), (23.5, "right", "$4096$"), (25.5, "left", "$n$")):
        ax.text(x, -31.9, s, transform=corner, ha=ha, va="top", fontsize=6.0, zorder=4)
    panel_label(ax, "b")


if __name__ == "__main__":
    fig = figure()
    draw(fig.add_axes(RECT["b"]))
    save(fig, HERE / "fig3b", "b")
