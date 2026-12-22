"""Fig. 3(a): the encoding fronts Phi_n(T) = P(tau_enc <= T), the share of circuits encoded by depth T, against T at
p ~ p_c/2, beta = 0 (azure) and 1 (coral), n = 256 ... 4096 light to full color: a line through every layer with its
16-84% graph-bootstrap band; the dashed line: Phi_n = 1/2, where T_enc is read. The star: T_enc of n = 2048, beta = 1,
where the dashed link down to (c) starts. Reads fig3a_fronts.csv and ../fig3_link.csv; writes fig3a.pdf, .svg, .png.
Colors: fig3_common.py."""
import sys
from pathlib import Path

import numpy as np
from matplotlib.ticker import FixedLocator, NullFormatter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fig3_common import HALF_LINE, RAMP0, RAMP1, RECT, figure, link, panel_label, points, save, shades

DATA = np.genfromtxt(HERE / "fig3a_fronts.csv", delimiter=",", names=True)
LINK = np.genfromtxt(HERE.parent / "fig3_link.csv", delimiter=",", names=True)
SIZES = [256, 512, 1024, 2048, 4096]
COLORS = {0: shades(RAMP0, len(SIZES)), 1: shades(RAMP1, len(SIZES))}  # per beta, light to full color with n
LABEL_XY = {0: (935.0, 0.06), 1: (22.0, 0.3)}  # each beta's label beside its curves (T, Phi; right end, middle)


def draw(ax):
    ax.set_xscale("log")
    ax.set_xlim(4.0, 1000.0)
    ax.set_ylim(-0.03, 1.03)
    ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.yaxis.set_minor_locator(FixedLocator([0.25, 0.75]))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.axhline(0.5, color=HALF_LINE, lw=0.5, ls=(0, (2.0, 1.5)), zorder=1.0)
    for beta in (0, 1):
        for n, color in zip(SIZES, COLORS[beta]):
            d = DATA[(DATA["beta"] == beta) & (DATA["n"] == n)]
            ax.fill_between(d["T"], d["Phi_lo"], d["Phi_hi"], color=color, alpha=0.35, lw=0, zorder=1.5)
            ax.plot(d["T"], d["Phi"], "-", lw=0.9, color=color, zorder=2)

    # the key, in points from the upper left corner: the rate; a strip of the sizes' colors per beta (beta = 0 above),
    # each beta's label beside its curves; the n range under the strips
    corner = points(ax)
    ax.text(3.5, -4.25, r"$p\simeq p_c/2$", transform=corner, ha="left", va="top", fontsize=6.5, zorder=5.0)
    for beta, y in ((0, -16.35), (1, -19.75)):
        for j, color in enumerate(COLORS[beta]):
            ax.plot([3.5 + 23.5 * j / 5, 3.5 + 23.5 * (j + 1) / 5], [y, y], transform=corner, color=color, lw=1.8,
                    solid_capstyle="butt", clip_on=False, zorder=5.0)
        ax.text(*LABEL_XY[beta], rf"$\beta={beta}$", ha="right", va="center", fontsize=6.5, color=COLORS[beta][-1],
                zorder=5.0)
    for x, ha, s in ((3.5, "left", "$256$"), (27.0, "right", "$4096$"), (29.0, "left", "$n$")):
        ax.text(x, -24.45, s, transform=corner, ha=ha, va="top", fontsize=6.0, zorder=5.0)

    ax.tick_params(axis="x", labelbottom=False)  # (c) below has the same depth axis, with its labels
    ax.set_ylabel(r"$\Phi_n(T)=P(\tau_{\mathrm{enc}}\leq T)$")
    link(ax, float(LINK["T_enc"]), 0.5, -0.03, 0.5)  # from the star down to the axis (and on to (c))
    panel_label(ax, "a")


if __name__ == "__main__":
    fig = figure()
    draw(fig.add_axes(RECT["a"]))
    save(fig, HERE / "fig3a", "a")
