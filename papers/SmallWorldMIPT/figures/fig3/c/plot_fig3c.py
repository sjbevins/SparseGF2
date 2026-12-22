"""Fig. 3(c): <ell | k > 0>/n, the mean share of exposed qubits (I(q:R) > 0) in the codes still held, on the (T, p)
plane at n = 2048, beta = 1: light blue below 1/n (fewer than one exposed qubit per code on average), gray and hatched
where no circuit holds a code. On it: T_enc (cyan circles) and T_1/n (black diamonds), each with its 16-84%
graph-bootstrap range; the dashed line p_c/2 at (a)'s rate; the dashed link from (a) down to its star on the T_enc
front. Reads fig3c_map.csv, fig3c_fronts.csv and ../fig3_link.csv; writes fig3c.pdf, .svg, .png. Colors:
fig3_common.py."""
import sys
from pathlib import Path

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter
from matplotlib.transforms import ScaledTranslation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fig3_common import (BELOW_MAP, COLORMAP, HATCH, KEY_EDGE, LINK, LINK_LINE, NO_CODE, RECT, T1N_LINE, TENC, figure,
                         link, panel_label, points, save)

MAP = np.genfromtxt(HERE / "fig3c_map.csv", delimiter=",", names=True)
FRONTS = np.genfromtxt(HERE / "fig3c_fronts.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
LINKS = np.genfromtxt(HERE.parent / "fig3_link.csv", delimiter=",", names=True)
N = 2048
CURVES = {"T_enc": (r"$T_{\mathrm{enc}}$", TENC, "o", "-"),  # each curve: label, color, marker, line style
          "T_1n": (r"$T_{1/n}$", T1N_LINE, "D", (0, (3.0, 1.5)))}


def draw(ax):
    p, T = np.unique(MAP["p"]), np.unique(MAP["T"])
    v = MAP["ell"].reshape(len(p), len(T))
    t_edges = np.concatenate([[T[0] - 0.5], (T[1:] + T[:-1]) / 2, [T[-1] + 0.5]])  # half a layer around each layer
    p_edges = np.concatenate([p - 0.0025, [p[-1] + 0.0025]])  # half a step around each rate
    cmap = plt.get_cmap(COLORMAP).copy()
    cmap.set_under(BELOW_MAP)
    cmap.set_bad((1, 1, 1, 0))
    mesh = ax.pcolormesh(t_edges, p_edges, np.ma.masked_invalid(np.where(v == 0, 0.5 / N, v)), cmap=cmap,
                         norm=LogNorm(1.0 / N, 1.0), shading="flat", rasterized=True, zorder=0)
    nocode = np.isnan(v)
    ax.pcolormesh(t_edges, p_edges, np.ma.masked_where(~nocode, np.ones_like(v)),
                  cmap=ListedColormap([NO_CODE]), shading="flat", rasterized=True, zorder=0.5)
    Tg = np.unique(np.round(np.logspace(0, np.log10(T[-1]), 500)).astype(int))  # the hatch on log-spaced layers
    with plt.rc_context({"hatch.color": HATCH, "hatch.linewidth": 0.4}):
        ax.contourf(Tg, p, nocode[:, Tg - 1].astype(float), levels=[0.5, 1.5], colors="none", hatches=["////"], zorder=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(4.0, 1000.0)  # as (a) above
    ax.set_ylim(float(p_edges[0]), float(p_edges[-1]))
    ax.xaxis.set_major_locator(FixedLocator([1, 10, 100, 1000]))
    p_half = float(LINKS["p"])  # (a)'s rate, p_c/2: a major tick labeled in the line's color, and no tick at 0.2
    ax.yaxis.set_major_locator(FixedLocator([0.1, p_half, 0.5]))
    ax.yaxis.set_major_formatter(FixedFormatter(["0.1", f"{p_half:.3f}", "0.5"]))
    ax.yaxis.set_minor_locator(FixedLocator([0.05, 0.06, 0.07, 0.08, 0.09, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9]))
    ax.yaxis.get_major_ticks()[1].label1.set_color(LINK)
    ax.tick_params(axis="y", which="major", pad=1.5)
    ax.yaxis.set_minor_formatter(NullFormatter())

    for key, (label, color, mk, ls) in CURVES.items():
        c = FRONTS[FRONTS["curve"] == key]
        ax.plot(c["T"], c["p"], ls=ls, lw=0.6, color=color, zorder=5,
                path_effects=[pe.Stroke(linewidth=2.0, foreground="white"), pe.Normal()])
        ax.errorbar(c["T"], c["p"], xerr=[c["err_lo"], c["err_hi"]], fmt=mk, ms=1.9, mfc=color, mec=T1N_LINE,
                    mew=0.3, ecolor=color, elinewidth=0.5, capsize=0.8, zorder=6)
    ax.text(200.0, 0.7, "no code", fontsize=7.5, ha="center", va="center", zorder=7,
            bbox=dict(boxstyle="square,pad=0.15", facecolor=NO_CODE, edgecolor="none"))
    ax.text(0.0, 0.8, rf"$n={N}$" + "\n" + r"$\beta=1$", transform=points(ax), ha="left", va="bottom", fontsize=6.5,
            linespacing=1.15)
    T_enc = float(LINKS["T_enc"])  # the link from (a), down to its star, above everything but the star
    link(ax, T_enc, ax.get_ylim()[1], float(LINKS["p_star"]), float(LINKS["p_star"]), zorder=10.0)
    ax.plot([4.0, 1000.0], [p_half, p_half], **dict(LINK_LINE, zorder=4.5))  # p_c/2, under the fronts

    handles = [Line2D([], [], ls=ls, lw=0.6, color=color, marker=mk, ms=1.9, mfc=color, mec=T1N_LINE, mew=0.3)
               for label, color, mk, ls in CURVES.values()]
    handles.append(Line2D([], [], color=LINK, lw=0.8, ls=(0, (3.0, 1.6)), dash_capstyle="butt"))
    key = ax.legend(handles, [c[0] for c in CURVES.values()] + [r"$p_c/2$"], loc="lower left",
                    bbox_to_anchor=(0.0, 0.0), frameon=True, fancybox=False, framealpha=0.85, facecolor="white",
                    edgecolor=KEY_EDGE, fontsize=6.5, handlelength=1.6, handletextpad=0.4, borderpad=0.25,
                    labelspacing=0.1, borderaxespad=0.15, numpoints=1)
    key.get_frame().set_linewidth(0.4)
    key.set_zorder(9.0)
    ax.set_xlabel(r"depth $T$", labelpad=1.5)
    ax.set_ylabel(r"measurement rate $p$", labelpad=2.2)

    cax = ax.inset_axes([1.03, 0.0, 0.05, 1.0])  # the color bar, its title above its top right corner
    cb = ax.figure.colorbar(mesh, cax=cax, extend="min")
    cb.set_ticks([1.0 / N, 0.01, 0.1, 1.0])
    cb.set_ticklabels([r"$1/n$", r"$10^{-2}$", r"$10^{-1}$", r"$1$"])
    cb.minorticks_off()
    cax.text(1.0, 1.0, r"$\langle\ell\,|\,k>0\rangle/n$",
             transform=cax.transAxes + ScaledTranslation(0.0, 5.5 / 72, ax.figure.dpi_scale_trans), ha="right",
             va="baseline", fontsize=6.5)
    cb.ax.tick_params(labelsize=6.0, length=1.5, pad=1.0)
    panel_label(ax, "c")


if __name__ == "__main__":
    fig = figure()
    draw(fig.add_axes(RECT["c"]))
    save(fig, HERE / "fig3c", "c")
