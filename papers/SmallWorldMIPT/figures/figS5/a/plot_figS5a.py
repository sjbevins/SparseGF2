"""Fig. S5(a): the mean decoupling size per qubit, <A*>/n, against n at T = 8 log2 n, on the ring and at beta = 1 (points
with one standard error, figS5a.csv); the fitted forms (lines, figS5a_curves.csv; their key from figS5a_fits.csv); inset,
the normalized residuals (<A*> - fit)/se, shaded within +-2.
    python plot_figS5a.py  ->  figS5a.pdf, .svg, .png (its part of the whole figure)"""
import sys
from pathlib import Path

import numpy as np
from matplotlib.ticker import FixedLocator, NullFormatter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from figS5_common import COLOR, ENDS, FS, figure, label, read, save_panel  # noqa: E402


def key(f, b):
    """The fit's form and values: <A*> = c n^a + d at beta = 1, <A*> = a + b ln n on the ring."""
    v = {p: x for e, p, x in zip(f["beta"], f["param"], f["value"]) if e == b}
    if b == 1:
        return rf"$\langle A^*\rangle={v['c']:.2f}\,n^{{{v['a']:.3f}}}+{v['d']:.2f}$"
    return rf"$\langle A^*\rangle={v['a']:.2f}+{v['b']:.2f}\ln n$"


def draw(ax):
    d, c, f = read(HERE / "figS5a.csv"), read(HERE / "figS5a_curves.csv"), read(HERE / "figS5a_fits.csv")
    for b in ENDS:
        m, k = d["beta"] == b, c["beta"] == b
        ax.errorbar(d["n"][m], d["mean_astar_over_n"][m], d["se"][m], fmt="o", ms=2.2, lw=0.8, capsize=1.6,
                    capthick=0.7, color=COLOR[b], mew=0.8, zorder=3)
        ax.plot(c["n"][k], c["fit_over_n"][k], color=COLOR[b], lw=0.8, zorder=2, label=key(f, b))
    sizes = [int(n) for n in d["n"][d["beta"] == ENDS[0]]]
    ax.set_xscale("log")
    xt = [t for t in (64, 256, 1024, 4096) if t <= sizes[-1]]
    ax.set_xlim(58, sizes[-1] * 1.1)
    ax.set_xticks(xt)
    ax.set_xticklabels([str(t) for t in xt])
    ax.set_xticks([s for s in sizes if s not in xt], minor=True)
    ax.set_xticklabels([], minor=True)
    ax.set_yscale("log")
    ylo = min(d["mean_astar_over_n"])
    ax.set_ylim(ylo * 0.12, 1.0)  # room at the lower left for the inset
    yt = [t for t in (0.001, 0.01, 0.1) if ylo * 0.12 <= t <= 1.0]
    ax.yaxis.set_major_locator(FixedLocator(yt))
    ax.set_yticklabels([f"{t:g}" for t in yt])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"$n$", fontsize=FS + 1, labelpad=1)
    ax.set_ylabel(r"$\langle A^*\rangle/n$", fontsize=FS + 1, labelpad=1)
    ax.tick_params(labelsize=FS)
    ax.text(0.97, 0.96, r"$T=8\log_2 n$", transform=ax.transAxes, ha="right", va="top", fontsize=FS)
    hh, ll = ax.get_legend_handles_labels()  # the fits' key, beta = 1 above the ring as their lines lie
    ax.legend(hh[::-1], ll[::-1], loc="upper right", bbox_to_anchor=(1.0, 0.8), fontsize=FS - 1, frameon=False,
              handlelength=1.4, handletextpad=0.4, labelspacing=0.3, borderaxespad=0.3)
    # inset: the normalized residuals
    ia = ax.inset_axes([0.2, 0.1, 0.4, 0.3])
    ia.axhspan(-2, 2, color="0.9", lw=0, zorder=0)
    ia.axhline(0, color="0.6", lw=0.4, zorder=1)
    for b in ENDS:
        m = d["beta"] == b
        ia.plot(d["n"][m], d["resid"][m], "o", ms=1.8, color=COLOR[b], mew=0, zorder=3)
    ia.set_xscale("log")
    ia.set_xlim(58, sizes[-1] * 1.1)
    ia.set_xticks([64, 4096])
    ia.set_xticklabels(["64", "4096"])
    ia.set_xticks([], minor=True)
    lim = max(3.0, float(np.ceil(np.abs(d["resid"]).max())))
    ia.set_ylim(-lim, lim)
    ia.set_yticks([-2, 0, 2])
    ia.tick_params(which="both", labelsize=FS - 1.5, pad=1, length=1.5)
    ia.set_ylabel(r"$\Delta A/\sigma$", fontsize=FS - 1, labelpad=1.5)
    for sp in ia.spines.values():
        sp.set_linewidth(0.5)
    label(ax, "a", 0.03, "left")


if __name__ == "__main__":
    fig, axs = figure()
    draw(axs[0])
    save_panel(fig, axs[0], HERE / "figS5a")
