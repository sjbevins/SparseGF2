"""Fig. S6(c): Delta T_enc / Delta n between neighboring sizes, at their geometric mean, on the ring and at beta = 1
(points with the propagated sigma, figS6c.csv); lines, the derivative of each end's favored fit, eta A n^(eta - 1) on
the ring (solid) and mu / n at beta = 1 (dashed) (figS6c_curves.csv). Log-log axes; its n axis is shared with (b).
    python plot_figS6c.py  ->  figS6c.pdf, .svg, .png (its part of the whole figure)"""
import sys
from pathlib import Path

from matplotlib.ticker import FixedLocator, NullFormatter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from figS6_common import COLOR, ENDS, FAVORED, FS, LS, NT, XLIM, figure, label, read, save_panel  # noqa: E402


def draw(ax):
    d, c = read(HERE / "figS6c.csv"), read(HERE / "figS6c_curves.csv")
    for b in ENDS:
        m, k = d["beta"] == b, c["beta"] == b
        ax.errorbar(d["n_mid"][m], d["dT_dn"][m], d["err"][m], fmt="o", ms=2.8, lw=0.7, capsize=0, color=COLOR[b],
                    zorder=3)
        ax.plot(c["n"][k], c["dT_dn"][k], color=COLOR[b], lw=0.6, ls=LS[FAVORED[b]], zorder=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(FixedLocator(NT))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(*XLIM)
    ax.tick_params(which="both", labelsize=FS)
    ax.set_xticklabels([str(t) for t in NT])
    ax.set_ylabel(r"$\mathrm{d}T_{\mathrm{enc}}/\mathrm{d}n$", fontsize=FS + 1, labelpad=1)
    ax.set_xlabel(r"$n$", fontsize=FS + 1, labelpad=1)
    label(ax, "c", 0.05, 0.05, "bottom")


if __name__ == "__main__":
    fig, axs = figure()
    draw(axs["c"])
    save_panel(fig, [axs["c"]], HERE / "figS6c")
