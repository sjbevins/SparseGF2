"""Fig. S6(b): the local slope Delta T_enc / Delta ln n between neighboring sizes, at their geometric mean, on the ring
and at beta = 1 (points with the propagated sigma, figS6b.csv); lines, the derivative of each end's favored fit, eta A
n^eta on the ring (solid) and mu at beta = 1 (dashed) (figS6b_curves.csv). Log-log axes; (c) below shares its n axis.
    python plot_figS6b.py  ->  figS6b.pdf, .svg, .png (its part of the whole figure)"""
import sys
from pathlib import Path

from matplotlib.ticker import FixedLocator, NullFormatter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from figS6_common import COLOR, ENDS, FAVORED, FS, LS, NT, XLIM, figure, label, read, save_panel  # noqa: E402


def draw(ax):
    d, c = read(HERE / "figS6b.csv"), read(HERE / "figS6b_curves.csv")
    for b in ENDS:
        m, k = d["beta"] == b, c["beta"] == b
        ax.errorbar(d["n_mid"][m], d["dT_dlnn"][m], d["err"][m], fmt="o", ms=2.8, lw=0.7, capsize=0, color=COLOR[b],
                    zorder=3)
        ax.plot(c["n"][k], c["dT_dlnn"][k], color=COLOR[b], lw=0.6, ls=LS[FAVORED[b]], zorder=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(FixedLocator(NT))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(*XLIM)
    ax.tick_params(which="both", labelsize=FS)
    ax.tick_params(axis="x", which="both", labelbottom=False)
    ax.set_ylabel(r"$\mathrm{d}T_{\mathrm{enc}}/\mathrm{d}\ln n$", fontsize=FS + 1, labelpad=1)
    label(ax, "b", 0.05, 0.95, "top")


if __name__ == "__main__":
    fig, axs = figure()
    draw(axs["b"])
    save_panel(fig, [axs["b"]], HERE / "figS6b")
