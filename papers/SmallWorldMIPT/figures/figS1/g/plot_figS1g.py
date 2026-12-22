"""Fig. S1(g): the diameter relative to the ring, diam(beta)/diam(0), against theta, from figS1g.csv.
    python plot_figS1g.py  ->  figS1g.pdf, .svg, .png (its part of the whole figure)"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from figS1_common import curves, figure, label, save_panel  # noqa: E402


def draw(ax):
    curves(ax, HERE / "figS1g.csv")
    ax.set_yscale("log")
    ax.set_ylabel(r"$\mathrm{diam}(\beta)/\mathrm{diam}(0)$")
    label(ax, "g")


if __name__ == "__main__":
    fig, axs, cb = figure()
    draw(axs[6])
    save_panel(fig, axs[6], HERE / "figS1g")
