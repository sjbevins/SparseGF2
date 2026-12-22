"""Fig. S1(b): the clustering coefficient relative to the ring, C(beta)/C(0), against theta, from figS1b.csv.
    python plot_figS1b.py  ->  figS1b.pdf, .svg, .png (its part of the whole figure)"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from figS1_common import curves, figure, label, save_panel  # noqa: E402


def draw(ax):
    curves(ax, HERE / "figS1b.csv")
    ax.set_yscale("linear")
    ax.set_ylabel(r"$C(\beta)/C(0)$")
    label(ax, "b")


if __name__ == "__main__":
    fig, axs, cb = figure()
    draw(axs[1])
    save_panel(fig, axs[1], HERE / "figS1b")
