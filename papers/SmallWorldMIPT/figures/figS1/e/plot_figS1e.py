"""Fig. S1(e): the number of spanning trees per qubit relative to the ring, [N(beta)/N(0)]^(1/n), against theta, from figS1e.csv.
    python plot_figS1e.py  ->  figS1e.pdf, .svg, .png (its part of the whole figure)"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from figS1_common import curves, figure, label, save_panel  # noqa: E402


def draw(ax):
    curves(ax, HERE / "figS1e.csv")
    ax.set_yscale("linear")
    ax.set_ylabel(r"$[\mathcal{N}(\beta)/\mathcal{N}(0)]^{1/n}$")
    label(ax, "e")


if __name__ == "__main__":
    fig, axs, cb = figure()
    draw(axs[4])
    save_panel(fig, axs[4], HERE / "figS1e")
