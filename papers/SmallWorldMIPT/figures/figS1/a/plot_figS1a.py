"""Fig. S1(a): the mean path length relative to the ring, L(beta)/L(0), against theta, from figS1a.csv.
    python plot_figS1a.py  ->  figS1a.pdf, .svg, .png (its part of the whole figure)"""
import sys
from pathlib import Path
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from figS1_common import curves, figure, label, save_panel  # noqa: E402


def draw(ax):
    curves(ax, HERE / "figS1a.csv")
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator([0.05, 0.1, 0.2, 0.5, 1.0]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel(r"$L(\beta)/L(0)$")
    label(ax, "a")


if __name__ == "__main__":
    fig, axs, cb = figure()
    draw(axs[0])
    save_panel(fig, axs[0], HERE / "figS1a")
