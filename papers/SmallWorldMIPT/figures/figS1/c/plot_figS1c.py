"""Fig. S1(c): the algebraic connectivity relative to the ring, lambda_2(beta)/lambda_2(0), against theta, from figS1c.csv.
    python plot_figS1c.py  ->  figS1c.pdf, .svg, .png (its part of the whole figure)"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from figS1_common import curves, figure, label, save_panel  # noqa: E402


def draw(ax):
    curves(ax, HERE / "figS1c.csv")
    ax.set_yscale("log")
    ax.set_ylabel(r"$\lambda_2(\beta)/\lambda_2(0)$")
    label(ax, "c")


if __name__ == "__main__":
    fig, axs, cb = figure()
    draw(axs[2])
    save_panel(fig, axs[2], HERE / "figS1c")
