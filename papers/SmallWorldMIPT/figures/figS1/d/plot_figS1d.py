"""Fig. S1(d): the standard deviation of the degrees relative to the mean degree, sigma_deg(beta)/4, with the size key, against theta, from figS1d.csv.
    python plot_figS1d.py  ->  figS1d.pdf, .svg, .png (its part of the whole figure)"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from figS1_common import curves, figure, label, save_panel  # noqa: E402


def draw(ax):
    curves(ax, HERE / "figS1d.csv")
    ax.set_yscale("linear")
    ax.set_ylabel(r"$\sigma_{\deg}(\beta)/4$")
    label(ax, "d")


if __name__ == "__main__":
    fig, axs, cb = figure()
    draw(axs[3])
    save_panel(fig, axs[3], HERE / "figS1d", extra=cb.ax)
