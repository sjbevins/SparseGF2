"""Fig. S1(h): the arc expansion relative to the ring, h_arc(beta)/h_arc(0), against theta, from figS1h.csv.
    python plot_figS1h.py  ->  figS1h.pdf, .svg, .png (its part of the whole figure)"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from figS1_common import curves, figure, label, save_panel  # noqa: E402


def draw(ax):
    curves(ax, HERE / "figS1h.csv")
    ax.set_yscale("log")
    ax.set_ylabel(r"$h_{\mathrm{arc}}(\beta)/h_{\mathrm{arc}}(0)$")
    label(ax, "h")


if __name__ == "__main__":
    fig, axs, cb = figure()
    draw(axs[7])
    save_panel(fig, axs[7], HERE / "figS1h")
