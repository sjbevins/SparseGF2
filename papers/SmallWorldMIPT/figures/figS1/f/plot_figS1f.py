"""Fig. S1(f): the mean effective resistance between two qubits relative to the ring, R_bar(beta)/R_bar(0), against theta, from figS1f.csv.
    python plot_figS1f.py  ->  figS1f.pdf, .svg, .png (its part of the whole figure)"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from figS1_common import curves, figure, label, save_panel  # noqa: E402


def draw(ax):
    curves(ax, HERE / "figS1f.csv")
    ax.set_yscale("log")
    ax.set_ylabel(r"$\bar R(\beta)/\bar R(0)$")
    label(ax, "f")


if __name__ == "__main__":
    fig, axs, cb = figure()
    draw(axs[5])
    save_panel(fig, axs[5], HERE / "figS1f")
