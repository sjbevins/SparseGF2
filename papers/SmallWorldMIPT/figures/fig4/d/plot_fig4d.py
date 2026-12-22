"""Fig. 4(d): the scaling collapse on fully rewired graphs (beta = 1): med tau_1 / (n^z e^{n^-omega G}) against
x = (delta + b delta^2) n^(1/nu), delta = p - p_c, for n = 64-1024 (light to dark red); inset: the same quantity
against p near p_c, the sizes crossing at the fitted p_c (gray dashed).
    python plot_fig4d.py  ->  fig4d.pdf, .svg, .png (the panel's cell of the whole figure)
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fig4_common import BETA1, CELLS, collapse, figure, letter, save  # noqa: E402


def draw(ax):
    collapse(ax, "d", r"$\beta=1$", BETA1, key_rect=[0.55, 0.20, 0.30, 0.045], key_above=False,
             inset_xlim=(0.335, 0.425), inset_xticks=[0.35, 0.40], inset_ylim=(5.9, 15.0), inset_yticks=[6, 10, 14])


if __name__ == "__main__":
    fig, ax = figure("d")
    draw(ax["d"])
    letter(fig, "d")
    save(fig, HERE / "fig4d", CELLS["d"])
