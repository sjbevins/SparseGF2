"""Fig. 4(c): the scaling collapse on the ring (beta = 0): med tau_1 / (n^z e^{n^-omega G}) against
x = (delta + b delta^2) n^(1/nu), delta = p - p_c, for n = 64-1024 (light to dark blue); inset: the same quantity
against p, the sizes crossing at the fitted p_c (gray dashed).
    python plot_fig4c.py  ->  fig4c.pdf, .svg, .png (the panel's cell of the whole figure)
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fig4_common import BETA0, CELLS, collapse, figure, letter, save  # noqa: E402


def draw(ax):
    collapse(ax, "c", r"$\beta=0$", BETA0, key_rect=[0.06, 0.06, 0.30, 0.045], key_above=True,
             inset_xlim=(0.115, 0.255), inset_xticks=[0.15, 0.2])


if __name__ == "__main__":
    fig, ax = figure("c")
    draw(ax["c"])
    letter(fig, "c")
    save(fig, HERE / "fig4c", CELLS["c"])
