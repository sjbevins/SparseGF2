"""Fig. S9, the ring, beta = 0 (theta_0 = 0 pi/98): the loss landscapes of the final fit at this angle,
drawn by figS9_common.draw_maps from figS9_j00.csv.
    python plot_figS9_j00.py  ->  figS9_j00.pdf, .svg, .png (its column of both blocks of the whole figure)"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from figS9_common import ANGLES, draw_maps, figure, read, save_panel  # noqa: E402

J = 0


def draw(axes):
    return draw_maps(axes, J, read(HERE / "figS9_j00.csv"))


if __name__ == "__main__":
    fig, A = figure()
    k = ANGLES.index(J)
    draw(A[:, k])
    save_panel(fig, list(A[:, k]), HERE / "figS9_j00")
