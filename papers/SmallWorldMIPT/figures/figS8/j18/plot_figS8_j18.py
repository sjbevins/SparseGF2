"""Fig. S8, beta = 0.298 (theta_18 = 18 pi/98): the final fit, Eq. (S32), at this angle,
drawn by figS8_common.top and .bottom from figS8_j18.csv, figS8_j18_curves.csv, and figS8_j18_fit.csv.
    python plot_figS8_j18.py  ->  figS8_j18.pdf, .svg, .png (its part of the whole figure)"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from figS8_common import ANGLES, bottom, figure, read, save_panel, top  # noqa: E402

J = 18


def draw(axt, axb):
    d, c, f = (read(HERE / f"figS8_j18{s}.csv") for s in ("", "_curves", "_fit"))
    top(axt, J, d, c, f)
    bottom(axb, J, d, f)


if __name__ == "__main__":
    fig, A = figure()
    k = ANGLES.index(J)
    draw(A[0, k], A[1, k])
    save_panel(fig, [A[0, k], A[1, k]], HERE / "figS8_j18")
