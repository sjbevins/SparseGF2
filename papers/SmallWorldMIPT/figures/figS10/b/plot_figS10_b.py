"""Fig. S10(b): nu of the fit at each of the 50 angles, with the largest size n <= 256 (light), 512, and 1024 (full
color), against theta (beta on top). Lines: the fits; bands: 16-84% of the refits to graph resamples (figS10_b.csv).
    python plot_figS10_b.py  ->  figS10_b.pdf, .svg, .png (its panel of the whole figure)"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from figS10_common import draw as draw_panel, figure, read, save_panel  # noqa: E402

KEY = "nu"


def draw(ax):
    draw_panel(ax, KEY, read(HERE / "figS10_b.csv"))


if __name__ == "__main__":
    fig, A = figure()
    draw(A[1])
    save_panel(fig, A[1], HERE / "figS10_b")
