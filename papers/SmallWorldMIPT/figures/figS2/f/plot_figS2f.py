"""Fig. S2(f): the contiguous distance per qubit <d_cont | k > 0>/n, beta = 1, n = 256, from figS2f.csv.
    python plot_figS2f.py  ->  figS2f.pdf, .svg, .png (the panel on its own, with its column's color bar)"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from figS2_common import PANELS, colorbar, draw, panel_figure, save  # noqa: E402

fig, ax, cax = panel_figure()
m = draw(ax, "f", HERE / "figS2f.csv")
colorbar(fig, cax, m, PANELS["f"][0])
save(fig, HERE / "figS2f")
