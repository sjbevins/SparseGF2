"""Fig. S2(b): the contiguous distance per qubit <d_cont | k > 0>/n, beta = 0, n = 256, from figS2b.csv.
    python plot_figS2b.py  ->  figS2b.pdf, .svg, .png (the panel on its own, with its column's color bar)"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from figS2_common import PANELS, colorbar, draw, panel_figure, save  # noqa: E402

fig, ax, cax = panel_figure()
m = draw(ax, "b", HERE / "figS2b.csv")
colorbar(fig, cax, m, PANELS["b"][0])
save(fig, HERE / "figS2b")
