"""Fig. S2(h): the front's variance over circuits, Phi_n(1 - Phi_n), beta = 1, n = 2048, from figS2h.csv.
    python plot_figS2h.py  ->  figS2h.pdf, .svg, .png (the panel on its own, with its column's color bar)"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from figS2_common import PANELS, colorbar, draw, panel_figure, save  # noqa: E402

fig, ax, cax = panel_figure()
m = draw(ax, "h", HERE / "figS2h.csv")
colorbar(fig, cax, m, PANELS["h"][0])
save(fig, HERE / "figS2h")
