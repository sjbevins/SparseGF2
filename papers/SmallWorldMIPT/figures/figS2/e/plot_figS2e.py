"""Fig. S2(e): the code rate <k>/n over all circuits, beta = 1, n = 256, from figS2e.csv.
    python plot_figS2e.py  ->  figS2e.pdf, .svg, .png (the panel on its own, with its column's color bar)"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from figS2_common import PANELS, colorbar, draw, panel_figure, save  # noqa: E402

fig, ax, cax = panel_figure()
m = draw(ax, "e", HERE / "figS2e.csv")
colorbar(fig, cax, m, PANELS["e"][0])
save(fig, HERE / "figS2e")
