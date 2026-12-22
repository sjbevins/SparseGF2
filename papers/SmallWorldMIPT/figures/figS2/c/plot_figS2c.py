"""Fig. S2(c): the encoding front Phi_n = P(tau_enc <= T), beta = 0, n = 2048, from figS2c.csv.
    python plot_figS2c.py  ->  figS2c.pdf, .svg, .png (the panel on its own, with its column's color bar)"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from figS2_common import PANELS, colorbar, draw, panel_figure, save  # noqa: E402

fig, ax, cax = panel_figure()
m = draw(ax, "c", HERE / "figS2c.csv")
colorbar(fig, cax, m, PANELS["c"][0])
save(fig, HERE / "figS2c")
