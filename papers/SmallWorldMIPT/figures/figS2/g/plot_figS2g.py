"""Fig. S2(g): the encoding front Phi_n = P(tau_enc <= T), beta = 1, n = 2048, from figS2g.csv.
    python plot_figS2g.py  ->  figS2g.pdf, .svg, .png (the panel on its own, with its column's color bar)"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from figS2_common import PANELS, colorbar, draw, panel_figure, save  # noqa: E402

fig, ax, cax = panel_figure()
m = draw(ax, "g", HERE / "figS2g.csv")
colorbar(fig, cax, m, PANELS["g"][0])
save(fig, HERE / "figS2g")
