"""Fig. S2, the whole figure, from the eight panels' CSVs (a/figS2a.csv ... h/figS2h.csv).
    python make_figS2.py  ->  figS2.pdf, .svg, .png"""
from pathlib import Path

from figS2_common import PANELS, colorbar, draw, figure, save

HERE = Path(__file__).resolve().parent

fig, ax, cax = figure()
for letter, (q, b, n) in PANELS.items():
    m = draw(ax[letter], letter, HERE / letter / f"figS2{letter}.csv", xlabel=b == "1", ylabel=q == "k")
    if b == "1":
        colorbar(fig, cax[q], m, q)
save(fig, HERE / "figS2")
