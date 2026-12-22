"""Fig. 4: the four panels, each drawn by its own script, on one canvas.
    python make_fig4.py  ->  fig4.pdf, .svg, .png
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)] + [str(HERE / p) for p in "abcd"]
from fig4_common import figure, letter, save  # noqa: E402
import plot_fig4a  # noqa: E402
import plot_fig4b  # noqa: E402
import plot_fig4c  # noqa: E402
import plot_fig4d  # noqa: E402

if __name__ == "__main__":
    fig, ax = figure()
    plot_fig4a.draw(ax["a"])
    plot_fig4b.draw(ax["b"])
    plot_fig4c.draw(ax["c"])
    plot_fig4d.draw(ax["d"])
    for k in "abcd":
        letter(fig, k)
    save(fig, HERE / "fig4")
