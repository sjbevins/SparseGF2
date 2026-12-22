"""Fig. 2: the four panels, each drawn by its own script, on one canvas; the cartoons of (b) placed with PyMuPDF.
    python make_fig2.py  ->  fig2.pdf, .png, .svg"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)] + [str(HERE / p) for p in "abcd"]
from fig2_common import figure, save  # noqa: E402
import plot_fig2a  # noqa: E402
import plot_fig2b  # noqa: E402
import plot_fig2c  # noqa: E402
import plot_fig2d  # noqa: E402

if __name__ == "__main__":
    fig, ax = figure()
    plot_fig2a.draw(ax["a"])
    plot_fig2d.draw(ax["d"])
    plot_fig2b.draw(ax["b"])
    plot_fig2c.draw(ax["c"])
    save(fig, HERE / "fig2", cans=True)
