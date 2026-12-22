"""Fig. 1: the three panels, each drawn by its own script, on one canvas.    python make_fig1.py  ->  fig1.pdf, .svg, .png"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "a"), str(HERE / "b"), str(HERE / "c")]
from fig1_common import figure, save  # noqa: E402
import plot_fig1a  # noqa: E402
import plot_fig1b  # noqa: E402
import plot_fig1c  # noqa: E402

if __name__ == "__main__":
    fig, grid = figure()
    plot_fig1a.draw(grid)
    plot_fig1b.draw(grid)
    plot_fig1c.draw(fig, grid)
    save(fig, HERE / "fig1")
