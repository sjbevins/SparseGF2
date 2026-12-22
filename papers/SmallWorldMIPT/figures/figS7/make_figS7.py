"""Fig. S7: the two panels, each drawn by its own script, on one canvas.
    python make_figS7.py  ->  figS7.pdf, .svg, .png"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)] + [str(HERE / p) for p in "ab"]
from figS7_common import figure, save  # noqa: E402
import plot_figS7a  # noqa: E402
import plot_figS7b  # noqa: E402

if __name__ == "__main__":
    fig, axs = figure()
    plot_figS7a.draw(axs[0])
    plot_figS7b.draw(axs[1])
    save(fig, HERE / "figS7")
