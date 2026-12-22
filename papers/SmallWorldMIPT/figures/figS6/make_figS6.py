"""Fig. S6: the three panels, each drawn by its own script, on one canvas.
    python make_figS6.py  ->  figS6.pdf, .svg, .png"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)] + [str(HERE / p) for p in "abc"]
from figS6_common import figure, save  # noqa: E402
import plot_figS6a  # noqa: E402
import plot_figS6b  # noqa: E402
import plot_figS6c  # noqa: E402

if __name__ == "__main__":
    fig, axs = figure()
    plot_figS6a.draw(axs["a"], axs["a2"])
    plot_figS6b.draw(axs["b"])
    plot_figS6c.draw(axs["c"])
    save(fig, HERE / "figS6")
