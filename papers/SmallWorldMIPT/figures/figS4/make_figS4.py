"""Fig. S4: the three panels, each drawn by its own script, on one canvas.
    python make_figS4.py  ->  figS4.pdf, .svg, .png"""
import importlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)] + [str(HERE / p) for p in "abc"]
from figS4_common import figure, save  # noqa: E402

if __name__ == "__main__":
    fig, axs = figure()
    for p, ax in zip("abc", axs):
        importlib.import_module(f"plot_figS4{p}").draw(ax)
    save(fig, HERE / "figS4")
