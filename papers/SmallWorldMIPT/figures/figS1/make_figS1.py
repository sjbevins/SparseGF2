"""Fig. S1: the eight panels, each drawn by its own script, on one canvas.
    python make_figS1.py  ->  figS1.pdf, .svg, .png"""
import importlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)] + [str(HERE / p) for p in "abcdefgh"]
from figS1_common import PANELS, figure, save  # noqa: E402

if __name__ == "__main__":
    fig, axs, cb = figure()
    for p, ax in zip(PANELS, axs):
        importlib.import_module(f"plot_figS1{p}").draw(ax)
    save(fig, HERE / "figS1")
