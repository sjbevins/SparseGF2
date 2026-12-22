"""Fig. S10: the three panels, (a) p_c, (b) nu, and (c) z, each drawn by its own script, on one canvas.
    python make_figS10.py  ->  figS10.pdf, .svg, .png"""
import importlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from figS10_common import figure, save  # noqa: E402

sys.path[:0] = [str(HERE / p) for p in "abc"]

if __name__ == "__main__":
    fig, A = figure()
    for ax, p in zip(A, "abc"):
        importlib.import_module(f"plot_figS10_{p}").draw(ax)
    save(fig, HERE / "figS10")
