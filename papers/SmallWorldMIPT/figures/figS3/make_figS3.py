"""Fig. S3: the three panels, each drawn by its own script, on one canvas.
    python make_figS3.py  ->  figS3.pdf, .svg, .png"""
import importlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)] + [str(HERE / p) for p in "abc"]
from figS3_common import figure, save  # noqa: E402

if __name__ == "__main__":
    fig, axs = figure()
    for p, ax in zip("abc", axs):
        importlib.import_module(f"plot_figS3{p}").draw(ax)
    save(fig, HERE / "figS3")
