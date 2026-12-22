"""Fig. S9: the seven angles, each drawn by its own script, on one canvas (one column per angle in each block, beta = 0
at the left), with the color bar.
    python make_figS9.py  ->  figS9.pdf, .svg, .png"""
import importlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from figS9_common import ANGLES, colorbar, figure, save  # noqa: E402

sys.path[:0] = [str(HERE / f"j{j:02d}") for j in ANGLES]

if __name__ == "__main__":
    fig, A = figure()
    for k, j in enumerate(ANGLES):
        im = importlib.import_module(f"plot_figS9_j{j:02d}").draw(A[:, k])
    colorbar(fig, A, im)
    save(fig, HERE / "figS9")
