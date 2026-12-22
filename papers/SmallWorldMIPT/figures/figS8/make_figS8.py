"""Fig. S8: the seven angles, each drawn by its own script, on one canvas (one column per angle, beta = 0 at the left).
    python make_figS8.py  ->  figS8.pdf, .svg, .png"""
import importlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from figS8_common import ANGLES, figure, save  # noqa: E402

sys.path[:0] = [str(HERE / f"j{j:02d}") for j in ANGLES]

if __name__ == "__main__":
    fig, A = figure()
    for k, j in enumerate(ANGLES):
        importlib.import_module(f"plot_figS8_j{j:02d}").draw(A[0, k], A[1, k])
    save(fig, HERE / "figS8")
