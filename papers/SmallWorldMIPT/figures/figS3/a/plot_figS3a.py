"""Fig. S3(a): the exponent alpha_T of <d_cont | k > 0> ~ n^alpha_T at a depth T shared by all sizes (each family's
depth at n = 256: T = 32, 64, 128, 256, 1024), against theta, from figS3a.csv.
    python plot_figS3a.py  ->  figS3a.pdf, .svg, .png (its part of the whole figure)"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from figS3_common import FAM, T256, alpha_axis, curve, figure, label, save_panel, zero_line  # noqa: E402


def draw(ax):
    d = np.genfromtxt(HERE / "figS3a.csv", delimiter=",", names=True)
    for m in FAM:
        curve(ax, d["theta"], d[f"alpha_T{T256[m]}"], m, se=d[f"se_T{T256[m]}"])
    alpha_axis(ax, r"$\alpha_T$")
    zero_line(ax)
    label(ax, "a")


if __name__ == "__main__":
    fig, axs = figure()
    draw(axs[0])
    save_panel(fig, axs[0], HERE / "figS3a")
