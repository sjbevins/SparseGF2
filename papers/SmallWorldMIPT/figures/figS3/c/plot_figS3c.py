"""Fig. S3(c): the exponent alpha of <d_cont | k > 0> ~ n^alpha along each depth family T(n), against theta, from
figS3c.csv.
    python plot_figS3c.py  ->  figS3c.pdf, .svg, .png (its part of the whole figure)"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from figS3_common import FAM, alpha_axis, curve, figure, label, save_panel, zero_line  # noqa: E402


def draw(ax):
    d = np.genfromtxt(HERE / "figS3c.csv", delimiter=",", names=True)
    for m in FAM:
        curve(ax, d["theta"], d[f"alpha_{m}"], m, se=d[f"se_{m}"])
    alpha_axis(ax, r"$\alpha$")
    zero_line(ax)
    label(ax, "c")


if __name__ == "__main__":
    fig, axs = figure()
    draw(axs[2])
    save_panel(fig, axs[2], HERE / "figS3c")
