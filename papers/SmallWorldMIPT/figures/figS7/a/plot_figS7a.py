"""Fig. S7(a): T_enc(beta)/T_enc(0) against the expected number of rewired bonds 2 n beta (log axis) at each size
n = 64-512, the median over the 19 rates p = 0.01-0.10 (line) and their quartiles (band) at the angles j = 1-49
(figS7a.csv); sizes as tints of plum, light = small n, with a strip key; gray span, from the smallest 2 n beta at which
lambda_2 doubles to the largest at which the mean path length L halves, over the sizes of figS7a_graphs.csv.
    python plot_figS7a.py  ->  figS7a.pdf, .svg, .png (its part of the whole figure)"""
import sys
from pathlib import Path

from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from figS7_common import FS, SHADE, SIZES, figure, finish, read, save_panel, strip  # noqa: E402


def draw(ax):
    d, g = read(HERE / "figS7a.csv"), read(HERE / "figS7a_graphs.csv")
    ax.axvspan(g["lambda2_doubles"].min(), g["L_halves"].max(), color="0.5", alpha=0.12, lw=0, zorder=0)
    for k, n in enumerate(SIZES):
        m = d["n"] == n
        ax.fill_between(d["x_2nbeta"][m], d["q25"][m], d["q75"][m], color=SHADE[n], alpha=0.22, lw=0, zorder=1)
        ax.plot(d["x_2nbeta"][m], d["median"][m], color=SHADE[n], lw=0.8, zorder=2 + 0.01 * k)
    ax.axhline(1, color="0.6", lw=0.5, zorder=0)
    ax.set_xscale("log")
    ax.set_xlim(0.1, 1200)
    ax.set_ylim(0.25, 1.06)
    ax.xaxis.set_major_locator(FixedLocator([0.1, 1, 10, 100, 1000]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(FixedLocator([0.25, 0.5, 0.75, 1]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel(r"$2n\beta$", fontsize=FS + 0.5, labelpad=1)
    ax.set_ylabel(r"$T_{\mathrm{enc}}(\beta)/T_{\mathrm{enc}}(0)$", fontsize=FS + 0.5, labelpad=1.5)
    strip(ax, [SHADE[n] for n in SIZES], [0.05, 0.13, 0.27, 0.05], r"$64$", r"$512$", FS - 1.5)
    finish(ax, "a", 0.84, "top")


if __name__ == "__main__":
    fig, axs = figure()
    draw(axs[0])
    save_panel(fig, axs[0], HERE / "figS7a")
