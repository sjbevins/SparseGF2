"""Fig. S6(a): T_enc against ln n on linear axes, the ring on the left axis and beta = 1 on the right (points with sigma,
half the 16-84% range, figS6a.csv); the fits over n >= 512 drawn from n = 64, the power law solid and the logarithm
dashed (figS6a_curves.csv); insets, the residuals (T_enc - fit)/sigma of both fits over the fitted sizes, shaded within
+-2 (figS6a.csv).
    python plot_figS6a.py  ->  figS6a.pdf, .svg, .png (its part of the whole figure)"""
import math
import sys
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from figS6_common import COLOR, ENDS, FS, LS, NT, XLIM, figure, label, read, save_panel  # noqa: E402

INSET = {0: [0.69, 0.12, 0.28, 0.27], 1: [0.33, 0.665, 0.30, 0.28]}  # in the axes' fractions


def draw(ax, ax2):
    d, c = read(HERE / "figS6a.csv"), read(HERE / "figS6a_curves.csv")
    AX = {0: ax, 1: ax2}
    for b in ENDS:
        m, k = d["beta"] == b, c["beta"] == b
        AX[b].errorbar(np.log(d["n"][m]), d["T_enc"][m], d["sigma"][m], fmt="o", ms=2.8, lw=0.7, capsize=0,
                       color=COLOR[b], zorder=3)
        for form in ("power", "log"):
            AX[b].plot(np.log(c["n"][k]), c[form][k], color=COLOR[b], lw=0.8, ls=LS[form], zorder=2)
    ax.set_xticks([math.log(t) for t in NT], [str(t) for t in NT])
    ax.set_xticks([math.log(t) for t in (128, 256, 1024, 2048, 8192, 16384)], minor=True)
    ax.set_xlim(math.log(XLIM[0]), math.log(XLIM[1]))
    ax.set_ylim(0, 760)
    ax2.set_ylim(10, 75)
    ax.set_ylabel(r"$T_{\mathrm{enc}}$, $\beta=0$", fontsize=FS + 1, labelpad=1, color=COLOR[0])
    ax2.set_ylabel(r"$T_{\mathrm{enc}}$, $\beta=1$", fontsize=FS + 1, labelpad=2, color=COLOR[1])
    ax.tick_params(axis="y", colors=COLOR[0], labelsize=FS)
    ax2.tick_params(axis="y", colors=COLOR[1], labelsize=FS)
    ax.tick_params(axis="x", which="both", labelsize=FS)
    ax.set_xlabel(r"$n$ ($\ln n$ axis)", fontsize=FS + 1, labelpad=1)
    label(ax, "a", 0.025, 0.95, "top")
    hd = [Line2D([], [], color="0.3", lw=0.8, ls=LS["power"], label=r"$A\,n^{\eta}$"),
          Line2D([], [], color="0.3", lw=0.8, ls=LS["log"], label=r"$a+\mu\ln n$")]
    ax.legend(handles=hd, loc="upper left", bbox_to_anchor=(0.0, 0.9), fontsize=FS - 0.5, frameon=False,
              handlelength=1.8, handletextpad=0.4, labelspacing=0.25, borderaxespad=0.4, title=r"$p\simeq p_c/2$",
              title_fontsize=FS - 0.5, alignment="left")
    # insets: the residuals over the fitted sizes, on the twin (drawn last)
    for b in ENDS:
        m = (d["beta"] == b) & np.isfinite(d["resid_power"])
        ia = ax2.inset_axes(INSET[b])
        ia.set_zorder(6)
        ia.patch.set_facecolor("white")
        ia.axhspan(-2, 2, color="0.9", lw=0, zorder=0)
        ia.axhline(0, color="0.6", lw=0.4, zorder=0)
        ia.plot(d["n"][m], d["resid_power"][m], "-o", color=COLOR[b], lw=0.7, ms=1.9)
        ia.plot(d["n"][m], d["resid_log"][m], "o", ls=LS["log"], color=COLOR[b], lw=0.7, ms=1.9, mfc="white", mew=0.6)
        ia.set_xscale("log")
        ia.xaxis.set_major_locator(FixedLocator([512, 4096, 32768]))
        ia.set_xticklabels(["512", "4096", "32768"])
        ia.xaxis.set_minor_formatter(NullFormatter())
        ia.set_xlim(420, 40000)
        ia.tick_params(which="both", labelsize=5.5, pad=1, length=1.5)
        ia.tick_params(which="minor", length=1)
        ia.set_xlabel(r"$n$", fontsize=6, labelpad=0)
        ia.set_ylabel(r"$\Delta T/\sigma$", fontsize=6, labelpad=0)
        if b == 1:
            ia.set_ylim(-4.8, 4.8)
            ia.yaxis.set_major_locator(FixedLocator([-4, -2, 0, 2, 4]))
        ia.text(0.96, 0.92 if b == 1 else 0.08, rf"$\beta={b}$", transform=ia.transAxes, ha="right",
                va="top" if b == 1 else "bottom", fontsize=6, color=COLOR[b])


if __name__ == "__main__":
    fig, axs = figure()
    draw(axs["a"], axs["a2"])
    save_panel(fig, [axs["a"], axs["a2"]], HERE / "figS6a")
