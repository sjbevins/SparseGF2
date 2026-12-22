"""Fig. S5(b): the distribution of A*/n over the 1000 circuits at n = 4096 and T = 96, on the ring and at beta = 1: the
share of circuits in each logarithmic bin of whole qubits (bars) with its binomial standard error, from figS5b.csv; the
key of the two ends.
    python plot_figS5b.py  ->  figS5b.pdf, .svg, .png (its part of the whole figure)"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from figS5_common import COLOR, ENDS, FS, KEY, figure, label, read, save_panel  # noqa: E402


def draw(bx):
    d = read(HERE / "figS5b.csv")
    for b in ENDS:
        m = d["beta"] == b
        lo, hi, share, se = d["bin_lo"][m], d["bin_hi"][m], d["share"][m], d["se"][m]
        bx.bar(lo, share, width=(hi - lo) * 0.92, align="edge", color=COLOR[b], alpha=0.45, lw=0, label=KEY[b],
               zorder=2)
        on = d["count"][m] > 0  # bars of one error each way, at the bin's geometric middle; the lower one kept above 0
        bx.errorbar(np.sqrt(hi * lo)[on], share[on], [np.minimum(se, 0.95 * share)[on], se[on]], fmt="none",
                    ecolor=COLOR[b], elinewidth=0.6, zorder=3)
    n, T = int(d["n"][0]), int(d["T"][0])
    bx.set_xscale("log")
    bx.set_xlim(1 / n, 1.0)
    bx.set_yscale("log")
    bx.set_ylim(5e-4, 4.0)  # the upper middle is empty on the log axis: the ring peaks at the left, beta = 1 at the right
    bx.set_xlabel(r"$A^*/n$", fontsize=FS + 1, labelpad=1)
    bx.set_ylabel("share of circuits", fontsize=FS + 1, labelpad=1)
    bx.tick_params(labelsize=FS)
    label(bx, "b", 0.97, "right")
    bx.legend(fontsize=FS - 0.5, frameon=False, loc="upper center", bbox_to_anchor=(0.46, 1.0), ncol=1,
              handlelength=1.0, handletextpad=0.3, columnspacing=0.8, borderaxespad=0.3)
    bx.text(0.46, 0.72, rf"$n={n}$, $T={T}$", transform=bx.transAxes, ha="center", va="top", fontsize=FS)


if __name__ == "__main__":
    fig, axs = figure()
    draw(axs[1])
    save_panel(fig, axs[1], HERE / "figS5b")
