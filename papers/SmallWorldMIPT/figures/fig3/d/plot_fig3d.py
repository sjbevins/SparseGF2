"""Fig. 3(d): the encoding time T_enc = med tau_enc against n at p ~ p_c/2, beta = 0 (azure) and 1 (coral), with the
fitted laws (beta = 0: T_enc = A n^x, dashed; beta = 1: T_enc = a + b ln n, solid) and the 16-84% graph-bootstrap range
of each point (bars, mostly hidden under the markers); markers open where a size has fewer than 1000 graphs. Reads
fig3d_tc.csv and fig3d_fits.csv; writes fig3d.pdf, .svg, .png. Colors: fig3_common.py."""
import sys
from pathlib import Path

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.ticker import LogLocator, NullFormatter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fig3_common import KEY_MARKER, RAMP0, RAMP1, RECT, figure, panel_label, points, save

TC = np.genfromtxt(HERE / "fig3d_tc.csv", delimiter=",", names=True)
FITS = np.genfromtxt(HERE / "fig3d_fits.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
COLORS = {0: RAMP0[1], 1: RAMP1[1]}  # the full colors


def draw(ax):
    for beta in (0, 1):
        color = COLORS[beta]
        d = TC[TC["beta"] == beta]
        fit = FITS[FITS["beta"] == beta][0]
        n = np.geomspace(fit["n_from"], fit["n_to"], 80)  # the fit (made over n >= 512), drawn from n = 64
        if beta == 0:  # T_enc = A n^x, dashed
            ax.plot(n, np.exp(fit["intercept"]) * n ** fit["slope"], color=color, lw=0.9, ls=(0, (3.6, 1.8)),
                    solid_capstyle="round", dash_capstyle="butt", zorder=2)
        else:  # T_enc = a + b ln n, solid
            ax.plot(n, fit["intercept"] + fit["slope"] * np.log(n), color=color, lw=0.9, solid_capstyle="round",
                    dash_capstyle="butt", zorder=2)
        ax.add_collection(LineCollection([[(x, a), (x, b)] for x, a, b in zip(d["n"], d["T_enc_q16"], d["T_enc_q84"])],
                                         colors=[color], linewidths=0.6, capstyle="butt", zorder=2.9))
        many = d["graphs"] >= 1000  # filled markers; open where fewer than 1000 graphs
        ax.plot(d["n"][many], d["T_enc"][many], ls="none", marker="o", ms=3.1, mfc=color, mec="none", mew=0.6,
                color=color, zorder=3)
        ax.plot(d["n"][~many], d["T_enc"][~many], ls="none", marker="o", ms=3.1, mfc="white", mec=color, mew=0.6,
                color=color, zorder=4)

    # the laws (in points from a point near the right edge), the key (in points from the lower left corner), the rate
    ax.text(0, -2, r"$\beta=0$: $T_{\mathrm{enc}}\propto n^{0.4}$", transform=points(ax, (0.985, 0.975)),
            color=COLORS[0], ha="right", va="top", fontsize=6.5, zorder=3)  # 0.4: the ring's fitted exponents' mean
    ax.text(-2, 3, r"$\beta=1$: $T_{\mathrm{enc}}$ linear in $\ln n$", transform=points(ax, (0.985, 0.03)),
            color=COLORS[1], ha="right", va="bottom", fontsize=6.5, zorder=3)
    for y, yt, filled, label in ((62.397240000000004, 60.122240000000005, True, r"$\geq10^{3}$ graphs"),
                                 (54.189232187500004, 51.914232187500005, False, "100 graphs")):  # marker, baseline
        ax.plot(5.088562121212121, y, ls="none", marker="o", ms=3.1, mfc=KEY_MARKER if filled else "white",
                mec="none" if filled else KEY_MARKER, mew=0.6, transform=points(ax, (0, 0)), clip_on=False, zorder=5)
        ax.text(10.938562121212122, yt, label, transform=points(ax, (0, 0)), ha="left", va="baseline", fontsize=6.5,
                zorder=5)
    ax.text(3.5, -4.25, r"$p\simeq p_c/2$", transform=points(ax), ha="left", va="top", fontsize=6.5, zorder=5)

    ax.set(xscale="log", yscale="log", xlim=(48, 46000), ylim=(11, 2500))
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(LogLocator(base=10, numticks=10))
        axis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=100))
        axis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"system size $n$", fontsize=7, labelpad=1.5)
    ax.set_ylabel(r"$T_{\mathrm{enc}}$ (layers)", fontsize=7, labelpad=1.5)
    ax.tick_params(which="both", labelsize=6.5)
    panel_label(ax, "d")


if __name__ == "__main__":
    fig = figure()
    draw(fig.add_axes(RECT["d"]))
    save(fig, HERE / "fig3d", "d")
