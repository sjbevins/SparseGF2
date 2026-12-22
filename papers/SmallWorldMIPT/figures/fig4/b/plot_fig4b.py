"""Fig. 4(b): the correlation-length exponent nu (plum, left axis) and the dynamical exponent z (green, right axis)
against the rewiring angle theta, each a line with its 16-84% band over 2000 graph resamples; the two ends marked and
labeled with their values.
    python plot_fig4b.py  ->  fig4b.pdf, .svg, .png (the panel's cell of the whole figure)
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fig4_common import (CELLS, FS_NOTE, FS_TICK, NU_COLOR, Z_COLOR, band, bars, figure, letter, read,  # noqa: E402
                         records, save, theta_axis)


def draw(ax):
    ex = read("b/fig4b_exponents.csv")
    ends = {(e["quantity"], e["beta"]): e for e in records("b/fig4b_ends.csv")}
    right = ax.twinx()  # z on its own axis at the right

    def end_points(axes, quantity, color):  # the ends: larger points in the end colors, edged in the series color
        for beta in ("0", "1"):
            e = ends[(quantity, beta)]
            bars(axes, [float(e["theta"])], [float(e["value"])], [float(e["bar_lo"])], [float(e["bar_hi"])], color,
                 ms=3.0, mfc=e["marker_face"], mec=color, z=6, clip=False, mew=0.8)

    def label(axes, quantity, beta, ha, va):  # an end's value (one error: statistical and systematic combined)
        e = ends[(quantity, beta)]
        axes.text(float(e["label_x"]), float(e["label_y"]), e["label"], ha=ha, va=va, fontsize=FS_NOTE,
                  color=e["label_color"])

    band(ax, ex["theta"], ex["nu"], ex["nu_q16"], ex["nu_q84"], NU_COLOR)
    end_points(ax, "nu", NU_COLOR)
    band(right, ex["theta"], ex["z"], ex["z_q16"], ex["z_q84"], Z_COLOR)
    end_points(right, "z", Z_COLOR)
    label(right, "z", "0", "left", "center")  # the ring's z to the right of its point
    label(right, "z", "1", "right", "bottom")  # beta = 1's z above its point

    ax.set_ylim(0.9, 3.2)
    right.set_ylim(0.0, 1.12)
    right.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel(r"$\nu$", color=NU_COLOR, fontsize=9, rotation=0, labelpad=4, va="center")
    right.set_ylabel(r"$z$", color=Z_COLOR, fontsize=9, rotation=0, labelpad=4, va="center")
    ax.tick_params(axis="y", which="both", left=True, right=False, colors=NU_COLOR, labelcolor=NU_COLOR)
    ax.set_yticks([1.0, 1.5, 2.0, 2.5, 3.0])
    label(ax, "nu", "0", "left", "top")  # the ring's nu below and right of its point
    label(ax, "nu", "1", "right", "bottom")  # beta = 1's nu above and left of its point
    right.tick_params(axis="y", which="both", left=False, right=True, colors=Z_COLOR, labelcolor=Z_COLOR,
                      labelsize=FS_TICK, pad=1.5)
    ax.spines["left"].set_color(NU_COLOR)
    ax.spines["right"].set_visible(False)
    right.spines["right"].set_color(Z_COLOR)
    for k in ("left", "top", "bottom"):
        right.spines[k].set_visible(False)
    right.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False, labeltop=False)
    theta_axis(ax)


if __name__ == "__main__":
    fig, ax = figure("b")
    draw(ax["b"])
    letter(fig, "b")
    save(fig, HERE / "fig4b", CELLS["b"])
