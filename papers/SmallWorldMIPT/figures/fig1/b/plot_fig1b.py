"""Fig. 1(b): the purification picture, a schematic (no data). Qubits Q = A-bar + A go through a circuit of depth T:
gates (blue) on the graph's bonds (beta), measurements (red) at rate p; each qubit starts Bell-paired with R.
    python plot_fig1b.py  ->  fig1b.pdf, .svg, .png"""
import sys
from pathlib import Path

import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import MathTextParser
from matplotlib.patches import Circle, Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fig1_common import PT, TWO_Y, figure, save  # noqa: E402

CROP = (0.0, 0.0, 1.57, 1.99)  # (b)'s part of the whole figure, inches
INK, BLUE, Q_BLUE, RED, NAVY = "#1C1C1C", "#4E7BB5", "#5A8BCB", "#CD4A3D", "#273445"
# the drawing, in grid pixels (y down): the wires' x, the gates (y, x from, x to), the measurements (x, y), the box
WIRES = [123.1, 152.5, 181.25, 210.6, 240.0, 269.4, 298.75, 327.5, 356.9, 385.6]
GATES = [(656.1, 255.1, 313.6), (658.1, 123.1, 182.1), (667.0, 354.4, 384.0), (680.0, 204.1, 263.0),
         (702.9, 191.1, 337.9), (719.5, 306.8, 365.2), (728.5, 127.7, 185.4), (732.9, 255.0, 284.9),
         (746.4, 355.6, 384.4), (750.9, 152.0, 210.3), (762.2, 255.1, 284.9), (781.6, 180.2, 326.9),
         (804.9, 177.1, 206.3), (806.9, 238.8, 384.6), (829.7, 355.5, 384.5), (833.8, 119.1, 177.1),
         (842.7, 269.0, 327.0), (868.3, 151.9, 181.1), (868.3, 239.8, 385.4), (888.2, 355.4, 384.5),
         (895.1, 210.5, 268.9), (914.4, 122.1, 181.1), (920.0, 239.9, 356.9)]
CROSSES = [(298.2, 678.0), (152.1, 695.2), (223.0, 726.8), (327.0, 745.6), (356.1, 783.6), (148.5, 790.5),
           (235.1, 827.2), (211.0, 856.3), (152.0, 893.2), (327.2, 893.3)]
X0, Y0, X1, Y1 = 105.0, 641.75, 405.0, 941.75
# the top row "Q = A-bar + A ... R" on one baseline (grid y, as the PNG sets it), and the ellipsis under the circuit
BASE, ELLIPSIS_Y = 557.17, 970.0


def vector_rise(s, fontsize):
    """How far (pt) above its baseline mathtext sets the glyph of a one-glyph string s in vector output (PDF, SVG): the
    box's height rounded up to a whole point, less the height"""
    return float(MathTextParser("path").parse(s, 72, FontProperties(size=fontsize)).glyphs[0][-1])


def tube(grid, x_left, x_right, y_turn, depth):
    """A Bell pair to R: down from the box's bottom, a half-ellipse, up to the top of the wires."""
    xc, a = (x_left + x_right) / 2, (x_right - x_left) / 2
    t = np.linspace(np.pi, 0, 120)
    xs = np.r_[x_left, xc + a * np.cos(t), x_right]
    ys = np.r_[Y1, y_turn + depth * np.sin(t), 605.5]
    grid.plot(xs, ys, color=INK, lw=3.2 / PT, solid_joinstyle="round", solid_capstyle="butt", zorder=1)


def draw(grid):
    k = dict(fontsize=8.5, ha="center", va="center")
    grid.text(8, 452, "(b)", fontsize=8, ha="left", va="center")
    for x, s, color in ((66, r"$Q$", Q_BLUE), (125, r"$=$", Q_BLUE), (190, r"$\overline{A}$", Q_BLUE),
                        (262, r"$+$", Q_BLUE), (334, r"$A$", Q_BLUE), (509, r"$R$", "#5C4A9E")):
        y = BASE + vector_rise(s, k["fontsize"]) * PT  # lower by the rise in the PDF and SVG (grid y runs down)
        TWO_Y.append((grid.text(x, y, s, color=color, **dict(k, va="baseline")), y, BASE))
    for xa, xb in ((110.6, 279.4), (286.25, 396.9)):  # the brackets of A-bar and A
        grid.plot([xa, xa, xb, xb], [594.25, 579.25, 579.25, 594.25], color=Q_BLUE, lw=4.2 / PT,
                  solid_joinstyle="miter", solid_capstyle="butt")
    for x in WIRES:
        grid.plot([x, x], [605.5, Y0], color=INK, lw=3.0 / PT, solid_capstyle="butt")
    tube(grid, 386.25, 463.75, 966.75, 38.75)
    tube(grid, 357.5, 481.25, 959.2, 61.9)
    tube(grid, 123.1, 565.6, 975.0, 105.5)
    grid.text(522, 612, r"$\cdots$", fontsize=7, ha="center", va="center", color=INK)
    grid.add_patch(Rectangle((X0, Y0), X1 - X0, Y1 - Y0, fc="#E8F3F6", ec=INK, lw=4.0 / PT, zorder=2, joinstyle="miter"))
    for y, a, b in GATES:
        grid.plot([a, b], [y, y], color=BLUE, lw=3.6 / PT, solid_capstyle="butt", zorder=3)
        for x in (a, b):
            grid.add_patch(Circle((x, y), 5.6, fc=NAVY, ec="none", zorder=4))
    for x, y in CROSSES:
        for s in (1, -1):
            grid.plot([x - 8.6, x + 8.6], [y - s * 8.6, y + s * 8.6], color=RED, lw=4.4 / PT, solid_capstyle="butt",
                      zorder=5)
    grid.text(247, ELLIPSIS_Y, r"$\cdots$", fontsize=7, ha="center", va="center", color=INK)
    grid.text(20, 663, r"$p$", color=RED, **k)
    grid.plot([40.6, 137.5], [669.0, 688.0], color=RED, lw=3.0 / PT, solid_capstyle="butt")
    grid.text(25, 799, r"$T$", color=INK, **k)
    grid.annotate("", xy=(69, 717), xytext=(69, 919), arrowprops=dict(arrowstyle="<->", lw=3.6 / PT, color=INK,
                                                                       mutation_scale=7, shrinkA=0, shrinkB=0))
    grid.text(58, 976, r"$\beta$", color="#333333", **k)
    grid.plot([84, 153], [972, 927], color=BLUE, lw=3.0 / PT, solid_capstyle="butt", zorder=6)


if __name__ == "__main__":
    fig, grid = figure()
    draw(grid)
    save(fig, HERE / "fig1b", CROP)
