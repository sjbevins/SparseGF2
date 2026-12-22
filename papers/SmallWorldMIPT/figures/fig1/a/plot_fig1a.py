"""Fig. 1(a): the graphs W(16, beta) at beta = 0, 0.1, 0.4, 1, from fig1a_edges.csv. Blue: ring bonds kept; red:
rewired bonds (the beta = 0 and beta = 1 colors of Figs. 2 and 3, mixed with 25% black). The shape follows how far apart
the two qubits are along the ring: nearest neighbors straight, next-nearest neighbors arched inward, farther ones bent
toward the center; each curve is a cubic Bezier curve with both control points at one point c (as TikZ draws
"(a) .. controls (c) .. (b)").    python plot_fig1a.py  ->  fig1a.pdf, .svg, .png"""
import math
import sys
from pathlib import Path

import numpy as np
from matplotlib.patches import Circle, PathPatch
from matplotlib.path import Path as BPath

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fig1_common import PT, SIZE, figure, save  # noqa: E402

CROP = (0.0, 1.99, *SIZE)  # (a)'s part of the whole figure, inches
GRAPHS = [("0", 178.5, r"$\beta=0$"), ("0.1", 495.0, r"$0.1$"), ("0.4", 812.5, r"$0.4$"), ("1", 1127.5, r"$1$")]
N, CY, R = 16, 245.0, 127.0  # qubits; the circles' center height and radius, in grid pixels
RING, REWIRED = "#185BA8", "#B33B44"  # ring bonds kept, rewired bonds
LW_RING, LW_REWIRED = 3.0, 3.6  # bond widths, grid pixels (0.57 and 0.68 pt)
# next-nearest neighbors: c pulled in from the chord's midpoint, toward the center, by NNN_ARCH of the chord's length
# (0.121: three quarters of the arch that c at 0.8 of the radius gives on a 16-qubit ring)
NNN_ARCH = 0.75 * (math.cos(math.pi / 8) - 0.8) / (2 * math.sin(math.pi / 8))
REWIRED_CTRL = 0.60  # farther apart: c at 0.60 of the way from the center to the chord's midpoint


def draw(grid):
    e = np.genfromtxt(HERE / "fig1a_edges.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
    ang = 2 * np.pi * np.arange(N) / N
    for beta, cx, label in GRAPHS:
        xy = np.c_[cx + R * np.sin(ang), CY - R * np.cos(ang)]  # qubit i at angle 2 pi i / N, clockwise from the top
        center = np.array([cx, CY])
        g = e[e["beta"] == float(beta)]
        for a, b, bond in zip(g["u"], g["v"], g["bond"]):
            color, lw, z = (REWIRED, LW_REWIRED / PT, 3) if bond == "rewired" else (RING, LW_RING / PT, 2)
            d = min((a - b) % N, (b - a) % N)  # how far apart along the ring
            if d == 1:
                grid.plot(xy[[a, b], 0], xy[[a, b], 1], color=color, lw=lw, solid_capstyle="round", zorder=z)
                continue
            mid = (xy[a] + xy[b]) / 2
            if d == 2:
                u = (mid - center) / np.linalg.norm(mid - center)
                c = mid - NNN_ARCH * np.linalg.norm(xy[a] - xy[b]) * u
            else:
                c = center + REWIRED_CTRL * (mid - center)
            path = BPath([xy[a], c, c, xy[b]], [BPath.MOVETO, BPath.CURVE4, BPath.CURVE4, BPath.CURVE4])
            grid.add_patch(PathPatch(path, fill=False, ec=color, lw=lw, capstyle="round", zorder=z))
        for x, y in xy:
            grid.add_patch(Circle((x, y), 8.0, fc="#273445", ec="none", zorder=4))
        grid.text(cx, 42, label, fontsize=8.5, ha="center", va="center")
    grid.text(8, 30, "(a)", fontsize=8, ha="left", va="center")


if __name__ == "__main__":
    fig, grid = figure()
    draw(grid)
    save(fig, HERE / "fig1a", CROP)
