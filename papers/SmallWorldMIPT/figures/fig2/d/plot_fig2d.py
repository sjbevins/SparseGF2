"""Fig. 2(d): the mean failure probability <P_f(e)> under i.i.d. erasure of each qubit with probability e, at n = 256,
T = 64 and p ~ p_c/2: the ring (blue circles) and fully rewired graphs (red squares), over all codes (filled) and over
the codes with d >= 2 (open), +- one standard error over graphs; the slope guides e and e^2; bars: the share of the codes
with d >= 2. From fig2d_points.csv, fig2d_guides.csv and fig2d_shares.csv.
    python plot_fig2d.py  ->  fig2d.pdf, .png, .svg"""
import math
import sys
from pathlib import Path

import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.textpath import TextPath
from matplotlib.transforms import offset_copy

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fig2_common import CELLS, KEY_FS, LABEL_DY, NOTE_FS, PANEL_H, figure, read, save  # noqa: E402

E_LO, E_HI = 1e-4, 0.3  # the e range of the points
MS, MEW = 2.6, 0.7  # pt: markers, their edges
COLORS = {0: "#2079E0", 1: "#EF4F5A"}  # the ring, fully rewired graphs
MARKER = {0: "o", 1: "s"}
SHARE_BOX = [0.505, 0.03, 0.47, 0.368]  # the bars' inset (axes fraction)
SHARE = {"fs": 6.0, "top": 15.8, "dy": 11.9, "bh": 3.2, "cap": 1.2, "track": [1.0, 39.0], "pad": 0.2,
         "track_c": "0.88", "title": r"codes with $d\geq2$", "title_x": 39.0}  # pt in the inset


def share_inset(ax):
    """the share of codes with d >= 2 at beta = 0 and 1: a bar each on a 0-100% track, +- one standard error, beta at
    the left and the share at the right on one baseline above the bar; the title above"""
    S, sh = SHARE, read(HERE / "fig2d_shares.csv")
    pos = ax.get_position()
    fw, fh = ax.figure.get_figwidth(), ax.figure.get_figheight()
    Wp, Hp = SHARE_BOX[2] * pos.width * fw * 72, SHARE_BOX[3] * pos.height * fh * 72  # the inset in pt
    ia = ax.inset_axes(SHARE_BOX, zorder=5)
    ia.set_xlim(0, Wp)
    ia.set_ylim(0, Hp)
    ia.set_axis_off()
    ia.patch.set_visible(False)
    depth = -float(TextPath((0, 0), r"$\beta$", size=S["fs"]).vertices[:, 1].min())  # beta's descender, pt
    xt0, xt1 = S["track"]
    L = xt1 - xt0
    for i, r in enumerate(sh):
        share, se, b = float(r["share"]), float(r["share_se"]), int(r["beta"])
        yb = Hp - S["top"] - i * S["dy"]  # the bar's center
        ia.add_patch(Rectangle((xt0, yb - S["bh"] / 2), L, S["bh"], facecolor=S["track_c"], edgecolor="none", zorder=1))
        ia.add_patch(Rectangle((xt0, yb - S["bh"] / 2), L * share, S["bh"], facecolor=COLORS[b], edgecolor="none",
                               zorder=2))
        lo, hi = max(0.0, share - se), min(1.0, share + se)
        ia.plot([xt0 + L * lo, xt0 + L * hi], [yb, yb], color="k", lw=0.5, zorder=3, solid_capstyle="butt")
        for v in (lo, hi):
            ia.plot([xt0 + L * v] * 2, [yb - S["cap"], yb + S["cap"]], color="k", lw=0.5, zorder=3)
        yt = yb + S["bh"] / 2 + S["pad"] + depth  # the row's baseline
        ia.text(xt0, yt, rf"$\beta={b}$", fontsize=S["fs"], ha="left", va="baseline", color="black", zorder=4)
        ia.text(xt1, yt, rf"${100 * share:.1f}\%$", fontsize=S["fs"], ha="right", va="baseline", color="black",
                zorder=4)
    ia.text(S["title_x"], Hp, S["title"], fontsize=S["fs"], ha="right", va="top", color="black", zorder=4)


def draw(ax):
    d = read(HERE / "fig2d_points.csv")
    ax.set_xscale("log")
    ax.set_yscale("log")
    lowest = np.inf
    for b in (0, 1):
        for codes in ("all", "d2"):
            s = d[(d["beta"] == b) & (d["codes"] == codes)]
            ok = s["P_f"] > 0
            face = COLORS[b] if codes == "all" else "white"
            ax.errorbar(s["e"][ok], s["P_f"][ok], yerr=s["P_f_se"][ok], fmt=MARKER[b], ms=MS, mfc=face, mec=COLORS[b],
                        mew=MEW, ecolor=COLORS[b], elinewidth=0.5, capsize=0, zorder=3 if codes == "all" else 2)
            lowest = min(lowest, float(np.min(s["P_f"][ok])))
    ax.set_xlim(E_LO / 1.4, E_HI * 1.4)
    ax.set_ylim(10 ** math.floor(math.log10(lowest) - 0.3), 4.0)  # room above P_f = 1 for the note
    # the slope guides, beside the curves that follow them: e over all codes, e^2 over d >= 2
    for g in read(HERE / "fig2d_guides.csv"):
        ax.plot([g["e_start"], g["e_end"]], [g["P_start"], g["P_end"]], color="k", lw=0.6, solid_capstyle="butt",
                zorder=1)
        tr = offset_copy(ax.transData, fig=ax.figure, x=g["label_dx_pt"], y=g["label_dy_pt"], units="points")
        ax.text(g["e_end"], g["P_end"], str(g["label"]), transform=tr, fontsize=6.5, ha=str(g["label_ha"]),
                va=str(g["label_va"]), zorder=4)
    share_inset(ax)
    ax.set_xlabel(r"erasure probability $e$", labelpad=1.5)
    ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1])
    # the key on the label row: filled = all codes, open = d >= 2, each with both glyphs (circle and square)
    mk = dict(ls="none", ms=MS, mew=MEW)

    def both(face):
        return (Line2D([], [], marker=MARKER[0], mfc=face or COLORS[0], mec=COLORS[0], **mk),
                Line2D([], [], marker=MARKER[1], mfc=face or COLORS[1], mec=COLORS[1], **mk))

    ax.legend([both(None), both("white")], ["all codes", r"$d\geq2$"],
              handler_map={tuple: HandlerTuple(ndivide=None, pad=0.45)}, loc="lower right",
              bbox_to_anchor=(1.0, 1.0 + LABEL_DY / PANEL_H), ncol=2, fontsize=KEY_FS, handlelength=1.5,
              handletextpad=0.35, columnspacing=1.1, borderaxespad=0.0, borderpad=0.0, frameon=False)
    ax.text(0.05, 0.955, r"$n=256,\ p\simeq p_c/2$", transform=ax.transAxes, ha="left", va="top", fontsize=NOTE_FS,
            zorder=20)
    ax.set_ylabel(r"$\langle P_f(e)\rangle$", labelpad=1.5)


if __name__ == "__main__":
    fig, ax = figure()
    for s in "abc":
        ax[s].remove()
    draw(ax["d"])
    save(fig, HERE / "fig2d", CELLS["d"])
