"""What the panel scripts of Fig. 2 share: the style, the canvas with its four panels, the arrows, reading the CSVs,
and saving (matplotlib draws the figure; PyMuPDF then places the soup-can cartoons of (b), which are vector artwork,
and cuts each panel's own files from the whole)."""
import csv
import logging
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
logging.getLogger("fontTools").setLevel(logging.ERROR)  # quiet notes from font subsetting
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402

HERE = Path(__file__).resolve().parent

STYLE = {  # the paper's style: Computer Modern from matplotlib's own fonts, no LaTeX
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.unicode_minus": False,
    "axes.formatter.use_mathtext": True,
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.45,
    "ytick.minor.width": 0.45, "xtick.major.size": 2.6, "ytick.major.size": 2.6, "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
    "ytick.right": True, "lines.linewidth": 1.0, "savefig.dpi": 300, "pdf.fonttype": 42,
    "legend.frameon": False, "axes.labelpad": 2.0,
}
plt.rcParams.update(STYLE)

# the layout, in inches: one PRL column (3.375 in) by 3.14 in; four panels of one size in two rows
W, H = 3.375, 3.14
LEFT, GUTTER, RIGHT, BOTTOM, ROWGAP, TOP = 0.49, 0.49, 0.06, 0.30, 0.46, 0.16
LABEL_DX, LABEL_DY = 0.36, 0.03  # each panel's letter: this far left of and above its axes' top left corner
PANEL_W = (W - LEFT - GUTTER - RIGHT) / 2
PANEL_H = (H - BOTTOM - ROWGAP - TOP) / 2
KEY_FS, NOTE_FS = 6.5, 6.5  # pt: the keys' and the notes' text


def rect(col, row):
    """a panel's place [x0, y0, width, height] in figure fractions: col 0 left, 1 right; row 0 bottom, 1 top"""
    x = LEFT + PANEL_W + GUTTER if col else LEFT
    y = BOTTOM + PANEL_H + ROWGAP if row else BOTTOM
    return [x / W, y / H, PANEL_W / W, PANEL_H / H]


PLACES = {"a": (0, 1), "b": (1, 1), "c": (0, 0), "d": (1, 0)}


def figure():
    """the whole figure's canvas and its four panels {"a": axes, ...}, each with its letter"""
    fig = plt.figure(figsize=(W, H))
    ax = {}
    for s in "adbc":  # this creation order matters where the panels' artists overlap
        ax[s] = fig.add_axes(rect(*PLACES[s]))
    for s in "abcd":
        ax[s].text(-LABEL_DX / PANEL_W, 1.0 + LABEL_DY / PANEL_H, f"({s})", transform=ax[s].transAxes, ha="left",
                   va="bottom", fontsize=8)
    return fig, {s: ax[s] for s in "abcd"}


def read(path):
    """a CSV as a numpy record array (strings stay strings; no comment character, as colors start with #)"""
    return np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8", comments=None)


def rows(path):
    """a CSV as a list of dicts of strings"""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# the arrows of (b) and (c): a black 0.8 pt line with an open chevron head (1.25 times matplotlib's "->" at scale 10)
ARROW_STYLE = "->,head_length=0.26,head_width=0.13"
ARROW_LW = 0.5 * 1.6  # pt
ARROW_SCALE = 10 * 1.25
STRAIGHT_HEADS = 1.6  # a curved arrow's straight last piece, in head lengths


def arrow(ax, start, target, rad, stop):
    """an arrow from start (axes fraction) to target (data), ending stop pt short of it, bent by rad (matplotlib's
    "arc3" curve: 0 is straight, the sign picks the side it bows to)"""
    # a curved arrow is its arc up to STRAIGHT_HEADS head lengths before the tip, then a straight piece carrying the
    # head, so that the head lines up with the shaft
    if rad:
        px = ax.figure.dpi / 72
        S, T = ax.transAxes.transform(start), ax.transData.transform(target)
        C = (S + T) / 2 + rad * np.array([(T - S)[1], -(T - S)[0]])  # arc3's control point
        ts = np.linspace(0, 1, 4001)
        B = ((1 - ts) ** 2)[:, None] * S + (2 * (1 - ts) * ts)[:, None] * C + (ts ** 2)[:, None] * T
        i = int(np.flatnonzero(np.hypot(*(B - T).T) >= (STRAIGHT_HEADS * 0.26 * ARROW_SCALE + stop) * px)[-1])
        sub = np.array([S, S + ts[i] * (C - S), B[i]])  # the arc from its start to ts[i]
        verts = ax.transAxes.inverted().transform(sub)
        ax.add_patch(PathPatch(MPath(verts, [MPath.MOVETO, MPath.CURVE3, MPath.CURVE3]), transform=ax.transAxes,
                               fill=False, lw=ARROW_LW, ec="k", capstyle="round", joinstyle="miter", zorder=6))
        start, rad = tuple(verts[-1]), 0.0
    ax.annotate("", xy=target, xycoords="data", xytext=start, textcoords="axes fraction",
                arrowprops={"arrowstyle": ARROW_STYLE, "lw": ARROW_LW, "color": "k", "fc": "k", "ec": "k",
                            "mutation_scale": ARROW_SCALE, "shrinkA": 0.0, "shrinkB": stop,
                            "connectionstyle": f"arc3,rad={rad}", "joinstyle": "miter", "capstyle": "butt"},
                zorder=6)


# each panel's cell of the whole figure, in pt from the top left corner: the cells meet in the white gaps between the
# panels' ink (x 121.08-124.56 between the columns; y 112.68-114.36 on the left, 111.48-114.36 on the right), on whole
# pixels of the 600-dpi files (multiples of 0.12 pt)
CELLS = {"a": (0.0, 0.0, 122.76, 113.52), "b": (122.76, 0.0, 243.0, 112.92),
         "c": (0.0, 113.52, 122.76, 226.08), "d": (122.76, 112.92, 243.0, 226.08)}


def save(fig, stem, cell=None, cans=False):
    """stem.pdf, .png (600 dpi), .svg: matplotlib writes the figure (stem_mpl.pdf, kept only until the end), PyMuPDF
    places the cartoons of (b) when `cans`, and cuts the cell (pt from the top left) when given"""
    import fitz  # PyMuPDF

    stem = Path(stem)
    base = stem.with_name(stem.name + "_mpl.pdf")
    fig.savefig(base, metadata={"CreationDate": None})
    doc = fitz.open(base)
    page = doc[0]
    if cans:
        art = fitz.open(HERE / "b" / "soupcans.pdf")
        for c in rows(HERE / "b" / "fig2b_cans.csv"):  # each cartoon: its rectangle on the page, its part of the art
            target = fitz.Rect(*(float(c[k]) for k in ("page_x0", "page_y0", "page_x1", "page_y1")))
            clip = fitz.Rect(*(float(c[k]) for k in ("art_x0", "art_y0", "art_x1", "art_y1")))
            page.show_pdf_page(target, art, 0, clip=clip, keep_proportion=True, overlay=True)
    if cell is not None:  # the page cropped to the cell (its crop box; the drawing itself unchanged)
        page.set_cropbox(fitz.Rect(*cell))
    doc.save(f"{stem}.pdf", garbage=3, deflate=True, no_new_id=True)
    doc.close()
    base.unlink()
    doc = fitz.open(f"{stem}.pdf")
    doc[0].get_pixmap(dpi=600).save(f"{stem}.png")
    Path(f"{stem}.svg").write_text(doc[0].get_svg_image(text_as_path=True), encoding="utf-8")
    doc.close()
