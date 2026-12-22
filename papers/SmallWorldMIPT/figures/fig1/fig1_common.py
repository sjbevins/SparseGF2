"""What the panel scripts share: the canvas of the whole figure, its style, and how the files are saved."""
import logging

import matplotlib

matplotlib.use("Agg")
logging.getLogger("fontTools").setLevel(logging.ERROR)  # quiet notes from font subsetting
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

W_PX, H_PX = 1290.0, 1162.0  # the layout grid of the whole figure, in pixels (y runs down)
SIZE = (3.375, 3.375 * H_PX / W_PX)  # inches: one PRL column wide
PT = W_PX / (3.375 * 72)  # grid pixels per point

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


def figure():
    """The whole figure's canvas, and an invisible axes over all of it in grid pixels, for (a) and (b)."""
    fig = plt.figure(figsize=SIZE)
    grid = fig.add_axes([0, 0, 1, 1])
    grid.set_xlim(0, W_PX)
    grid.set_ylim(H_PX, 0)
    grid.set_aspect("equal")
    grid.axis("off")
    return fig, grid


# texts placed at one height for vector output (PDF, SVG) and another for raster output (PNG): (text, y_vector, y_raster),
# in grid pixels. Mathtext in vector output rounds a box's height up to a whole point and its glyph rides up by the
# rounding, while raster output sets the glyph on the baseline given; (b)'s top row is placed lower by that rise for the
# PDF and SVG, so that every file shows it on one baseline
TWO_Y = []


def place(raster):
    for t, y_vector, y_raster in TWO_Y:
        t.set_y(y_raster if raster else y_vector)


def save(fig, stem, crop=None):
    """stem.pdf, .svg (vector) and .png (600 dpi), cut to crop = (x0, y0, x1, y1), inches from the lower left."""
    box = None if crop is None else Bbox.from_extents(*crop)
    with plt.rc_context({"svg.hashsalt": "fig1"}):  # fixed SVG ids and no dates: the same figure gives the same files
        place(raster=False)
        fig.savefig(f"{stem}.pdf", bbox_inches=box, dpi=600, metadata={"CreationDate": None})
        fig.savefig(f"{stem}.svg", bbox_inches=box, dpi=600, metadata={"Date": None})
        place(raster=True)
        fig.savefig(f"{stem}.png", bbox_inches=box, dpi=600)
        place(raster=False)
