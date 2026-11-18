"""Every option of a plot entry ("plots" in the config), its default and what it does.

This module is the single source for three things: the defaults filled into a plot entry, the checks that reject a
bad value (an unknown key names the closest valid one), and the option tables of the documentation and of
`sparsegf2 study options`. A plot entry needs only "name" and what its kind requires ("quantity" for a heatmap,
"select" for a condition figure); every other key has a default.

The machinery (``Opt``, the checks of an entry, the tables) is in :mod:`.options`.
"""

from __future__ import annotations

import difflib
import json
from fractions import Fraction
from typing import Any, cast

from sparsegf2.study import options
from sparsegf2.study.options import (
    REQUIRED,
    Opt,
    _check,
    _formats,
    _nonnegative,
    _positive,
    _rate_range,
)

# ---------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------


def _size(v):
    ok = v is None or (
        isinstance(v, list)
        and len(v) == 2
        and all(isinstance(x, (int, float)) and x > 0 for x in v)
    )
    return None if ok else "null (the kind's own size) or [width, height] in inches"


def _range(v):
    ok = v is None or (
        isinstance(v, list)
        and len(v) == 2
        and all(isinstance(x, (int, float, str)) and not isinstance(x, bool) for x in v)
    )
    return None if ok else "null (everything) or [low, high]"


def depth_value(x) -> tuple[Fraction, str]:
    """An end of a T range, exactly: (c, "layers") for a number of layers, (c, "n") for "<c>n", c times n: 300, "300",
    "4n", "0.5n", "n". Raises ValueError for anything else (plots.depth_end reads the ends with this too)."""
    if isinstance(x, bool) or not isinstance(x, (int, float, str)):
        raise ValueError(f"not a depth: {x!r}")
    if isinstance(x, str):
        s = x.strip()
        if s.endswith("n"):
            return Fraction(s[:-1].strip() or "1"), "n"
        return Fraction(s), "layers"
    return Fraction(str(x)) if isinstance(x, float) else Fraction(x), "layers"


def _depth_end(x) -> bool:
    """A number of layers, or "<c>n" (c times n): 300, "300", "4n", "0.5n", "n"."""
    try:
        depth_value(x)
    except (ValueError, ZeroDivisionError):
        return False
    return True


def _t_range(v):
    ok = v is None or (isinstance(v, list) and len(v) == 2 and all(_depth_end(x) for x in v))
    if not ok:
        return 'null (every layer) or [low, high]: each a number of layers or "<c>n" (such as "4n")'
    if v is not None:
        (a, unit_a), (b, unit_b) = (depth_value(x) for x in v)
        if (
            unit_a == unit_b and a > b
        ):  # a window that is empty at every n (mixed ends are checked at each size)
            return f"[low, high] with low at most high (got {json.dumps(v)}: empty at every size)"
    return None


def _color_range(v):
    ok = v in ("shared", "per_figure") or (
        isinstance(v, list)
        and len(v) == 2
        and all(isinstance(x, (int, float)) for x in v)
        and v[0] < v[1]
    )
    return None if ok else '"shared", "per_figure" or [low, high]'


def _title(v):
    return (
        None
        if isinstance(v, (bool, str))
        else "true (symbols and values), false (none) or your own text"
    )


def _label(v):
    return (
        None if v is None or isinstance(v, str) else "null (the default) or a text (LaTeX in $...$)"
    )


def colormap(name: str) -> str | None:
    """The registered name of a colormap: matplotlib's own, or CMasher's ("cmr.sunburst", or just "sunburst"),
    loading CMasher when a name needs it; None if there is no such colormap."""
    import matplotlib

    if name in matplotlib.colormaps:
        return name
    bare = name[4:] if name.startswith("cmr.") else name
    try:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter(
                "ignore", SyntaxWarning
            )  # an old escape in one of CMasher's dependencies
            import cmasher  # noqa: F401 - registers the cmr.* colormaps
    except ImportError:
        return None
    for candidate in (name, f"cmr.{bare}"):
        if candidate in matplotlib.colormaps:
            return candidate
    return None


def colormap_object(name: str, part=None):
    """The colormap `name` (see colormap), keeping only the fraction part = [low, high] of it (all of it by default):
    [0.12, 1] leaves out its first 12%, such as the near-white end of a light-to-dark map."""
    import matplotlib
    import numpy as np
    from matplotlib.colors import ListedColormap

    cm = matplotlib.colormaps[cast(str, colormap(name))]
    if part is None or list(part) == [0, 1]:
        return cm
    lo, hi = part
    return ListedColormap(cm(np.linspace(lo, hi, 256)), name=f"{cm.name}[{lo},{hi}]")


def _part(v):
    ok = (
        isinstance(v, list)
        and len(v) == 2
        and all(isinstance(x, (int, float)) and not isinstance(x, bool) and 0 <= x <= 1 for x in v)
        and v[0] != v[1]
    )
    return (
        None
        if ok
        else "[low, high] within [0, 1]: the part of the colormap to use ([0, 1]: all of it)"
    )


def _has_matplotlib() -> bool:
    """Whether matplotlib imports. The config checks need it only to look a color, colormap or marker up; without
    it (the core install, no ``[study]`` extra) such a value is accepted as a non-empty string and looked up when a
    figure is drawn."""
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return False
    return True


def _is_color(c) -> bool:
    if not _has_matplotlib():
        return isinstance(c, str) and bool(c)
    from matplotlib import colors

    return isinstance(c, str) and colors.is_color_like(c)


def _is_marker(m) -> bool:
    if not _has_matplotlib():
        return isinstance(m, str) and bool(m)
    from matplotlib.lines import Line2D

    return isinstance(m, str) and m in Line2D.markers


def _cmap(v):
    if not _has_matplotlib():
        return None if v is None or (isinstance(v, str) and v) else "a colormap name"
    if v is None or (isinstance(v, str) and colormap(v)):
        return None
    import importlib.util

    import matplotlib

    hint = ""
    if isinstance(v, str) and importlib.util.find_spec("cmasher") is None:
        hint = " (CMasher's colormaps, such as cmr.sunburst, need CMasher: uv pip install cmasher)"
    close = difflib.get_close_matches(str(v), list(matplotlib.colormaps), n=1)
    return (
        "a matplotlib or CMasher colormap name"
        + (f' (did you mean "{close[0]}"?)' if close else "")
        + hint
    )


def _color(v):
    return None if _is_color(v) else "a matplotlib color (a name or #rrggbb)"


def _t_lines(v):
    if not isinstance(v, list):
        return 'a list of {"scaling": ..., "coefficient": ...} ([] for none)'
    for d in v:
        if (
            not isinstance(d, dict)
            or set(d) - {"scaling", "coefficient", "label"}
            or "scaling" not in d
        ):
            return 'items {"scaling": "const"|"log2n"|"sqrtn"|"n"|"n2", "coefficient": c, "label": optional text}'
        if d["scaling"] not in ("const", "log2n", "sqrtn", "n", "n2"):
            return f'unknown scaling "{d["scaling"]}" (const, log2n, sqrtn, n, n2)'
        if _positive(d.get("coefficient", 1)):
            return "coefficient: a positive number"
    return None


def _anchor(v):
    ok = v is None or (
        isinstance(v, list)
        and len(v) == 2
        and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)
    )
    return (
        None
        if ok
        else "null or [x, y] in the panel's units (0 to 1 inside it; below 0 or above 1 outside it)"
    )


def _optional_bool(v):
    return (
        None
        if v is None or isinstance(v, bool)
        else "null (the plot's legend setting), true or false"
    )


def _optional_location(v):
    return (
        None
        if v is None or v == "auto" or v in LOCATIONS
        else (
            f'null (the plot\'s legend setting), "auto" (beside the data: on the d_cont panel of a condition figure, upper '
            f"left when the data's peak lies in the right half of the depth axis, upper right otherwise; elsewhere "
            f"matplotlib's best), or one of {list(LOCATIONS)}"
        )
    )


def _optional_positive(v):
    return None if v is None else _positive(v)


def _fraction(v):
    return (
        None
        if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 1
        else "a number in [0, 1]"
    )


def _tau_colors(v):
    ok = isinstance(v, dict) and all(k.isdigit() and _is_color(c) for k, c in v.items())
    return None if ok else 'an object {"<l>": color}, such as {"0": "black", "1": "#7b2cbf"}'


def _per(v):
    return (
        None
        if isinstance(v, list) and set(v) <= {"n", "beta"}
        else 'a list drawn from ["n", "beta"]'
    )


def _rows(v):
    ok = isinstance(v, list) and v and set(v) <= {"d_cont", "k", "tstar"} and len(set(v)) == len(v)
    return None if ok else 'a list drawn from ["d_cont", "k", "tstar"], in the order to draw them'


def _taus(v):
    ok = isinstance(v, list) and all(
        isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in v
    )
    return None if ok else "a list of thresholds l (tau_l = first layer with k <= l), [] for none"


def _pairs(v):
    if not isinstance(v, list) or not v:
        return 'a list of blocks {"n": ..., "beta": ...}, each a value or a list; one figure per combination'
    for b in v:
        if not isinstance(b, dict) or set(b) != {"n", "beta"}:
            return 'each block needs exactly "n" and "beta" (a value or a list each)'
    return None


def _curve_rows(v):
    ok = (
        isinstance(v, list)
        and v
        and all(x in ("tstar", "onset") for x in v)
        and len(set(v)) == len(v)
    )
    return None if ok else 'a list of "tstar" and "onset", without repeats'


def _level(v):
    ok = isinstance(v, (int, float)) and not isinstance(v, bool) and 0 < v < 1
    return None if ok else "a number strictly between 0 and 1"


ONSET_MEASURES = ("first_passage", "crossing", "G")


def _measures(v):
    ok = (isinstance(v, str) and v in ONSET_MEASURES) or (
        isinstance(v, list)
        and v
        and all(isinstance(x, str) and x in ONSET_MEASURES for x in v)
        and len(set(v)) == len(v)
    )
    return (
        None
        if ok
        else (
            'one of "first_passage", "crossing", "G", or a list of them without repeats (each drawn '
            'with its own color and marker, "onset.styles")'
        )
    )


def _optional_color(v):
    return None if v is None else _color(v)


def _select(v):
    if not isinstance(v, list) or not v:
        return (
            'a list of blocks {"n": ..., "beta": ..., "p": ...}, each a value or a list; the figures are every '
            "combination within each block"
        )
    for b in v:
        if not isinstance(b, dict) or set(b) != {"n", "beta", "p"}:
            return 'each block needs exactly "n", "beta" and "p" (a value or a list each)'
    return None


# ---------------------------------------------------------------------------
# the options
# ---------------------------------------------------------------------------

LOCATIONS = (
    "best",
    "upper right",
    "upper left",
    "lower left",
    "lower right",
    "right",
    "center left",
    "center right",
    "lower center",
    "upper center",
    "center",
)


def _panel_legend(location=None, anchor=None) -> dict:
    """A panel's own legend; null values fall back to the plot's "legend"."""
    return {
        "show": Opt(
            None, "null: the plot's legend.show; true or false for this panel only", _optional_bool
        ),
        "location": Opt(
            location,
            "null: the plot's legend.location; or where this panel's legend goes",
            _optional_location,
        ),
        "anchor": Opt(
            anchor,
            "null, or [x, y]: the legend's `location` point goes there, in the panel's units (0 to 1 "
            "inside it; [-0.12, 1] is just outside its upper left corner)",
            _anchor,
        ),
    }


COMMON = {
    "name": Opt(
        REQUIRED, 'the figures\' folder name; number them in order, such as "01_dcont_heatmap"'
    ),
    "enabled": Opt(
        True,
        "false: the plot stays in the config (checked) but is not drawn, unless named with --only",
        (True, False),
    ),
    "kind": Opt(
        "heatmap",
        '"heatmap": a mean on the (T, p) plane; "condition": one condition (n, beta, p) against T; '
        '"curves": where d_cont peaks (<T*>) and where good codes begin (<T_ex>, or T_1/2), on the '
        'd_cont/n heatmap and against p; "depth": one (n, beta) at a depth T against p',
        ("heatmap", "condition", "curves", "depth"),
    ),
    "title": Opt(True, "true: symbols and values; false: no title; or your own text", _title),
    "style": Opt(
        "screen",
        '"screen": large type for reading on a screen; "prl": Physical Review style at print size '
        "(figures 7 in wide for two columns, 8 pt type, thin lines, ticks inside, compact legends); "
        '"text.size" and "figure.size" still apply when set',
        ("screen", "prl"),
    ),
    "text": {
        "latex": Opt(
            "auto",
            '"auto": typeset every text with LaTeX (labels, ticks, legends, titles) where latex and '
            "dvipng are on the PATH (MiKTeX or TeX Live), and with matplotlib's Computer Modern math "
            "where they are not; true: LaTeX, and an error without it; false: matplotlib's math",
            (True, False, "auto"),
        ),
        "size": Opt(
            None,
            "base font size (points); null: 12 (screen) or 8 (prl). Screen: tick labels 1x, axis and "
            "color bar labels 1.25x, panel titles 1.3x, the figure title 1.5x, legends 0.9x; prl: tick "
            "labels 1x, labels and titles +1 pt, legends -1 pt",
            _optional_positive,
        ),
        "family": Opt("serif", "serif (Computer Modern) or sans-serif", ("serif", "sans-serif")),
    },
    "legend": {
        "show": Opt(True, "draw the legends", (True, False)),
        "location": Opt("best", "where the legends go", LOCATIONS),
        "font_size": Opt(None, "null: 0.9 x text.size; or a size in points", _optional_positive),
        "frame_alpha": Opt(0.85, "opacity of the legend's background", _fraction),
    },
    "figure": {
        "size": Opt(None, "[width, height] in inches; null: the kind's default", _size),
        "dpi": Opt(150, "resolution of png files", _positive),
        "formats": Opt(["png"], "file formats", _formats),
    },
}

HEATMAP = {
    "quantity": Opt(
        REQUIRED,
        "what the color shows: the mean of k/n, of d_cont/n (see after_purification), or of "
        'ell = N_log, the qubits that expose logical information ("ell", or "ell/n"), over '
        "the trajectories still holding a code (ell is undefined at k = 0: blank where no "
        'trajectory holds one; needs "N_log" recorded)',
        ("k/n", "d_cont/n", "ell", "ell/n"),
    ),
    "after_purification": Opt(
        "stop",
        'd_cont/n only. "stop": the mean over the trajectories still holding a code, '
        'blank where none does; "zero": the mean with d_cont = 0 once purified',
        ("stop", "zero"),
    ),
    "per": Opt(
        ["n", "beta"], "one figure per combination of these; the others become panels", _per
    ),
    "x": {
        "var": Opt("T", "the horizontal variable (only T)", ("T",)),
        "scale": Opt("log", "log or linear", ("log", "linear")),
        "range": Opt(
            None,
            'null: every layer; or [low, high], each a number of layers or "<c>n", c times the '
            'panel\'s n ([1, "4n"]: T from 1 to 4n at every size)',
            _t_range,
        ),
        "label": Opt("$T$", "axis label", _label),
    },
    "y": {
        "var": Opt("p", "the vertical variable (only p)", ("p",)),
        "scale": Opt("log", "log or linear", ("log", "linear")),
        "range": Opt(None, "null: every rate; or [low, high]", _range),
        "label": Opt("$p$", "axis label", _label),
    },
    "color": {
        "scale": Opt(
            "symlog",
            "symlog (linear near 0, log above linthresh), linear or log",
            ("symlog", "linear", "log"),
        ),
        "linthresh": Opt(0.01, "where symlog turns from linear to log", _positive),
        "cmap": Opt(
            None,
            "colormap; null: viridis for k/n, inferno for d_cont/n, cividis for ell and ell/n",
            _cmap,
        ),
        "cmap_range": Opt(
            [0, 1],
            "the part of the colormap used, [low, high] ([0.12, 1] leaves out its first 12%)",
            _part,
        ),
        "range": Opt(
            "shared",
            '"shared" (one range for all the figures of this plot, worked out from the data), '
            '"per_figure", or [low, high]',
            _color_range,
        ),
        "label": Opt(
            None,
            "color bar label; null: the quantity's own (<k>/n, <d_cont>/n, <ell>, <ell>/n)",
            _label,
        ),
    },
    "colorbar": Opt(True, "draw the color bar", (True, False)),
    "T_lines": Opt(
        [{"scaling": "log2n", "coefficient": 1}, {"scaling": "n", "coefficient": 1}],
        "vertical lines at these depths ([] for none)",
        _t_lines,
    ),
    "T_line_style": {
        "color": Opt("white", "color of the depth lines", _color),
        "width": Opt(1.3, "line width (points)", _positive),
        "outline": Opt(True, "a thin black outline, so the lines show on any color", (True, False)),
    },
}

CONDITION = {
    "select": Opt(
        REQUIRED,
        'the conditions to draw: a list of blocks {"n": ..., "beta": ..., "p": ...}, each field a '
        "value or a list; every combination within a block is drawn",
        _select,
    ),
    "rows": Opt(
        ["d_cont", "k", "tstar"],
        "the panels, top to bottom: d_cont/n and k/n against T, and P(T*)",
        _rows,
    ),
    "count_in_title": Opt(
        True,
        "the title (when true) also gives the number of circuits drawn from (and of graphs when "
        "a graph holds several)",
        (True, False),
    ),
    "columns": Opt(
        400,
        "layers are pooled into at most this many log-spaced columns (every layer when fewer)",
        _positive,
    ),
    "x": {
        "scale": Opt("log", "the T axis of every panel: log or linear", ("log", "linear")),
        "range": Opt(None, "null: 1 to the horizon; or [low, high] (in layers)", _range),
        "label": Opt("circuit depth $T$", 'axis label (with per_n, say so: "$T/n$")', _label),
        "per_n": Opt(
            False,
            "plot depth per qubit, T/n: every depth axis, line, point and value divided by n",
            (True, False),
        ),
    },
    "overview": {
        "show": Opt(
            True,
            "on the left of the d_cont and k rows, the mean of that quantity on the (T, p) plane for "
            "the condition's (n, beta); the d_cont one follows d_cont.after_purification (with "
            '"stop": the mean over the trajectories still holding a code, blank where none does)',
            (True, False),
        ),
        "p_line": Opt(
            True, "a horizontal line on the overviews at the rate shown on the right", (True, False)
        ),
        "p_line_color": Opt("#00e5ff", "color of that line", _color),
        "y_scale": Opt("log", "the p axis of the overviews: log or linear", ("log", "linear")),
        "d_cont_color_scale": Opt(
            "log",
            'color scale of the d_cont overview: log (with "stop" every defined cell '
            "is at least 1/n), symlog or linear",
            ("log", "symlog", "linear"),
        ),
        "k_color_scale": Opt(
            "symlog",
            "color scale of the k overview: symlog (k = 0 is a value), linear or log",
            ("symlog", "linear", "log"),
        ),
        "linthresh": Opt(0.01, "where symlog turns from linear to log", _positive),
        "range": Opt(
            "shared",
            '"shared" (one range per quantity over all the figures), "per_figure" or [low, high]',
            _color_range,
        ),
        "d_cont_cmap": Opt("inferno", "colormap of the d_cont overview", _cmap),
        "d_cont_cmap_range": Opt([0, 1], "the part of that colormap used, [low, high]", _part),
        "k_cmap": Opt("viridis", "colormap of the k overview", _cmap),
        "k_cmap_range": Opt([0, 1], "the part of that colormap used, [low, high]", _part),
        "d_cont_colorbar_label": Opt(
            None, 'null: <d_cont | k > 0>/n with "stop", <d_cont>/n with "zero"', _label
        ),
        "k_colorbar_label": Opt(None, "null: <k>/n", _label),
        "y_label": Opt("$p$", "label of the p axis", _label),
        "points": Opt(
            True,
            "points on the overviews at the condition's p: (tau_l, p) for the l of markers.tau on both, "
            "and (<T*>, p) on the d_cont overview, each with its value in the legend",
            (True, False),
        ),
        "point_size": Opt(8.0, "size of those points", _positive),
        "legend": _panel_legend(),
    },
    "d_cont": {
        "after_purification": Opt(
            "stop",
            '"stop": a trajectory ends when its code is gone (no zero row; where it '
            'ended is marked); "zero": d_cont = 0 from then on (a zero row)',
            ("stop", "zero"),
        ),
        "normalize": Opt(
            "all",
            '"all": a cell is the fraction of all trajectories; "alive": of those still holding a '
            "code at that layer",
            ("all", "alive"),
        ),
        "terminations": {
            "show": Opt(
                True,
                "mark the cell (last layer, d_cont) where trajectories ended; the marker's area grows "
                "with how many ended there",
                (True, False),
            ),
            "color": Opt("#00e5ff", "marker color", _color),
            "edge": Opt("black", "marker edge color", _color),
            "max_size": Opt(
                60,
                "area (points^2) of the marker for the cell where most trajectories ended",
                _positive,
            ),
        },
        "mean": Opt(
            True,
            'the mean curve +- one standard error (over the trajectories still alive with "stop")',
            (True, False),
        ),
        "mean_color": Opt("#1f6fbf", "color of the mean curve and its error bars or band", _color),
        "mean_width": Opt(
            2.0, "with band or none, the mean is a line: its width (points)", _positive
        ),
        "errors": Opt(
            "bars",
            "how the standard error of the mean is shown: bars (an error bar on every point), "
            "band (a shaded band), both, or none",
            ("bars", "band", "both", "none"),
        ),
        "point_size": Opt(
            3.0,
            "with bars or both, the mean is a point at every layer: its size (0: bars only)",
            _nonnegative,
        ),
        "connect": Opt(False, "with bars or both, join the points with a thin line", (True, False)),
        "connect_width": Opt(0.6, "width of that line (points)", _positive),
        "error_width": Opt(0.8, "line width of the error bars (points)", _positive),
        "error_cap": Opt(0, "width of the error-bar caps (points; 0: no caps)", _nonnegative),
        "band_alpha": Opt(0.25, "opacity of the standard-error band", _fraction),
        "peaks": Opt(True, "each trajectory's peak (T*, d*/n)", (True, False)),
        "peak_color": Opt("#0b2545", "color of the peaks with d* >= 2", _color),
        "peak_one_color": Opt("#a0a8b0", "color of the peaks with d* = 1", _color),
        "peak_size": Opt(10, "area of a peak marker (points^2)", _positive),
        "cmap": Opt("magma_r", "colormap", _cmap),
        "cmap_range": Opt(
            [0, 1],
            "the part of the colormap used, [low, high] ([0.12, 1] leaves out its first 12%)",
            _part,
        ),
        "y_scale": Opt(
            "linear",
            "the d_cont/n axis: linear (every row the same height), log, or symlog (a zero "
            "cell under a rule at 0.5/n, as for k)",
            ("linear", "log", "symlog"),
        ),
        "label": Opt("$d_{\\mathrm{cont}}/n$", "axis label", _label),
        "colorbar_label": Opt("$P(\\cdot\\,|\\,T)$", "color bar label", _label),
        "legend": _panel_legend(location="auto"),
        "terminations_legend": _panel_legend(location="lower right"),
    },
    "k": {
        "mean": Opt(True, "the mean curve +- one standard error", (True, False)),
        "mean_color": Opt("#2a9d55", "color of the mean curve and its error bars or band", _color),
        "mean_width": Opt(
            2.0, "with band or none, the mean is a line: its width (points)", _positive
        ),
        "errors": Opt(
            "band",
            "how the standard error of the mean is shown: bars (an error bar on every point), "
            "band (a shaded band), both, or none",
            ("bars", "band", "both", "none"),
        ),
        "point_size": Opt(
            3.0,
            "with bars or both, the mean is a point at every layer: its size (0: bars only)",
            _nonnegative,
        ),
        "connect": Opt(False, "with bars or both, join the points with a thin line", (True, False)),
        "connect_width": Opt(0.6, "width of that line (points)", _positive),
        "error_width": Opt(0.8, "line width of the error bars (points)", _positive),
        "error_cap": Opt(0, "width of the error-bar caps (points; 0: no caps)", _nonnegative),
        "band_alpha": Opt(0.25, "opacity of the standard-error band", _fraction),
        "k1_line": Opt(True, "a dotted line at k = 1", (True, False)),
        "k1_line_color": Opt("#666666", "color of that line", _color),
        "cmap": Opt("viridis_r", "colormap", _cmap),
        "cmap_range": Opt(
            [0, 1],
            "the part of the colormap used, [low, high] ([0.12, 1] leaves out its first 12%)",
            _part,
        ),
        "y_scale": Opt(
            "symlog",
            "the k/n axis: symlog (log above 0.5/n, the k = 0 cell below a rule at 0.5/n, on "
            "the same axis) or linear",
            ("symlog", "linear"),
        ),
        "label": Opt("$k/n$", "axis label", _label),
        "colorbar_label": Opt("$P(\\cdot\\,|\\,T)$", "color bar label", _label),
        "legend": _panel_legend(),
    },
    "tstar": {
        "select": Opt(
            "peak",
            '"peak": trajectories with d* >= 2; "all": every trajectory with a code',
            ("peak", "all"),
        ),
        "scale": Opt("symlog", "the probability axis: symlog or linear", ("symlog", "linear")),
        "label": Opt("$P(T^*)$", "axis label", _label),
        "observed_color": Opt("#5c7aa6", "color of the bars of observed T*", _color),
        "censored_color": Opt("#333333", "color of the hatching of censored T*", _color),
        "legend": _panel_legend(),
    },
    "markers": {
        "tau": Opt([0, 1], "vertical lines at the median first passages tau_l for these l", _taus),
        "tau_colors": Opt(
            {"0": "black", "1": "#7b2cbf"},
            "colors of the tau_l lines by l (others gray)",
            _tau_colors,
        ),
        "tstar_mean": Opt(
            True,
            "a vertical line at <T*>, the geometric mean of T* (drawn where no T* is censored)",
            (True, False),
        ),
        "tstar_color": Opt("#d62828", "color of that line", _color),
        "tstar_median": Opt(
            True,
            "a vertical line at med T*, the interpolated Kaplan-Meier median of T* (censored "
            "where the trajectory still holds a code at the horizon): the statistic of the "
            "scaling fits",
            (True, False),
        ),
        "tstar_median_color": Opt("#f77f00", "color of that line", _color),
        "argmax_mean": Opt(False, "a star at the peak of the d_cont mean curve", (True, False)),
        "argmax_color": Opt("#e07a1f", "color of the star", _color),
        "values": Opt(
            True, "the legends give the values: tau_l = ..., <T*> = ... (in layers)", (True, False)
        ),
    },
    "T_lines": Opt(
        [{"scaling": "log2n", "coefficient": 1}, {"scaling": "n", "coefficient": 1}],
        "vertical lines at these depths ([] for none)",
        _t_lines,
    ),
    "T_line_style": {
        "color": Opt("teal", "color of the depth lines", _color),
        "width": Opt(1.2, "line width (points)", _positive),
        "outline": Opt(False, "a thin black outline", (True, False)),
    },
}

CURVES = {
    "select": Opt(
        REQUIRED,
        'the (n, beta) to draw: a list of blocks {"n": ..., "beta": ...}, each field a value or a '
        "list; one figure per combination",
        _pairs,
    ),
    "rows": Opt(
        ["tstar", "onset"],
        'the rows, top to bottom: "tstar" (<T*>, where d_cont peaks) and "onset" '
        "(<T_ex>, where d_cont first goes above 1)",
        _curve_rows,
    ),
    "rates": Opt(
        None,
        'null: every rate of (n, beta); or ["low", "high"]: the rates drawn (and the p axis)',
        _rate_range,
    ),
    "title_location": Opt(
        "top",
        '"top": above the panels; "panel": inside the last panel, at its upper right',
        ("top", "panel"),
    ),
    "panel_labels": Opt(
        False, "label the panels (a), (b), ... above their upper left corners", (True, False)
    ),
    "missing_rates": Opt(
        "skip",
        '"skip": draw the rates whose data are complete and leave the others out (`plot` '
        'lists them); "wait": draw nothing until every rate has its data',
        ("skip", "wait"),
    ),
    "x": {
        "scale": Opt("log", "the T axis of the heatmaps: log or linear", ("log", "linear")),
        "range": Opt(None, "null: 1 to the horizon; or [low, high]", _range),
        "label": Opt("circuit depth $T$", "axis label", _label),
    },
    "p_axis": {
        "scale": Opt(
            "log",
            "the p axis (heatmaps: vertical; right panels: horizontal): log or linear",
            ("log", "linear"),
        ),
        "label": Opt("$p$", "axis label", _label),
    },
    "depth_axis": {
        "scale": Opt(
            "log",
            "the depth axis of the right panels (the depths against p): log or linear",
            ("log", "linear"),
        ),
    },
    "heatmap": {
        "cmap": Opt("cmr.ember", "colormap of <d_cont | k > 0>/n", _cmap),
        "cmap_range": Opt([0, 0.88], "the part of the colormap used, [low, high]", _part),
        "color_scale": Opt("log", "log, symlog or linear", ("log", "symlog", "linear")),
        "linthresh": Opt(0.01, "symlog only: the linear range around 0", _positive),
        "range": Opt(
            "shared",
            '"shared" (one range for every figure of this plot), "per_figure", or [low, high]',
            _color_range,
        ),
        "colorbar_label": Opt(None, "null: <d_cont | k>0>/n", _label),
    },
    "tstar": {
        "color": Opt("#00e5ff", "color of the points on the heatmap", _color),
        "right_color": Opt("#0b7285", "color of the points on the right panel", _color),
        "edge": Opt("black", "edge color of the filled points", _color),
        "edge_width": Opt(0.8, "edge width of the points (points)", _nonnegative),
        "point_size": Opt(5.0, "size of the points", _positive),
        "error_width": Opt(1.0, "line width of the error bars (points)", _positive),
        "error_cap": Opt(2.0, "width of the error-bar caps (points; 0: none)", _nonnegative),
        "connect": Opt(False, "join the points with a thin line", (True, False)),
        "connect_width": Opt(0.8, "width of that line (points)", _positive),
        "definitions": Opt(
            True,
            "the legends give each series' definition, and their title defines the depth "
            "(T* or T_ex); false: names only",
            (True, False),
        ),
        "heatmap_definitions": Opt(
            None,
            'null: as "definitions"; false: names only in the heatmap\'s legend (the right '
            "panel's legend keeps the definitions), so it covers less of the heatmap",
            _optional_bool,
        ),
        "axis_label": Opt(None, "null: <T*>", _label),
        "legend": _panel_legend(),
        "right_legend": _panel_legend(),
    },
    "onset": {
        "measure": Opt(
            "first_passage",
            '"first_passage": <T_ex>, the mean over trajectories of the first layer at '
            "which d_cont goes above 1 (the Kaplan-Meier median, open markers, where some "
            'are censored); "crossing": T_q, the first depth at which a fraction "level" '
            'of the codes still alive have d_cont >= threshold; "G": T_q, the first depth '
            "at which G(T) = P(k(T) > 0, d_cont(T) >= threshold), over all the "
            'trajectories, reaches "level" (T_1/2 at level 0.5, as the T_half analysis); '
            "or a list of these, drawn together",
            _measures,
        ),
        "styles": {
            m: {
                "color": Opt(
                    c,
                    f"{m}: color of its points on the heatmap"
                    + (' (null: "onset.color")' if c is None else ""),
                    _optional_color,
                ),
                "right_color": Opt(
                    rc,
                    f"{m}: color of its points on the right panel"
                    + (' (null: "onset.right_color")' if rc is None else ""),
                    _optional_color,
                ),
                "marker": Opt(
                    mk, f"{m}: marker", ("o", "s", "D", "^", "v", "<", ">", "P", "X", "h")
                ),
            }
            for m, c, rc, mk in (
                ("first_passage", None, None, "o"),
                ("crossing", "#f72585", "#b5179e", "D"),
                ("G", "#4cc9f0", "#1d4ed8", "s"),
            )
        },
        "mean": Opt(
            "geometric",
            'first_passage: the center of T_ex at each rate: "geometric" or "arithmetic" mean '
            '(the Kaplan-Meier median where some are censored), or "median": the Kaplan-Meier '
            "median at every rate (one statistic for every rate and size, as for tau_0)",
            ("geometric", "arithmetic", "median"),
        ),
        "level": Opt(
            0.5,
            "crossing: q, the fraction of the trajectories still holding a code that have d_cont >= "
            "threshold at T_q; G: q, the fraction of all the trajectories that hold a code with d_cont "
            ">= threshold at T_q",
            _level,
        ),
        "threshold": Opt(
            2,
            "the d_cont that counts as a good code (2: no qubit whose erasure alone loses "
            "information)",
            _positive,
        ),
        "min_codes": Opt(
            10,
            "no point where fewer trajectories than this reach d_cont >= threshold (first_passage), "
            "still hold a code at T_q (crossing) or hold one with d_cont >= threshold at T_q (G)",
            _positive,
        ),
        "min_first_passage": {
            "show": Opt(
                True,
                "min T_ex: at each rate, the earliest first layer with d_cont >= threshold among the "
                "trajectories (points, no error bars)",
                (True, False),
            ),
            "color": Opt("#ffffff", "color on the heatmap", _color),
            "right_color": Opt("#3c096c", "color on the right panel", _color),
            "marker": Opt("v", "marker", ("v", "^", "<", ">", "s", "D", "o", "P", "X")),
            "size": Opt(5.0, "marker size", _positive),
        },
        "min_rate": {
            "show": Opt(
                True,
                "p_min(T): at each depth, the smallest rate at which some trajectory holding a code has "
                "d_cont >= threshold at that layer (a line; at the lowest rate drawn only a bound)",
                (True, False),
            ),
            "color": Opt("#80ffdb", "color on the heatmap", _color),
            "right_color": Opt("#0f766e", "color on the right panel", _color),
            "width": Opt(1.6, "line width (points)", _positive),
        },
        "color": Opt("#c77dff", "color of the points on the heatmap", _color),
        "right_color": Opt("#7b2cbf", "color of the points on the right panel", _color),
        "edge": Opt("black", "edge color of the filled points", _color),
        "edge_width": Opt(0.8, "edge width of the points (points)", _nonnegative),
        "point_size": Opt(5.0, "size of the points", _positive),
        "error_width": Opt(1.0, "line width of the error bars (points)", _positive),
        "error_cap": Opt(2.0, "width of the error-bar caps (points; 0: none)", _nonnegative),
        "connect": Opt(False, "join the points with a thin line", (True, False)),
        "connect_width": Opt(0.8, "width of that line (points)", _positive),
        "definitions": Opt(
            True,
            "the legends give each series' definition, and their title defines the depth "
            "(T* or T_ex); false: names only",
            (True, False),
        ),
        "heatmap_definitions": Opt(
            None,
            'null: as "definitions"; false: names only in the heatmap\'s legend (the right '
            "panel's legend keeps the definitions), so it covers less of the heatmap",
            _optional_bool,
        ),
        "axis_label": Opt(
            None,
            "null: <T_ex> (first_passage) or T_q (crossing, G); with several measures or the "
            "minima shown, the T axis label",
            _label,
        ),
        "legend": _panel_legend(),
        "right_legend": _panel_legend(),
    },
    "errors": {
        "bootstrap": Opt(
            200, "resamples of the graphs for the error bars (16th to 84th percentiles)", _positive
        ),
        "seed": Opt(0, "seed of the resamples", _nonnegative),
    },
    "T_lines": Opt(
        [{"scaling": "log2n", "coefficient": 1}, {"scaling": "n", "coefficient": 1}],
        "vertical lines on the heatmaps at these depths ([] for none)",
        _t_lines,
    ),
    "T_line_style": {
        "color": Opt("white", "color of the depth lines", _color),
        "width": Opt(1.3, "line width (points)", _positive),
        "outline": Opt(True, "a thin black outline", (True, False)),
    },
}


def _depth_rows(v):
    ok = isinstance(v, list) and v and set(v) <= {"d_cont", "k"} and len(set(v)) == len(v)
    return None if ok else 'a list drawn from ["d_cont", "k"], in the order to draw them'


def _per_octave(v):
    return (
        None if isinstance(v, int) and not isinstance(v, bool) and v >= 1 else "a whole number >= 1"
    )


def _range_from(v):
    ok = v is None or (
        isinstance(v, dict)
        and set(v) <= {"d_cont", "k"}
        and all(isinstance(x, str) for x in v.values())
    )
    return (
        None
        if ok
        else 'null, or {"d_cont": "<heatmap plot name>", "k": "<heatmap plot name>"} (either or both)'
    )


def _deltas(v):
    ok = isinstance(v, list) and all(
        isinstance(x, (int, float)) and not isinstance(x, bool) and 0 < x <= 1 for x in v
    )
    return (
        None
        if ok and len(set(v)) == len(v)
        else "a list of distinct numbers in (0, 1] ([] for none)"
    )


def _colors(v):
    ok = isinstance(v, list) and v and all(_is_color(c) for c in v)
    return None if ok else "a non-empty list of matplotlib colors"


def _shapes(v):
    ok = isinstance(v, list) and v and all(_is_marker(m) for m in v)
    return None if ok else 'a non-empty list of matplotlib marker shapes, such as ["v", "D", "o"]'


def _subset(group: Any, drop: tuple, **changes) -> dict:
    """A copy of an option group without the keys `drop`, with `changes` replacing or adding options."""
    return {**{k: v for k, v in group.items() if k not in drop}, **changes}


_ERROR_POINTS = {
    "errors": Opt(
        "bars",
        "how the standard error of the mean is shown: bars (an error bar on every point), band (a "
        "shaded band), both, or none",
        ("bars", "band", "both", "none"),
    ),
    "point_size": Opt(
        3.0,
        "with bars or both, the mean is a point at every rate: its size (0: bars only)",
        _nonnegative,
    ),
    "colorbar_label": Opt("$P(\\cdot\\,|\\,p,T)$", "color bar label", _label),
    "legend": _panel_legend(),
}

DEPTH = {
    "select": Opt(
        REQUIRED,
        'the (n, beta) to draw: a list of blocks {"n": ..., "beta": ...}, each field a value or a '
        "list; one figure per combination and depth",
        _pairs,
    ),
    "depths": {
        "from": Opt(0.015625, "the smallest depth drawn, as T/n (here 1/64)", _positive),
        "to": Opt(None, "the largest depth drawn, as T/n; null: the horizon", _optional_positive),
        "per_octave": Opt(
            4,
            "depths per doubling: T/n = from * 2^(m / per_octave), each rounded to the nearest layer "
            "(a layer two depths round to is drawn once)",
            _per_octave,
        ),
    },
    "rows": Opt(
        ["d_cont", "k"],
        "the panels, top to bottom: d_cont/n and k/n against p at the depth",
        _depth_rows,
    ),
    "count_in_title": Opt(
        True,
        "the title (when true) also gives the number of circuits per rate (and of graphs when "
        "a graph holds several)",
        (True, False),
    ),
    "x": {
        "scale": Opt(
            "linear", "the p axis of the panels on the right: linear or log", ("linear", "log")
        ),
        "range": Opt(None, "null: every rate of (n, beta); or [low, high] (in p)", _range),
        "label": Opt("measurement rate $p$", "axis label", _label),
    },
    "T": {
        "scale": Opt("log", "the T axis of the overviews: log or linear", ("log", "linear")),
        "per_n": Opt(
            False,
            "depth per qubit, T/n: the overviews' T axis, the line at T and the title",
            (True, False),
        ),
        "label": Opt(
            "circuit depth $T$",
            'label of the overviews\' T axis (with per_n, say so: "$T/n$")',
            _label,
        ),
    },
    "overview": _subset(
        CONDITION["overview"],
        ("p_line", "p_line_color", "points", "point_size"),
        show=Opt(
            True,
            "on the left of each row, the mean of that quantity on the (T, p) plane for the (n, beta); the "
            "d_cont one follows d_cont.after_purification, as in the condition figure",
            (True, False),
        ),
        T_line=Opt(
            True, "a vertical line on the overviews at the depth shown on the right", (True, False)
        ),
        T_line_color=Opt("#00e5ff", "color of that line", _color),
        range_from=Opt(
            None,
            'null; or {"d_cont": "<plot name>", "k": "<plot name>"}: the overviews take the color range '
            "a heatmap plot of the same quantity stored (resolved/plots/<name>.json), so they match it "
            "and every other figure drawn that way; it replaces overview.range for that quantity",
            _range_from,
        ),
    ),
    "d_cont": _subset(
        CONDITION["d_cont"],
        (
            "terminations",
            "peaks",
            "peak_color",
            "peak_one_color",
            "peak_size",
            "terminations_legend",
        ),
        normalize=Opt(
            "all",
            '"all": a cell is the fraction of all the rate\'s trajectories; "alive": of those still '
            "holding a code at T",
            ("all", "alive"),
        ),
        mean=Opt(
            True,
            "the mean at every rate +- one standard error (over the trajectories holding a code at T with "
            '"stop")',
            (True, False),
        ),
        **_ERROR_POINTS,
    ),
    "k": _subset(
        CONDITION["k"],
        (),
        mean=Opt(True, "the mean at every rate +- one standard error", (True, False)),
        **_ERROR_POINTS,
    ),
    "markers": {
        "deltas": Opt(
            [],
            "p_T^delta at the depth (see markers.observable), for each delta: a point at (T, p_T^delta) on "
            "the overviews with its 95% interval, and a dashed line on the right with the interval shaded; "
            "read at the first rate that passes, linear with the rate below it ([] for none)",
            _deltas,
        ),
        "observable": Opt(
            "fraction",
            '"fraction": the median over circuits of min{p : 2 d_cont / n >= delta} (d_cont = 0 '
            'once purified); "probability": min{p : P(k > 0, d_cont >= 2) >= delta}',
            ("fraction", "probability"),
        ),
        "colors": Opt(
            ["#4361ee", "#f72585", "#ffd60a"],
            "their colors, in the order of deltas (reused when fewer)",
            _colors,
        ),
        "shapes": Opt(
            ["v", "D", "o"], "their marker shapes on the overviews, in the same order", _shapes
        ),
        "replicates": Opt(200, "resamples of the graphs for the 95% intervals", _per_octave),
        "values": Opt(True, "the legends give each value with its 95% interval", (True, False)),
    },
    "T_lines": Opt(
        [],
        "vertical lines on the overviews at these depths, besides the one at T ([] for none)",
        _t_lines,
    ),
    "T_line_style": CONDITION["T_line_style"],
}

KINDS = {"heatmap": HEATMAP, "condition": CONDITION, "curves": CURVES, "depth": DEPTH}


# ---------------------------------------------------------------------------
# defaults and checks
# ---------------------------------------------------------------------------


def check(entry, where: str, errors: list) -> dict:
    """A plot entry with every default filled in (errors appended for every bad key or value)."""
    if not isinstance(entry, dict):
        errors.append(f"{where} must be an object")
        return {}
    kind = entry.get("kind", "heatmap")
    if kind not in KINDS:
        errors.append(
            f'{where} "kind" must be one of {json.dumps(list(KINDS))} (got {json.dumps(kind)})'
        )
        kind = "heatmap"
    return _check(entry, COMMON | KINDS[kind], where, errors)


# ---------------------------------------------------------------------------
# documentation
# ---------------------------------------------------------------------------


def _blocks() -> list[tuple[str, dict]]:
    return [
        ("Every plot", COMMON),
        ('`"kind": "heatmap"`', HEATMAP),
        ('`"kind": "condition"`', CONDITION),
        ('`"kind": "curves"`', CURVES),
        ('`"kind": "depth"`', DEPTH),
    ]


def markdown() -> str:
    """The option tables of the documentation."""
    return options.markdown(_blocks())


def text(kind: str | None = None) -> str:
    """The options as plain text, for `sparsegf2 study options [kind]`."""
    blocks = [("every plot", COMMON)] + [
        (f'kind "{k}"', s) for k, s in KINDS.items() if kind in (None, k)
    ]
    return options.text(blocks)
