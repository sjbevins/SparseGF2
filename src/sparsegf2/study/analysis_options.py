"""The single source of the analysis options: each entry of the config's "analyses" list, its defaults, what every key
means and what it accepts. The checks, `sparsegf2 study options onset` and the analysis tables of the documentation all
come from here. Every option has a default; an analysis entry needs
only "name" (and "beta" when the config has several betas).

Kinds:
    onset   the onset of good codes, T_ex = min{t : d_cont(t) >= 2, k(t) > 0}, at one beta and every size: its
            Kaplan-Meier median and distribution per (n, p), the crossings of consecutive sizes, the collapse
            F_n(T) = g((T - T_c) n^mu) at each rate, the protocol's fit in p, and Pi_1 (onset_fss.py; the plan is
            the study's plan)
"""

from __future__ import annotations

from fractions import Fraction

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


def _rate(v):
    try:
        ok = isinstance(v, str) and Fraction(v) > 0
    except (ValueError, ZeroDivisionError):
        ok = False
    return ok


def _optional_rate(v):
    return None if v is None or _rate(v) else 'null or a rate as a decimal string, such as "0.02"'


def _optional_rates(v):
    ok = v is None or (isinstance(v, list) and v and all(_rate(x) for x in v))
    return None if ok else 'null or a list of rates as decimal strings, such as ["0.01", "0.02"]'


def _windows(v):
    ok = v is None or (
        isinstance(v, list) and v and all(_rate_range(w) is None and w is not None for w in v)
    )
    return (
        None
        if ok
        else 'null (every rate analyzed) or a list of ["low", "high"] windows of decimal strings'
    )


def _optional_window(v):
    return _rate_range(v)


def _optional_sizes(v):
    ok = v is None or (
        isinstance(v, list) and v and all(isinstance(x, int) and not isinstance(x, bool) for x in v)
    )
    return None if ok else "null (every size) or a list of sizes"


def _optional_beta(v):
    return (
        None
        if v is None or isinstance(v, str)
        else 'null (the config\'s only beta) or a beta key, such as "1"'
    )


def _fraction_range(v):
    ok = (
        isinstance(v, list)
        and len(v) == 2
        and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)
        and 0 <= v[0] < v[1] <= 1
    )
    return None if ok else "[low, high] with 0 <= low < high <= 1"


def _observables(v):
    ok = (
        isinstance(v, list)
        and v
        and len(set(v)) == len(v)
        and all(x in ("median", "q25", "q75", "min") for x in v)
    )
    return (
        None
        if ok
        else 'a list drawn from "median", "q25", "q75", "min" (the first is the main fit)'
    )


def _size_vars(v):
    ok = isinstance(v, list) and v and len(set(v)) == len(v) and all(x in ("n", "log") for x in v)
    return None if ok else 'a list drawn from "n" and "log"'


def _z_modes(v):
    ok = (
        isinstance(v, list)
        and v
        and len(set(v)) == len(v)
        and all(x in ("free", "zero") for x in v)
    )
    return None if ok else 'a list drawn from "free" and "zero"'


def _halfwidths(v):
    ok = isinstance(v, list) and all(
        isinstance(x, (int, float)) and not isinstance(x, bool) and x > 0 for x in v
    )
    return None if ok else "a list of positive numbers"


def _refits():
    return Opt(100, "bootstrap refits for the intervals (their 2.5 to 97.5 percentiles)", _positive)


COMMON = {
    "name": Opt(
        REQUIRED, 'the output folder, <data>/analysis/<name>; number them, such as "01_onset"'
    ),
    "enabled": Opt(
        True,
        "false: the analysis stays in the config (checked) but is not run, unless named with --only",
        (True, False),
    ),
    "kind": Opt(
        "onset",
        '"onset": the onset of good codes (the first depth with d_cont >= 2, T_ex) and its scaling '
        'with n; "T_half": T_1/2, where P(k > 0 and d_cont >= 2) reaches 1/2, its scaling with n and '
        'the collapse of that probability in depth; "G_long": that probability to the horizon and '
        "its late level.",
        ("onset", "T_half", "G_long"),
    ),
}

ONSET = {
    "beta": Opt(
        None, 'the beta analyzed, a key of "betas"; null: the config\'s only beta', _optional_beta
    ),
    "sizes": Opt(None, "null: every size of the config; or a list of them", _optional_sizes),
    "rates": Opt(None, 'null: every rate; or ["low", "high"]: the rates analyzed', _rate_range),
    "missing_rates": Opt(
        "wait",
        '"wait": nothing until every analyzed condition has its data; "skip": analyze the '
        "rates whose data are complete at every size",
        ("wait", "skip"),
    ),
    "min_reached": Opt(
        30,
        "a rate is drawn and fitted at a size only when at least this many trajectories reach "
        "d_cont >= 2 there",
        _positive,
    ),
    "bootstrap": Opt(
        200,
        "resamples of the trajectories per (n, p) for the error bars (16th to 84th percentiles)",
        _positive,
    ),
    "seed": Opt(7, "seed of the resamples (every resample is reproducible)", _nonnegative),
    "report": Opt(
        False,
        "also write report.tex with every table and figure and compile it to report.pdf (pdflatex); "
        "off: README.md is the index of the figures and tables",
        (True, False),
    ),
    "depth_fit": {
        "show": Opt(
            False,
            "also fit F_n(T) = P(T_ex <= T) = g((T - T_c) n^mu) at each rate: a transition in depth "
            "at a fixed rate (off: the scaling is done on T_ex itself, in rate_fit)",
            (True, False),
        ),
        "rates": Opt(None, "null: every rate analyzed; or a list of rates", _optional_rates),
        "F_range": Opt([0.1, 0.9], "the part of F_n fitted, [low, high]", _fraction_range),
        "max_points": Opt(
            60,
            "at most this many depths per size in a fit (evenly spaced; F at nearby depths comes "
            "from the same trajectories)",
            _positive,
        ),
        "refits": _refits(),
    },
    "rate_fit": {
        "show": Opt(
            True,
            "fit O = n^z g((p - p_c) n^(1/nu)) for T_ex (the protocol's fit of tau_0, z in closed "
            "form), with its loss landscape and systematics",
            (True, False),
        ),
        "observables": Opt(
            ["median"],
            'which statistics of T_ex, each fitted on its own: "median", "q25", "q75" (the '
            'Kaplan-Meier quartiles) and "min" (the earliest); the first is the main fit',
            _observables,
        ),
        "grid": Opt(
            121,
            "the loss landscape: grid points in p_c (over the rates fitted) and in nu (log-spaced, 0.4 to "
            "12)",
            _positive,
        ),
        "windows": Opt(
            None, 'null: one window, every rate analyzed; or a list of ["low", "high"]', _windows
        ),
        "refits": _refits(),
    },
    "versions": {
        "show": Opt(
            True,
            "Q1, a transition at p_c: the collapse of med T_ex in several versions (below), the joint "
            "fit of median and quartiles, and the crossings of every statistic with their drift",
            (True, False),
        ),
        "sizes": Opt(
            ["n", "log"],
            'the size variable s(n) in (p - p_c) s(n)^(1/nu) and s(n)^z: "n" (a power law) '
            'and/or "log" (ln n: a slow, logarithmic transition)',
            _size_vars,
        ),
        "z_modes": Opt(
            ["free", "zero"],
            '"free": med T_ex scales as s(n)^z; "zero": z = 0, a crossing',
            _z_modes,
        ),
        "halfwidths": Opt(
            [0.0075, 0.01, 0.015],
            "windows of rates within these distances of the mean crossing of "
            "med T_ex (each fitted with s(n) = n)",
            _halfwidths,
        ),
        "corrections": Opt(
            True, "also fit with n^-omega (c0 + c1 x) added to ln O, omega profiled", (True, False)
        ),
        "omegas": Opt([0.5, 1, 1.5, 2, 3], "the omegas profiled", _halfwidths),
        "joint": Opt(
            True,
            "also fit median, q25 and q75 together (shared p_c and nu, each its own z)",
            (True, False),
        ),
        "grid": Opt(61, "grid points in p_c and nu for each version", _positive),
        "refits": Opt(50, "bootstrap refits for each version's intervals", _positive),
    },
    "front": {
        "show": Opt(
            True,
            "Q2, a coding front T_c: at each rate, T(n) = T_inf + A n^-omega against a + b ln n and "
            "A n^z (AIC, and the prediction of the largest size from the others); one T_c shared by "
            "the rates of each window; the width exponent",
            (True, False),
        ),
        "rates": Opt(
            None,
            "without windows, the rates of the joint fit; null: those below the mean crossing of med "
            "T_ex",
            _optional_rates,
        ),
        "windows": Opt(
            None,
            'null: one joint fit (over "rates"); or a list of ["low", "high"] windows of rates, each '
            "with its own joint fit and verdict (where one T_c holds)",
            _windows,
        ),
        "observables": Opt(
            ["median", "q25", "q75"], "the statistics of T_ex extrapolated", _observables
        ),
        "refits": Opt(100, "bootstrap refits for the intervals", _positive),
    },
    "never_fit": {
        "show": Opt(
            True,
            "fit Pi_1 = P(purified before d_cont >= 2) = g((p - p_m) n^(1/nu)) where it changes",
            (True, False),
        ),
        "window": Opt(
            None,
            "null: the rates where 0.05 <= Pi_1 <= 0.95 at some size (no fit with fewer than 4); or "
            '["low", "high"]',
            _optional_window,
        ),
        "refits": _refits(),
    },
    "figures": {
        "distribution_rates": Opt(
            None,
            "null: four rates spread over those analyzed; or a list (at most 4)",
            _optional_rates,
        ),
        "collapse_rate": Opt(
            None,
            "with depth_fit: the rate whose F_n(T) collapse is drawn; null: the fitted rate "
            "nearest the mean crossing of med T_ex",
            _optional_rate,
        ),
        "width_rates": Opt(
            None, "null: up to six rates spread over those analyzed; or a list", _optional_rates
        ),
        "p_scale": Opt(
            "linear",
            'the p axis of the figures of fitted quantities against p: "linear" or "log" (for a '
            "span of rates over decades)",
            ("linear", "log"),
        ),
        "formats": Opt(["pdf", "png"], "file formats", _formats),
        "dpi": Opt(300, "resolution of png files", _positive),
    },
}


def _optional_depth(v):
    ok = v is None or (isinstance(v, int) and not isinstance(v, bool) and v >= 1)
    return None if ok else "null (the smallest depth of the analyzed sizes) or a positive integer"


SELECT = {
    k: ONSET[k] for k in ("beta", "sizes", "rates", "missing_rates")
}  # which conditions, as for "onset"

T_HALF = SELECT | {
    "depth": Opt(
        None,
        "the depth read: null, the smallest depth of the analyzed sizes; or a depth every analyzed "
        "condition is stored to",
        _optional_depth,
    ),
    "bootstrap": Opt(
        200, "resamples of the trajectories per (n, p) for the errors of G and T_q", _positive
    ),
    "refits": Opt(
        100, "refits of the collapse and front fits to bootstrap draws (their intervals)", _positive
    ),
    "windows": Opt(
        None,
        'null: none; or a list of ["low", "high"] windows of rates, each tested for one T_c shared by '
        "its rates against a T_inf per rate",
        _windows,
    ),
}

G_LONG = SELECT | {
    "depth": Opt(
        None, "the horizon read: null, the smallest depth of the analyzed sizes", _optional_depth
    ),
    "bootstrap": Opt(200, "resamples of the trajectories per (n, p) for the errors", _positive),
}

KINDS = {"onset": ONSET, "T_half": T_HALF, "G_long": G_LONG}


# The graph analyses ("graph_analyses"): properties of the graph ensemble at each (n, beta), no rate and no depth.


def _optional_betas(v):
    ok = v is None or (
        isinstance(v, list) and v and all(isinstance(x, str) for x in v) and len(set(v)) == len(v)
    )
    return (
        None if ok else 'null (every beta of the config) or a list of beta keys, such as ["0", "1"]'
    )


def _optional_count(v):
    ok = v is None or (isinstance(v, int) and not isinstance(v, bool) and v >= 2)
    return None if ok else "null (the config's graphs per (n, beta)) or an integer >= 2"


def _widths(v):
    ok = (
        isinstance(v, list)
        and v
        and all(isinstance(x, (int, float)) and not isinstance(x, bool) and x > 0 for x in v)
        and len(set(v)) == len(v)
    )
    return None if ok else "a non-empty list of distinct positive numbers"


def _workers(v):
    return None if isinstance(v, int) and not isinstance(v, bool) and v >= 1 else "an integer >= 1"


GRAPH_COMMON = {
    "name": Opt(
        REQUIRED,
        'the output folder, <data>/analysis/<name> (the names of "analyses" and "graph_analyses" '
        'share these folders); number them, such as "20_laplacian"',
    ),
    "enabled": Opt(
        True,
        "false: the analysis stays in the config (checked) but is not run, unless named with --only",
        (True, False),
    ),
    "kind": Opt(
        "laplacian_spectrum",
        '"laplacian_spectrum": the eigenvalues of L = D - A of every graph of each '
        "(n, beta), saved, and their ensemble means: the histogram of the eigenvalues "
        'and the mean of the i-th smallest; "graph_measures": per graph lambda_2, the mean path '
        "length, the transitivity, the attempted rewires and the shortcuts (graph_measures.py)",
        ("laplacian_spectrum", "graph_measures"),
    ),
}

LAPLACIAN = {
    "sizes": Opt(None, "null: every size of the config; or a list of them", _optional_sizes),
    "betas": Opt(
        None,
        'null: every beta of the config; or a list of beta keys (as in the folder names: "0", "1", '
        '"t1-49")',
        _optional_betas,
    ),
    "graphs": Opt(
        None,
        'null: the config\'s graphs per (n, beta) ("sampling"); or the first this many',
        _optional_count,
    ),
    "bin_widths": Opt(
        [0.05, 0.1, 0.25, 0.5],
        "the histogram bin widths in lambda (bins centered at multiples of the "
        "width); every one is computed and stored",
        _widths,
    ),
    "optimal_bin_width": Opt(
        True,
        "also the histogram of the nonzero eigenvalues at the optimal width of each (n, "
        "beta): the width of optimal_grid that minimizes the leave-one-graph-out "
        "cross-validation estimate of the integrated squared error of their density",
        (True, False),
    ),
    "optimal_grid": Opt(
        [
            0.01,
            0.0125,
            0.015,
            0.02,
            0.025,
            0.03,
            0.04,
            0.05,
            0.06,
            0.08,
            0.1,
            0.125,
            0.15,
            0.2,
            0.25,
            0.3,
            0.4,
            0.5,
            0.6,
            0.8,
            1.0,
        ],
        "the bin widths searched for the optimal one",
        _widths,
    ),
    "workers": Opt(
        4, "processes computing the spectra (one BLAS thread each, below-normal priority)", _workers
    ),
    "figures": {
        "show": Opt(
            True,
            "draw the histogram, <lambda_i> against i and the density at the optimal widths, one "
            "figure each per beta, every size",
            (True, False),
        ),
        "bin_width": Opt(0.1, "the bin width drawn (one of bin_widths)", _positive),
        "formats": Opt(["png"], "file formats", _formats),
        "dpi": Opt(200, "resolution of png files", _positive),
    },
}


def _measures(v):
    ok = (
        isinstance(v, list)
        and v
        and all(x in ("lambda_2", "path", "transitivity", "attempts", "shortcuts") for x in v)
        and len(set(v)) == len(v)
    )
    return (
        None
        if ok
        else 'a non-empty list of distinct names from ["lambda_2", "path", "transitivity", '
        '"attempts", "shortcuts"]'
    )


def _optional_int(v):
    ok = v is None or (isinstance(v, int) and not isinstance(v, bool) and v >= 0)
    return None if ok else "null or an integer >= 0"


def _count_at_least_one(v):
    return None if isinstance(v, int) and not isinstance(v, bool) and v >= 1 else "an integer >= 1"


GRAPH_MEASURES = {
    "sizes": LAPLACIAN["sizes"],
    "betas": LAPLACIAN["betas"],
    "graphs": LAPLACIAN["graphs"],
    "measures": Opt(
        ["lambda_2", "path", "transitivity", "attempts", "shortcuts"],
        "what to measure per graph: lambda_2 (second-smallest Laplacian eigenvalue), path (mean "
        "shortest-path length, with connected), transitivity (3 triangles / connected triples), "
        "attempts (attempted rewires of the draw), shortcuts (edges of ring distance above 2)",
        _measures,
    ),
    "graphs_seed": Opt(
        None,
        "null: the circuits' own graphs (those the survey draws and caches); an integer: graphs "
        "drawn with the config's graph law and this master seed, which no circuit of the study uses",
        _optional_int,
    ),
    "seed": Opt(
        0,
        "master seed of the random sources of the mean path length above all_pairs_max vertices "
        "(the generator is seeded with (SWPS, seed, n, graph, the beta's key words))",
        _optional_int,
    ),
    "dense_max": Opt(
        512,
        "lambda_2 by dense diagonalization up to this many vertices; above, Lanczos (needs scipy)",
        _count_at_least_one,
    ),
    "all_pairs_max": Opt(
        2048,
        "the mean path length from every vertex up to this many vertices; above, from path_sources sources",
        _count_at_least_one,
    ),
    "path_sources": Opt(
        512, "random sources of the mean path length above all_pairs_max", _count_at_least_one
    ),
    "shift_invert_max": Opt(
        4000,
        "lambda_2 above dense_max: shift-invert Lanczos for graphs with at most this many attempted "
        "rewires (the factorization stays sparse), else Lanczos on c I - L",
        _count_at_least_one,
    ),
}

GRAPH_KINDS = {"laplacian_spectrum": LAPLACIAN, "graph_measures": GRAPH_MEASURES}


def check_graph(entry, where: str, errors: list) -> dict:
    """A "graph_analyses" entry with every default filled in (errors appended for every bad key or value)."""
    if not isinstance(entry, dict):
        errors.append(f"{where} must be an object")
        return {}
    kind = entry.get("kind", "laplacian_spectrum")
    if kind not in GRAPH_KINDS:
        errors.append(f'{where} "kind" must be one of {list(GRAPH_KINDS)} (got {kind!r})')
        kind = "laplacian_spectrum"
    return _check(entry, GRAPH_COMMON | GRAPH_KINDS[kind], where, errors)


def check(entry, where: str, errors: list) -> dict:
    """An analysis entry with every default filled in (errors appended for every bad key or value)."""
    if not isinstance(entry, dict):
        errors.append(f"{where} must be an object")
        return {}
    kind = entry.get("kind", "onset")
    if kind not in KINDS:
        errors.append(f'{where} "kind" must be one of {list(KINDS)} (got {kind!r})')
        kind = "onset"
    return _check(entry, COMMON | KINDS[kind], where, errors)


def markdown() -> str:
    """The analysis option tables of the documentation."""
    return options.markdown(
        [
            ("Every analysis", COMMON),
            ('`"kind": "onset"`', ONSET),
            ('`"kind": "T_half"`', T_HALF),
            ('`"kind": "G_long"`', G_LONG),
            ('Every graph analysis (`"graph_analyses"`)', GRAPH_COMMON),
            ('`"graph_analyses"`, `"kind": "laplacian_spectrum"`', LAPLACIAN),
            ('`"graph_analyses"`, `"kind": "graph_measures"`', GRAPH_MEASURES),
        ]
    )


def text(kind: str | None = None) -> str:
    """The options as plain text, for `sparsegf2 study options onset`."""
    blocks: list[tuple[str, dict]] = []
    if kind is None or kind in KINDS:
        blocks += [("every analysis", COMMON)] + [
            (f'analysis kind "{k}"', s) for k, s in KINDS.items() if kind in (None, k)
        ]
    if kind is None or kind in GRAPH_KINDS:
        blocks += [('every graph analysis ("graph_analyses")', GRAPH_COMMON)] + [
            (f'graph analysis kind "{k}"', s) for k, s in GRAPH_KINDS.items() if kind in (None, k)
        ]
    return options.text(blocks)
