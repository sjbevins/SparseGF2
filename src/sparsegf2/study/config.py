"""The survey's config file: its keys, their defaults, validation, and the values that follow from it directly.

docs/STUDIES.md documents every key. Use:

    from sparsegf2.study.config import load, ConfigError
    cfg = load("config.json")   # every default filled in, or ConfigError listing every problem

A problem names the key and what to change; a misspelled key gets the closest valid name. Values that need data
files or longer calculations (rates from windows or bands, mixture quotas, effective sample sizes) are worked out by
`plan` and stored under the data folder; this module only checks that their settings are well formed.
"""

from __future__ import annotations

import copy
import difflib
import json
import math
import re
from fractions import Fraction
from pathlib import Path
from typing import Any

from sparsegf2.study import extras as extras_mod

DEPTH_SCALINGS = ("const", "log2n", "sqrtn", "n", "n2")
RECORDABLE = {
    "k": "the first passages of k = S(R): k(t) at every layer, exactly",
    "d_cont": 'the contiguous distance at every layer, as change points; {"name": "d_cont", "cap": c} '
    "records min(d_cont, c), which tells d_cont >= q for every q <= c (cap 2: d_cont >= 2) at a "
    "fraction of the cost at large n",
    "N_log": "N_log = #{i : I(i:R) > 0}, the number of qubits that carry a weight-one logical operator, at "
    "every layer, as change points (0 where k = 0); d_cont >= 2 exactly where k > 0 and N_log = 0",
    "site_information": '{"name": "site_information", "depths": [...]}: I(i:R) of every qubit i (0, 1 '
    "or 2 bits; 2 at a qubit still paired with its reference) at the listed depths: a "
    'list, or per size {"<n>": [...], "default": [...]}',
    "first_touch": "the first layer in which each qubit took part in a gate or a measurement (-1: not by "
    "the row's last layer): N_bare(t), the qubits untouched by layer t, and tau_bare exactly",
    "at_depths": '{"name": "at_depths", "depths": [...], "observables": ["d_cont", "N_log"], "cap": c}: '
    "d_cont (optionally capped) and N_log at the listed depths only, instead of at every layer; 0 "
    "where k = 0 (the zero-extension convention d0-zero-after-purification/1; the older sim_rd.py "
    "stored NaN there); k at those depths is read from the first passages",
    "erasure": '{"name": "erasure", "depths": [...], "max_size": w, "orderings": M, "logical_sites": '
    'false, "snapshots": false}: at the listed depths the exact number of uncorrectable m-qubit '
    "regions for m = 1..w, and the histogram of the first-failure sizes over M random orderings with "
    "its prefix levels (10, 100, ... orderings); N_log and the tableau of the joint state as options",
    "prefix_information": '{"name": "prefix_information", "depths": [...]}: I(A:R) of the first a '
    "qubits in the label order, a = 0..n, at the listed depths (two passes, the label order and its "
    "reverse; k must agree), -1 where k = 0",
}
QUANTITIES: dict[str, tuple[str, ...]] = {
    "k/n": ("k",),
    "d_cont/n": ("d_cont",),
    "ell": ("N_log",),
    "ell/n": ("N_log",),
}  # what each needs recorded
SCHEDULES = ("random_edges", "matching", "all_edges")
GATES = ("n/2", "n", "2n")
FORMATS = ("png", "pdf", "svg")
TOKEN = re.compile(r"^(0|1|0?\.\d+|1\.0+)$")  # a decimal string in [0, 1]
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
THETA_KEY = re.compile(r"^t\d+-\d+$")  # a theta-grid point: t = num/den

DEFAULTS: dict[str, Any] = {
    "location": {},  # data: runs/<study>; figures: <data>/figures
    "graphs": {"law": "ws-range2-vertex-major/2", "k": 4},
    "sampling": {"mode": "direct", "graphs_per_beta": 1000},
    "depth": {"scaling": "n", "coefficient": 32},
    "circuit": {
        "picture": "purification",
        "schedule": "random_edges",
        "gates_per_layer": "n/2",
        "periodic": True,
        "random_orientation": False,
        "circuits_per_graph": 1,
        "stop_at_purification": True,
        "stop_at_distance": None,
    },
    "record": ["k"],
    "seeds": {
        "graph": 2026102017,
        "circuit": 2026102029,
        "measurement": 2026102039,
    },  # the defaults of the ws-bank: studies with them share graphs and trajectories
    "run": {"threads": "auto", "chunk": 512},
    "plots": [],
    "analyses": [],
    "graph_analyses": [],
    "same_circuits_as": None,  # the data folder of a study whose circuits these are (checked by plan and verify)
}
SAMPLING_DEFAULTS: dict[str, dict[str, Any]] = {
    "direct": {"graphs_per_beta": 1000},
    "mixture": {
        "allocation": {"ess_target": 1000},
        "anchor_graphs": {"share": 0.2},
        "coverage_tolerance": "1e-6",
        "ess_check_points": 5001,
    },
}
COVERAGE_DEFAULTS: dict[str, Any] = {
    "half_width": "0.05",
    "step": "0.005",
    "fss_betas": ["0", "0.01", "0.03", "0.10", "0.30", "0.60", "1"],
    "common_rates": "union",
    "beta_range": ["0", "1"],
}
COVERAGE_KEYS = {"bands", "crossover", "targets", "table", "explicit", *COVERAGE_DEFAULTS}
DEFAULT_CMAP = {"k/n": "viridis", "d_cont/n": "inferno", "ell": "cividis", "ell/n": "cividis"}


class ConfigError(ValueError):
    """Every problem found in a config, one per line; .problems lists them (for `sparsegf2 study check --json`)."""

    def __init__(self, message: str, problems: list | None = None):
        super().__init__(message)
        self.problems = list(problems) if problems is not None else [message]


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------


def load(path) -> dict:
    """The config at path with every default filled in; raises ConfigError listing every problem. Relative paths in
    it resolve against its folder (cfg["_dir"])."""
    path = Path(path).resolve()
    try:
        raw = json.loads(
            path.read_text(encoding="utf-8-sig")
        )  # -sig: a byte-order mark an editor wrote is no error
    except json.JSONDecodeError as e:
        raise ConfigError(
            f"{path}: not valid JSON (line {e.lineno}, column {e.colno}: {e.msg})"
        ) from None
    return check(raw, source=str(path), base=path.parent)


def check(raw: dict, source: str = "config", base=None) -> dict:
    """Validate a config dict and return it with every default filled in; base: the folder its relative paths resolve
    against (default: the current folder)."""
    base = Path(base).resolve() if base is not None else Path.cwd()
    errors: list[str] = []
    if not isinstance(raw, dict):
        raise ConfigError(f"{source}: the top level must be a JSON object")
    top = {
        "study",
        "location",
        "graphs",
        "betas",
        "sampling",
        "sizes",
        "rates",
        "depth",
        "circuit",
        "record",
        "seeds",
        "run",
        "plots",
        "analyses",
        "graph_analyses",
        "same_circuits_as",
    }
    _unknown(raw, top, "", errors)
    cfg = _merge(copy.deepcopy(DEFAULTS), raw)
    if "depth" in raw and not (isinstance(raw["depth"], dict) and "table" not in raw["depth"]):
        cfg["depth"] = copy.deepcopy(
            raw["depth"]
        )  # a number of layers or a table replaces the default scaling
    for key in ("study", "betas", "sizes", "rates"):
        if key not in raw:
            errors.append(f'"{key}" is required (see docs/STUDIES.md)')
    if isinstance(cfg.get("study"), str):
        if not NAME.match(cfg["study"]):
            errors.append('"study" must be a folder name: letters, digits, "_", "-", "."')
    elif "study" in raw:
        errors.append('"study" must be a string')
    _location(cfg, errors)
    _graphs(cfg["graphs"], errors)
    if "betas" in raw:
        _betas(cfg["betas"], errors)
    _sampling(cfg, raw, errors, base)
    if "sizes" in raw:
        cfg["sizes"], cfg["sizes_off"] = _switches(cfg["sizes"], "n", "sizes", errors)
        _sizes(
            cfg["sizes"] + cfg["sizes_off"], errors
        )  # every size is checked, the ones switched off too
        if isinstance(cfg["sizes"], list) and not cfg["sizes"] and cfg["sizes_off"]:
            errors.append('"sizes": every size is switched off')
    if "rates" in raw:
        mode = cfg["sampling"].get("mode") if isinstance(cfg.get("sampling"), dict) else None
        _rates(cfg["rates"], errors, base, mode)
    _depth(cfg["depth"], "depth", errors, cfg=cfg)
    _circuit(cfg["circuit"], errors)
    cfg["dcont_cap"] = None
    if isinstance(cfg.get("record"), list):
        cfg["record"] = _record_extras(cfg, errors)
        cfg["record"] = _record_caps(cfg, errors)
        cfg["record"] = _record_depths(cfg, errors)
        cfg["record"], cfg["record_off"] = _switches(cfg["record"], "name", "record", errors)
        for v in cfg["record_off"]:
            if v not in RECORDABLE:
                errors.append(
                    f'"record": unknown observable {json.dumps(v)} (switched off); recordable: '
                    f"{list(RECORDABLE)}"
                )
    _record(cfg, errors)
    _stop_rule(cfg, errors)
    _same_circuits(cfg, errors)
    _seeds(cfg["seeds"], errors)
    _run(cfg["run"], errors)
    _plots(cfg, errors)
    _analyses(cfg, errors)
    _graph_analyses(cfg, errors)
    if errors:
        raise ConfigError(
            f"{source}: {len(errors)} problem(s):\n" + "\n".join(f"  - {e}" for e in errors), errors
        )
    cfg["_dir"] = str(base)
    cfg["_source"] = source
    return cfg


def _merge(base, over):
    """over's values on top of base's, recursively for objects (lists and scalars replace)."""
    if isinstance(base, dict) and isinstance(over, dict):
        out = dict(base)
        for k, v in over.items():
            out[k] = _merge(base[k], v) if k in base else v
        return out
    return over


def _unknown(d: dict, allowed, where: str, errors: list) -> None:
    for k in d:
        if k not in allowed:
            close = difflib.get_close_matches(k, list(allowed), n=1, cutoff=0.6)
            hint = f'; did you mean "{close[0]}"?' if close else f"; valid keys: {sorted(allowed)}"
            errors.append(f'unknown key "{where}{k}"{hint}')


def _obj(cfg: dict, key: str, where: str, errors: list) -> dict | None:
    v = cfg.get(key)
    if not isinstance(v, dict):
        errors.append(f'"{where}{key}" must be an object')
        return None
    return v


def _token(v, where: str, errors: list, lo=Fraction(0), hi=Fraction(1)) -> Fraction | None:
    """A decimal string as an exact fraction, checked against [lo, hi]."""
    if not isinstance(v, str) or not re.match(r"^\d+(\.\d+)?$", v):
        errors.append(
            f'{where} must be a decimal string such as "0.25" (got {json.dumps(v)}): strings keep rates and '
            "betas exact"
        )
        return None
    x = Fraction(v)
    if not lo <= x <= hi:
        errors.append(f"{where} = {v} is outside [{lo}, {hi}]")
        return None
    return x


def _int(v, where: str, errors: list, low=1) -> bool:
    if isinstance(v, bool) or not isinstance(v, int) or v < low:
        errors.append(f"{where} must be an integer >= {low} (got {json.dumps(v)})")
        return False
    return True


# ---------------------------------------------------------------------------
# sections
# ---------------------------------------------------------------------------


def _location(cfg: dict, errors: list) -> None:
    loc = _obj(cfg, "location", "", errors)
    if loc is None:
        return
    _unknown(loc, {"data", "figures"}, "location.", errors)
    study = cfg.get("study") if isinstance(cfg.get("study"), str) else "study"
    loc.setdefault(
        "data", f"../../runs/{study}"
    )  # runs/<study> of the project, for a config in studies/<study>/
    loc.setdefault("figures", f"{loc['data']}/figures")
    for k in ("data", "figures"):
        if not isinstance(loc[k], str) or not loc[k]:
            errors.append(f'"location.{k}" must be a path string')


def _graphs(g: dict, errors: list) -> None:
    if not isinstance(g, dict):
        errors.append('"graphs" must be an object')
        return
    _unknown(g, {"law", "k"}, "graphs.", errors)
    if g.get("law") != "ws-range2-vertex-major/2":
        errors.append(
            '"graphs.law": only "ws-range2-vertex-major/2" (the Watts-Strogatz law of the ws-bank) is implemented'
        )
    if g.get("k") != 4:
        errors.append('"graphs.k": only 4 (two neighbors on each side) is implemented')


def _betas(b, errors: list) -> None:
    if not isinstance(b, dict) or len(b) != 1:
        errors.append('"betas" must be an object with one key: "list" or "theta_grid"')
        return
    _unknown(b, {"list", "theta_grid"}, "betas.", errors)
    if "list" in b:
        if not isinstance(b["list"], list) or not b["list"]:
            errors.append('"betas.list" must be a non-empty list of decimal strings')
            return
        vals = [_token(v, f"betas.list[{i}]", errors) for i, v in enumerate(b["list"])]
        if len(set(v for v in vals if v is not None)) < len([v for v in vals if v is not None]):
            errors.append('"betas.list" repeats a value')
    if "theta_grid" in b:
        tg = b["theta_grid"]
        if not isinstance(tg, dict):
            errors.append(
                '"betas.theta_grid" must be an object: {"count": J} and optionally "indices"'
            )
            return
        _unknown(tg, {"count", "indices"}, "betas.theta_grid.", errors)
        if _int(tg.get("count"), "betas.theta_grid.count", errors, low=2) and "indices" in tg:
            idx = tg["indices"]
            if (
                not isinstance(idx, list)
                or not idx
                or any(
                    isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < tg["count"]
                    for i in idx
                )
            ):
                errors.append(
                    f'"betas.theta_grid.indices" must list grid indices 0..{tg["count"] - 1}'
                )


def _sampling(cfg: dict, raw: dict, errors: list, base: Path) -> None:
    s = cfg.get("sampling")
    if not isinstance(s, dict):
        errors.append('"sampling" must be an object')
        return
    mode = s.get("mode")
    if mode not in SAMPLING_DEFAULTS:
        errors.append(f'"sampling.mode" must be "direct" or "mixture" (got {json.dumps(mode)})')
        return
    given = raw.get("sampling", {}) if isinstance(raw.get("sampling"), dict) else {}
    s.clear()
    s.update(
        _merge(
            copy.deepcopy(SAMPLING_DEFAULTS[mode]), {k: v for k, v in given.items() if k != "mode"}
        )
    )
    for k in ("allocation", "anchor_graphs"):  # one-of objects: a given one replaces the default
        if k in given:
            s[k] = copy.deepcopy(given[k])
    s["mode"] = mode
    _unknown(s, {"mode", *SAMPLING_DEFAULTS[mode]}, "sampling.", errors)
    if mode == "direct":
        g = s["graphs_per_beta"]
        if isinstance(g, dict):
            for n, v in g.items():
                if not n.isdigit():
                    errors.append(
                        f'"sampling.graphs_per_beta" keys must be sizes such as "64" (got "{n}")'
                    )
                _int(v, f"sampling.graphs_per_beta.{n}", errors)
        else:
            _int(g, "sampling.graphs_per_beta", errors)
    else:
        _mixture(s, cfg, errors, base)


def _per_size(v, where: str, cfg: dict, errors: list) -> None:
    """{"<n>": [counts per anchor]} for every size."""
    sizes = cfg["sizes"] if isinstance(cfg.get("sizes"), list) else []
    if not isinstance(v, dict) or set(v) != {str(n) for n in sizes}:
        errors.append(
            f'"{where}" must have one entry per size {[str(n) for n in sizes]}, each a list of counts per '
            "anchor"
        )
        return
    for n, row in v.items():
        if not isinstance(row, list) or not all(
            isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in row
        ):
            errors.append(f'"{where}.{n}" must be a list of counts (integers >= 0), one per anchor')


def _mixture(s: dict, cfg: dict, errors: list, base: Path) -> None:
    a = s["allocation"]
    if not isinstance(a, dict) or len(a) != 1 or not set(a) <= {"ess_target", "table"}:
        errors.append(
            '"sampling.allocation" must be {"ess_target": E} (the fewest graphs with an effective sample size '
            'of at least E at every beta) or {"table": {"<n>": [N_j per anchor]}}'
        )
    elif "ess_target" in a:
        _int(a["ess_target"], "sampling.allocation.ess_target", errors)
    else:
        _per_size(a["table"], "sampling.allocation.table", cfg, errors)
    g = s["anchor_graphs"]
    if not isinstance(g, dict) or len(g) != 1 or not set(g) <= {"share", "csv", "table"}:
        errors.append(
            '"sampling.anchor_graphs" must be {"share": f} (ceil(f N_j) graphs at anchor j), {"csv": path} '
            '(columns beta, n<size>, ...) or {"table": {"<n>": [counts per anchor]}}'
        )
    elif "share" in g:
        f = g["share"]
        if isinstance(f, bool) or not isinstance(f, (int, float)) or not 0 < f <= 1:
            errors.append('"sampling.anchor_graphs.share" must be a number in (0, 1]')
    elif "csv" in g:
        _csv(g["csv"], "sampling.anchor_graphs.csv", errors, base)
    else:
        _per_size(g["table"], "sampling.anchor_graphs.table", cfg, errors)
    try:
        tol = float(s["coverage_tolerance"])
        if not isinstance(s["coverage_tolerance"], str) or not 0 < tol < 1:
            raise ValueError
    except (TypeError, ValueError):
        errors.append(
            '"sampling.coverage_tolerance" must be a number in (0, 1) given as a string, such as "1e-6": the '
            "binomial mass a reconstruction may leave out"
        )
    _int(s["ess_check_points"], "sampling.ess_check_points", errors, low=3)


def _switches(items, key: str, where: str, errors: list) -> tuple[list, list]:
    """Entries that are plain values or {key: value, "enabled": bool}: (the values switched on, those switched off).
    A switched-off entry stays in the config and is checked, but is not used."""
    if not isinstance(items, list):
        return items, []
    on: list[Any] = []
    off: list[Any] = []
    for i, v in enumerate(items):
        if isinstance(v, dict):
            _unknown(v, {key, "enabled"}, f"{where}[{i}].", errors)
            if key not in v:
                errors.append(
                    f'"{where}[{i}]" must be a value or {{"{key}": ..., "enabled": true or false}}'
                )
                continue
            enabled = v.get("enabled", True)
            if enabled not in (True, False):
                errors.append(f'"{where}[{i}].enabled" must be true or false')
            (on if enabled is not False else off).append(v[key])
        else:
            on.append(v)
    return on, off


def active(entries: list, only=None) -> list:
    """The plot or analysis entries to run: those enabled (all of them if only is not given), or those named in only
    (a name given explicitly runs even when its entry is switched off)."""
    if only:
        return [e for e in entries if e["name"] in only]
    return [e for e in entries if e.get("enabled", True)]


def _sizes(sizes, errors: list) -> None:
    if not isinstance(sizes, list) or not sizes:
        errors.append('"sizes" must be a non-empty list of integers')
        return
    for i, n in enumerate(sizes):
        if _int(n, f"sizes[{i}]", errors, low=8) and n % 2:
            errors.append(
                f"sizes[{i}] = {n}: sizes must be even (n/2 gates per layer, pairs of qubits)"
            )
    if len(set(sizes)) < len(sizes):
        errors.append('"sizes" repeats a value')


def _rate_set(r, where: str, errors: list) -> None:
    """{"from", "to", "step"}, {"list": [...]} or {"ranges": [{"from", "to", "step"}, ...]}."""
    if not isinstance(r, dict):
        errors.append(
            f'"{where}" must be {{"from", "to", "step"}}, {{"list": [...]}} or {{"ranges": [...]}}'
        )
        return
    if "ranges" in r:
        _unknown(r, {"ranges"}, f"{where}.", errors)
        if not isinstance(r["ranges"], list) or not r["ranges"]:
            errors.append(f'"{where}.ranges" must be a non-empty list of {{"from", "to", "step"}}')
            return
        for i, piece in enumerate(r["ranges"]):
            if not isinstance(piece, dict) or "list" in piece or "ranges" in piece:
                errors.append(
                    f'"{where}.ranges[{i}]" must be {{"from", "to", "step"}} (and optionally "enabled")'
                )
            else:
                if piece.get("enabled", True) not in (True, False):
                    errors.append(f'"{where}.ranges[{i}].enabled" must be true or false')
                _rate_set(
                    {k: v for k, v in piece.items() if k != "enabled"},
                    f"{where}.ranges[{i}]",
                    errors,
                )
        if all(isinstance(q, dict) and q.get("enabled", True) is False for q in r["ranges"]):
            errors.append(f'"{where}.ranges": every range is switched off')
        return
    if "list" in r:
        _unknown(r, {"list"}, f"{where}.", errors)
        if not isinstance(r["list"], list) or not r["list"]:
            errors.append(f'"{where}.list" must be a non-empty list of decimal strings')
            return
        vals = [_token(v, f"{where}.list[{i}]", errors) for i, v in enumerate(r["list"])]
        ok = [v for v in vals if v is not None]
        if len(set(ok)) < len(ok):
            errors.append(f'"{where}.list" repeats a rate')
        return
    if not {"from", "to", "step"} & set(
        r
    ):  # no form recognized: name the forms, and the closest key to each given
        got = []
        for k in r:
            close = difflib.get_close_matches(
                k, ["from", "to", "step", "list", "ranges"], n=1, cutoff=0.6
            )
            got.append(f'"{k}"' + (f' (did you mean "{close[0]}"?)' if close else ""))
        errors.append(
            f'"{where}" must be {{"from", "to", "step"}}, {{"list": [...]}} or {{"ranges": [...]}}; got '
            + (", ".join(got) if got else "an empty object")
        )
        return
    _unknown(r, {"from", "to", "step"}, f"{where}.", errors)
    lo, hi = (_token(r.get(k), f"{where}.{k}", errors) for k in ("from", "to"))
    step = _token(r.get("step"), f"{where}.step", errors, lo=Fraction(1, 10**9))
    if lo is not None and hi is not None and step is not None:
        if lo > hi:
            errors.append(f'"{where}": "from" must not exceed "to"')
        elif (hi - lo) % step:
            errors.append(f'"{where}": "to" - "from" must be a whole number of steps')


def _rates(r, errors: list, base: Path, mode=None) -> None:
    if not isinstance(r, dict):
        errors.append(
            '"rates" must be an object (see docs/STUDIES.md: from/to/step, list, ranges, table, window, bands or coverage)'
        )
        return
    if "coverage" in r:
        if mode != "mixture":
            errors.append(
                '"rates.coverage" (rates of the strata from target windows) needs "sampling.mode": "mixture"'
            )
        if len(r) != 1:
            errors.append(
                '"rates" takes one form: from/to/step, list, ranges, table, window, bands or coverage'
            )
        else:
            _coverage(r, errors, base)
        return
    forms = [k for k in ("table", "window", "bands") if k in r]
    if forms and mode == "mixture":
        errors.append(
            f'"rates.{forms[0]}" gives rates per (n, beta), which the strata of a mixture design do not have: '
            'use "rates.coverage", or one rate set for every stratum (from/to/step, list or ranges)'
        )
        return
    if not forms:
        _rate_set(r, "rates", errors)
        return
    if len(forms) > 1 or len(r) != 1:
        errors.append('"rates" takes one form: from/to/step, list, ranges, table, window or bands')
        return
    form = forms[0]
    body = r[form]
    if form == "table":
        if not isinstance(body, dict) or "default" not in body:
            errors.append(
                '"rates.table" must have a "default" rate set and optional entries per size and beta'
            )
            return
        for n, v in body.items():
            if n == "default":
                _rate_set(v, "rates.table.default", errors)
            elif not n.isdigit() or not isinstance(v, dict):
                errors.append(
                    f'"rates.table.{n}": keys are sizes such as "64", each an object of betas'
                )
            else:
                for b, rs in v.items():
                    if not THETA_KEY.match(
                        b
                    ):  # a theta-grid point by its key, t<num>-<den>, or a decimal beta
                        _token(b, f'rates.table.{n} key "{b}"', errors)
                    _rate_set(rs, f"rates.table.{n}.{b}", errors)
    elif form == "window":
        if not isinstance(body, dict):
            errors.append('"rates.window" must be an object')
            return
        _unknown(
            body, {"centers", "half_width", "step", "floor", "ceiling"}, "rates.window.", errors
        )
        _csv(body.get("centers"), "rates.window.centers", errors, base)
        _token(body.get("half_width"), "rates.window.half_width", errors)
        _token(body.get("step"), "rates.window.step", errors, lo=Fraction(1, 10**9))
        for k, d in (("floor", "0.005"), ("ceiling", "1")):
            body.setdefault(k, d)
            _token(body[k], f"rates.window.{k}", errors)
    else:  # bands
        if not isinstance(body, dict):
            errors.append('"rates.bands" must be an object')
            return
        _unknown(body, {"edges", "step"}, "rates.bands.", errors)
        _csv(body.get("edges"), "rates.bands.edges", errors, base)
        _token(body.get("step"), "rates.bands.step", errors, lo=Fraction(1, 10**9))


def _coverage(r: dict, errors: list, base: Path) -> None:
    """rates.coverage: the ws-bank's rule (bankrules.RatePlan): target windows from rate intervals (bands) or around the
    crossover p_1/2 (crossover), unioned per stratum over the targets whose coverage set holds it."""
    c = r["coverage"]
    if not isinstance(c, dict):
        errors.append('"rates.coverage" must be an object')
        return
    _unknown(c, COVERAGE_KEYS, "rates.coverage.", errors)
    for k, v in COVERAGE_DEFAULTS.items():
        c.setdefault(k, copy.deepcopy(v))
    hw = _token(c["half_width"], "rates.coverage.half_width", errors)
    st = _token(c["step"], "rates.coverage.step", errors, lo=Fraction(1, 10**9))
    if hw is not None and st is not None and hw % st:
        errors.append('"rates.coverage.half_width" must be a whole number of steps')
    if not isinstance(c["fss_betas"], list):
        errors.append(
            '"rates.coverage.fss_betas" must be a list of decimal strings (the FSS cuts), or []'
        )
    else:
        for i, b in enumerate(c["fss_betas"]):
            _token(b, f"rates.coverage.fss_betas[{i}]", errors)
    if c["common_rates"] not in ("union", "own"):
        errors.append(
            '"rates.coverage.common_rates" must be "union" (a cut runs the union over the sizes of its '
            'windows) or "own" (each size its own window)'
        )
    br = c["beta_range"]
    if not (isinstance(br, list) and len(br) == 2):
        errors.append('"rates.coverage.beta_range" must be [low, high] (decimal strings)')
    else:
        lo, hi = (_token(b, f"rates.coverage.beta_range[{i}]", errors) for i, b in enumerate(br))
        if lo is not None and hi is not None and lo >= hi:
            errors.append('"rates.coverage.beta_range": low must be below high')
    for key, sub, fields in (
        ("bands", "edges", {"edges", "margin", "t_min", "sha256"}),
        ("crossover", "csv", {"csv", "sha256"}),
    ):
        if key not in c:
            continue
        v = c[key]
        if not isinstance(v, dict) or sub not in v:
            errors.append(f'"rates.coverage.{key}" must be an object with "{sub}" (a CSV path)')
            continue
        _unknown(v, fields, f"rates.coverage.{key}.", errors)
        _csv(v[sub], f"rates.coverage.{key}.{sub}", errors, base)
        if "sha256" in v and not (
            isinstance(v["sha256"], str) and re.fullmatch(r"[0-9a-f]{64}", v["sha256"])
        ):
            errors.append(
                f'"rates.coverage.{key}.sha256" must be the file\'s sha256 (64 lowercase hex digits)'
            )
    if isinstance(c.get("bands"), dict) and "margin" in c["bands"]:
        _token(c["bands"]["margin"], "rates.coverage.bands.margin", errors)
    if not any(k in c for k in ("bands", "crossover", "table")):
        errors.append(
            '"rates.coverage" needs target windows: "bands" (rate intervals), "crossover" (p_1/2 +- '
            'half_width) or "table"'
        )
    elif not c.get("targets") and not c.get("table") and "crossover" not in c:
        errors.append(
            '"rates.coverage": without listed targets the windows run over a theta mesh of beta_range, '
            'which needs "crossover" (the ws-bank\'s rule)'
        )


def _csv(v, where: str, errors: list, base: Path) -> None:
    if not isinstance(v, str) or not v.endswith(".csv"):
        errors.append(f'"{where}" must be the path of a CSV file')
    elif not (Path(v) if Path(v).is_absolute() else base / v).exists():
        errors.append(f'"{where}": {Path(v) if Path(v).is_absolute() else base / v} does not exist')


def _depth(d, where: str, errors: list, low: int = 1, cfg: dict | None = None) -> None:
    """A depth in layers, in one of three forms: {"scaling", "coefficient"} (T = ceil(coefficient f(n))), an integer
    (that many layers at every size and beta), or {"table": {"<beta>": {"<n>": layers}}, "default": DEPTH} (per beta
    and size; "default", either other form, covers what the table leaves out). low: the smallest depth allowed. With
    cfg, a table without "default" must cover every size and listed beta."""
    if isinstance(d, int) and not isinstance(d, bool):
        if d < low:
            errors.append(f'"{where}" must be a number of layers >= {low} (got {d})')
        return
    if isinstance(d, dict) and "table" in d:
        _unknown(d, {"table", "default"}, f"{where}.", errors)
        if (
            cfg is not None
            and isinstance(cfg.get("sampling"), dict)
            and cfg["sampling"].get("mode") == "mixture"
        ):
            errors.append(
                f'"{where}.table" gives depths per beta, which the strata of a mixture design do not have: '
                f'give "{where}" as {{"scaling", "coefficient"}} or a number of layers'
            )
            return
        table = d["table"]
        if not isinstance(table, dict) or not table:
            errors.append(
                f'"{where}.table" must be a non-empty object {{"<beta>": {{"<n>": layers, ...}}, ...}}, '
                'betas as in "betas" (such as "0", "1") and sizes as strings (such as "1024")'
            )
            return
        for b, row in table.items():
            if not THETA_KEY.match(
                b
            ):  # a theta-grid point by its key, t<num>-<den>, or a decimal beta
                _token(b, f'{where}.table key "{b}"', errors)
            if not isinstance(row, dict) or not row:
                errors.append(
                    f'"{where}.table.{b}" must be a non-empty object of sizes: {{"<n>": layers, ...}}'
                )
                continue
            for n, v in row.items():
                if not n.isdigit():
                    errors.append(
                        f'"{where}.table.{b}" keys must be sizes such as "1024" (got "{n}")'
                    )
                if isinstance(v, bool) or not isinstance(v, int) or v < low:
                    errors.append(
                        f'"{where}.table.{b}.{n}" must be an integer >= {low} (got {json.dumps(v)})'
                    )
        if cfg is not None:
            _table_betas(table, where, cfg, errors)
        if "default" in d:
            if isinstance(d["default"], dict) and "table" in d["default"]:
                errors.append(
                    f'"{where}.default" must be {{"scaling", "coefficient"}} or a number of layers, not '
                    "another table"
                )
            else:
                _depth(d["default"], f"{where}.default", errors, low)
        elif cfg is not None:
            _table_covers(table, where, cfg, errors)
        return
    if not isinstance(d, dict):
        errors.append(
            f'"{where}" must be {{"scaling": ..., "coefficient": ...}}, a number of layers, or '
            '{"table": {"<beta>": {"<n>": layers}}, "default": ...}'
        )
        return
    _unknown(d, {"scaling", "coefficient"}, f"{where}.", errors)
    if d.get("scaling") not in DEPTH_SCALINGS:
        errors.append(
            f'"{where}.scaling" must be one of {list(DEPTH_SCALINGS)} (got {json.dumps(d.get("scaling"))}): '
            "the depth is T = coefficient x 1, log2(n), sqrt(n), n or n^2, rounded up"
        )
    c = d.get("coefficient")
    if isinstance(c, bool) or not isinstance(c, (int, float, str)):
        errors.append(f'"{where}.coefficient" must be a positive number')
    else:
        try:
            if Fraction(str(c)) <= 0:
                raise ValueError
        except ValueError:
            errors.append(f'"{where}.coefficient" must be a positive number (got {json.dumps(c)})')


def _table_covers(table: dict, where: str, cfg: dict, errors: list) -> None:
    """A depth table without "default" must give every size (switched on) at every beta of "betas.list" (a theta
    grid's points are checked when `plan` resolves them)."""
    sizes = cfg["sizes"] if isinstance(cfg.get("sizes"), list) else []
    betas = cfg.get("betas", {}).get("list") if isinstance(cfg.get("betas"), dict) else None
    for b in betas if isinstance(betas, list) else []:
        row = next((r for k, r in table.items() if _same_token(k, b)), None)
        missing = [
            n for n in sizes if isinstance(n, int) and not (isinstance(row, dict) and str(n) in row)
        ]
        if missing:
            errors.append(
                f'"{where}.table" gives no depth at beta = {b} for n = {", ".join(map(str, missing))}: add '
                f'them, or give "{where}.default"'
            )


def _table_betas(table: dict, where: str, cfg: dict, errors: list) -> None:
    """Every key of a depth table must name a beta of "betas" (a point of the whole theta grid, "indices" aside): a
    key that names none (a typo such as "0.1" for "1", or an unreduced theta key) would leave its beta to "default"
    without a word."""
    b = cfg.get("betas")
    if not isinstance(b, dict) or len(b) != 1:
        return  # "betas" itself is reported
    try:
        from sparsegf2.study import points as points_mod

        every = points_mod.points_of(
            {"betas": {"theta_grid": {"count": b["theta_grid"]["count"]}}}
            if "theta_grid" in b
            else {"betas": b}
        )
    except Exception:  # an ill-formed "betas" is reported by _betas
        return
    bad = [k for k in table if not any(_beta_is(k, pt) for pt in every)]
    if bad:
        keys = [pt.key for pt in every]
        shown = ", ".join(keys if len(keys) <= 8 else keys[:4] + ["..."] + keys[-2:])
        errors.append(
            f'"{where}.table" key(s) {", ".join(json.dumps(k) for k in bad)} name no beta of "betas" '
            f"({shown}): use those keys"
            + (" (a theta point by its reduced key, t<num>-<den>)" if "theta_grid" in b else "")
        )


def _same_token(a, b) -> bool:
    """Two beta keys name the same beta ("1" and "1.0"; a theta key only itself)."""
    if a == b:
        return True
    try:
        return not (THETA_KEY.match(str(a)) or THETA_KEY.match(str(b))) and Fraction(
            str(a)
        ) == Fraction(str(b))
    except (ValueError, ZeroDivisionError):
        return False


def _circuit(c, errors: list) -> None:
    if not isinstance(c, dict):
        errors.append('"circuit" must be an object')
        return
    _unknown(c, set(DEFAULTS["circuit"]), "circuit.", errors)
    if c.get("picture") != "purification":
        errors.append(
            '"circuit.picture": only "purification" is implemented (every system qubit paired with a reference)'
        )
    if c.get("schedule") not in SCHEDULES:
        errors.append(f'"circuit.schedule" must be one of {list(SCHEDULES)}')
    g = c.get("gates_per_layer")
    if not (g in GATES or (isinstance(g, int) and not isinstance(g, bool) and g >= 1)):
        errors.append(
            f'"circuit.gates_per_layer" must be one of {list(GATES)} or a positive integer'
        )
    for k in ("periodic", "random_orientation", "stop_at_purification"):
        if not isinstance(c.get(k), bool):
            errors.append(f'"circuit.{k}" must be true or false')
    _int(c.get("circuits_per_graph"), "circuit.circuits_per_graph", errors)


def _stop_rule(cfg: dict, errors: list) -> None:
    """circuit.stop_at_distance: {"at_least": c, "not_before": DEPTH} stops each trajectory at the first layer
    t >= H1 (not_before at its n and beta) by which d_cont >= c has been seen, if it still holds a code there; null:
    no rule. The rule reads d_cont at every layer, so "record" must hold d_cont, uncapped or capped at c or above."""
    c = cfg.get("circuit")
    if not isinstance(c, dict) or c.get("stop_at_distance") is None:
        return
    s = c["stop_at_distance"]
    if not isinstance(s, dict):
        errors.append(
            '"circuit.stop_at_distance" must be {"at_least": 2, "not_before": DEPTH}, or null (no rule)'
        )
        return
    s = c["stop_at_distance"] = {
        "at_least": 2,
        "not_before": 0,
    } | s  # a copy: the raw config is left as written
    _unknown(s, {"at_least", "not_before"}, "circuit.stop_at_distance.", errors)
    ok = _int(s["at_least"], "circuit.stop_at_distance.at_least", errors, low=2)
    _depth(s["not_before"], "circuit.stop_at_distance.not_before", errors, low=0, cfg=cfg)
    record = cfg["record"] if isinstance(cfg.get("record"), list) else []
    cap = cfg.get("dcont_cap")
    if "d_cont" not in record:
        errors.append(
            '"circuit.stop_at_distance" reads d_cont at every layer: add {"name": "d_cont", "cap": 2} to '
            '"record"'
        )
    elif ok and cap is not None and cap < s["at_least"]:
        errors.append(
            f'"circuit.stop_at_distance.at_least" is {s["at_least"]}, but "record" caps d_cont at {cap}: '
            f"min(d_cont, {cap}) never reaches {s['at_least']}; raise the cap to at least {s['at_least']}"
        )


def _record_caps(cfg: dict, errors: list) -> list:
    """The "record" list with each entry's "cap" taken out into cfg["dcont_cap"] (None: the full distance). Only d_cont
    takes a cap: it then records min(d_cont, cap) at every layer."""
    out = []
    for i, v in enumerate(cfg["record"]):
        if isinstance(v, dict) and "cap" in v:
            v = dict(v)
            cap = v.pop("cap")
            if v.get("name") != "d_cont":
                errors.append(f'"record[{i}].cap": only "d_cont" takes a cap')
            elif (
                _int(cap, f"record[{i}].cap", errors, low=2) and v.get("enabled", True) is not False
            ):
                cfg["dcont_cap"] = cap
        out.append(v)
    return out


def _record_depths(cfg: dict, errors: list) -> list:
    """The "record" list with the "depths" of "site_information" taken out into cfg["site_depths"] (a list of layers,
    or {"<n>": [layers], "default": [layers]}); the key is set only when site_information is recorded (and switched
    on), so configs without it are filled in exactly as before. Only site_information takes depths, and needs them."""
    out = []
    for i, v in enumerate(cfg["record"]):
        if v == "site_information":
            errors.append(
                f'"record[{i}]": "site_information" needs the depths at which to record it: '
                '{"name": "site_information", "depths": [8, 16, 32]} (or per size: {"64": [...], '
                '"default": [...]})'
            )
        elif isinstance(v, dict) and ("depths" in v or v.get("name") == "site_information"):
            v = dict(v)
            on = v.get("enabled", True) is not False
            if "depths" not in v:
                if on:
                    errors.append(
                        f'"record[{i}]": "site_information" needs "depths": the layers at which to record '
                        "it, such as [8, 16, 32]"
                    )
            else:
                depths = v.pop("depths")
                if v.get("name") != "site_information":
                    errors.append(f'"record[{i}].depths": only "site_information" takes depths')
                elif _site_depths(depths, f"record[{i}].depths", cfg, errors) and on:
                    cfg["site_depths"] = depths
        out.append(v)
    return out


EXTRA_OPTIONS: dict[str, set] = {
    "at_depths": {"observables", "cap"},
    "erasure": {"max_size", "orderings", "logical_sites", "snapshots"},
    "prefix_information": set(),
}


def _record_extras(cfg: dict, errors: list) -> list:
    """The "record" list with the entries of the extra records (extras.KINDS) reduced to their names, and their
    settings, with every default filled in, taken out into cfg["extras"] (kind -> {"depths": ..., options}); the
    key is set only when one is recorded (and switched on), so configs without them are filled in exactly as before.
    Each needs "depths"; none runs under circuit.stop_at_distance (a row the rule ends has no later layers)."""
    out = []
    for i, v in enumerate(cfg["record"]):
        name = v if isinstance(v, str) else v.get("name") if isinstance(v, dict) else None
        if name not in extras_mod.KINDS:
            out.append(v)
            continue
        where = f"record[{i}]"
        if not isinstance(v, dict):
            errors.append(
                f'"{where}": "{name}" needs the depths at which to record it: '
                f'{{"name": "{name}", "depths": [8, 16, 32]}} (or per size: {{"64": [...], "default": [...]}})'
            )
            out.append(v)
            continue
        v = dict(v)
        on = v.get("enabled", True) is not False
        _unknown(
            {k: x for k, x in v.items() if k not in ("name", "enabled")},
            {"depths"} | EXTRA_OPTIONS[name],
            f"{where}.",
            errors,
        )
        spec = copy.deepcopy(extras_mod.DEFAULTS[name])
        for k in EXTRA_OPTIONS[name]:
            if k in v:
                spec[k] = v.pop(k)
        depths = v.pop("depths", None)
        if depths is None:
            if on:
                errors.append(
                    f'"{where}": "{name}" needs "depths": the layers at which to record it, such as [8, 16, 32]'
                )
        elif _site_depths(depths, f"{where}.depths", cfg, errors) and on:
            ok = _extra_options(name, spec, where, errors)
            circuit = cfg["circuit"]
            if isinstance(circuit, dict) and circuit.get("stop_at_distance") is not None:
                errors.append(
                    f'"{where}": "{name}" cannot be recorded under "circuit.stop_at_distance" (a row the '
                    "rule ends has no later layers): remove the rule or the record"
                )
            if ok:  # the settings in canonical form (at_depths' observables in one order)
                cfg.setdefault("extras", {})[name] = {
                    "depths": depths,
                    **extras_mod.canonical_params(name, spec),
                }
        v = {k: x for k, x in v.items() if k in ("name", "enabled")}
        out.append(v)
    return out


def _extra_options(name: str, spec: dict, where: str, errors: list) -> bool:
    """The settings of an extra record checked (errors appended); whether they were all fine."""
    n0 = len(errors)
    if name == "at_depths":
        obs = spec["observables"]
        if (
            not isinstance(obs, list)
            or not obs
            or any(o not in extras_mod.OBSERVABLES for o in obs)
            or len(set(map(str, obs))) < len(obs)
        ):
            errors.append(
                f'"{where}.observables" must be a non-empty list of distinct {list(extras_mod.OBSERVABLES)} '
                f"(got {json.dumps(obs)})"
            )
        elif (
            spec["cap"] is not None
            and _int(spec["cap"], f"{where}.cap", errors, low=2)
            and "d_cont" not in obs
        ):
            errors.append(f'"{where}.cap" caps d_cont: add "d_cont" to "observables"')
    elif name == "erasure":
        _int(spec["max_size"], f"{where}.max_size", errors, low=1)
        if _int(spec["orderings"], f"{where}.orderings", errors, low=1) and (
            spec["orderings"] > extras_mod.MAX_ORDERINGS
        ):
            errors.append(f'"{where}.orderings" must be at most {extras_mod.MAX_ORDERINGS}')
        for k in ("logical_sites", "snapshots"):
            if spec[k] not in (True, False):
                errors.append(f'"{where}.{k}" must be true or false')
    return len(errors) == n0


def _same_circuits(cfg: dict, errors: list) -> None:
    """ "same_circuits_as": the data folder of another study whose circuits this config's must equal at the
    conditions they share (samecircuits.check): null or a path."""
    v = cfg.get("same_circuits_as")
    if v is not None and (not isinstance(v, str) or not v):
        errors.append(
            '"same_circuits_as" must be the path of another study\'s data folder (a string)'
        )


def _layers(v, where: str, errors: list) -> bool:
    """A non-empty list of distinct layers (integers >= 0)."""
    if (
        not isinstance(v, list)
        or not v
        or any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in v)
    ):
        errors.append(
            f'"{where}" must be a non-empty list of layers (integers >= 0), such as [8, 16, 32] '
            f"(got {json.dumps(v)})"
        )
        return False
    if len(set(v)) < len(v):
        errors.append(f'"{where}" repeats a layer')
        return False
    return True


def _site_depths(d, where: str, cfg: dict, errors: list) -> bool:
    """The depths of site_information: a list of layers, or {"<n>": [layers], "default": [layers]}, which without
    "default" must give every size switched on, and whose keys must be sizes of "sizes"."""
    if isinstance(d, list):
        return _layers(d, where, errors)
    if not isinstance(d, dict) or not d:
        errors.append(
            f'"{where}" must be a list of layers, such as [8, 16, 32], or per size {{"<n>": [...], '
            f'"default": [...]}} (got {json.dumps(d)})'
        )
        return False
    ok = True
    sizes = [
        n for n in (cfg.get("sizes") or []) + (cfg.get("sizes_off") or []) if isinstance(n, int)
    ]
    for k, v in d.items():
        if k != "default" and not (
            k.isdigit() and k == str(int(k)) and int(k) in sizes
        ):  # "016" is never read
            errors.append(
                f'"{where}" key "{k}" names no size of "sizes" ({", ".join(map(str, sorted(sizes)))}): '
                'keys are sizes such as "64", or "default"'
            )
            ok = False
        ok = _layers(v, f"{where}.{k}", errors) and ok
    if "default" not in d:
        missing = [n for n in cfg.get("sizes") or [] if isinstance(n, int) and str(n) not in d]
        if missing:
            errors.append(
                f'"{where}" gives no depths for n = {", ".join(map(str, missing))}: add them, or give '
                '"default"'
            )
            ok = False
    return ok


def _record(cfg: dict, errors: list) -> None:
    r = cfg.get("record")
    if not isinstance(r, list) or not r:
        errors.append(f'"record" must be a non-empty list of {list(RECORDABLE)}')
        return
    for v in r:
        if v not in RECORDABLE:
            close = difflib.get_close_matches(str(v), list(RECORDABLE), n=1)
            errors.append(
                f'"record": unknown observable {json.dumps(v)}'
                + (
                    f'; did you mean "{close[0]}"?'
                    if close
                    else f"; recordable: {list(RECORDABLE)}"
                )
            )
    if "k" not in r:
        errors.append(
            '"record" must include "k": it costs nothing and every purification quantity needs it'
        )
    if len(set(r)) < len(r):
        errors.append('"record" repeats an observable')


def _seeds(s, errors: list) -> None:
    if not isinstance(s, dict):
        errors.append('"seeds" must be an object')
        return
    _unknown(s, set(DEFAULTS["seeds"]), "seeds.", errors)
    for k in DEFAULTS["seeds"]:
        _int(s.get(k), f"seeds.{k}", errors, low=0)


def _run(r, errors: list) -> None:
    if not isinstance(r, dict):
        errors.append('"run" must be an object')
        return
    _unknown(r, set(DEFAULTS["run"]), "run.", errors)
    t = r.get("threads")
    if t not in ("all", "auto"):
        if isinstance(t, str):
            errors.append(
                f'"run.threads" must be "auto", "all" or a number of threads (got {json.dumps(t)})'
            )
        else:
            _int(t, "run.threads", errors)
    _int(r.get("chunk"), "run.chunk", errors)


def _plots(cfg: dict, errors: list) -> None:
    """Each plot entry checked and filled in by plot_options (every option, its default and meaning), plus what the
    options cannot know alone: unique names, and the observables the plot needs in "record"."""
    from sparsegf2.study import plot_options

    plots = cfg.get("plots")
    if not isinstance(plots, list):
        errors.append('"plots" must be a list')
        return
    names = set()
    for i, raw in enumerate(plots):
        name = raw.get("name") if isinstance(raw, dict) else None
        w = f'plots "{name}"' if isinstance(name, str) else f"plots[{i}]"
        p = plot_options.check(raw, w, errors)
        plots[i] = p
        if not isinstance(name, str) or not NAME.match(name):
            errors.append(f'{w} "name" must be a folder name (letters, digits, "_", "-", ".")')
        elif name in names:
            errors.append(f'{w}: the name "{name}" is used twice')
        names.add(name)
        if p.get("kind") == "heatmap":
            q: Any = p.get("quantity")
            needs = QUANTITIES.get(q, ())
            if q in QUANTITIES and p["color"]["cmap"] is None:
                p["color"]["cmap"] = DEFAULT_CMAP[q]
        elif p.get("kind") == "curves":
            needs = ("d_cont",)
            if isinstance(p.get("select"), list):
                _select(p["select"], cfg, w, errors)
        else:
            needs = (
                ("d_cont",)
                if "d_cont" in (p.get("rows") or []) or "tstar" in (p.get("rows") or [])
                else ()
            )
            if isinstance(p.get("select"), list):
                _select(p["select"], cfg, w, errors)
        for need in needs:
            if isinstance(cfg.get("record"), list) and need not in cfg["record"]:
                errors.append(
                    f'{w} needs "{need}" recorded at every layer: add "{need}" to "record" '
                    f"(now {json.dumps(cfg['record'])}) and run `run`"
                )
        if (
            "d_cont" in needs
            and cfg.get("dcont_cap") is not None
            and p.get("enabled", True) is not False
        ):
            errors.append(
                f'{w} needs the full d_cont at every layer, but "record" caps it at {cfg["dcont_cap"]}: '
                'record "d_cont" without a cap (or switch the plot off)'
            )


def _analyses(cfg: dict, errors: list) -> None:
    """Each analysis entry checked and filled in by analysis_options, plus unique names, the sizes and beta it names,
    and the observables it needs in "record"."""
    from sparsegf2.study import analysis_options

    entries = cfg.get("analyses")
    if not isinstance(entries, list):
        errors.append('"analyses" must be a list')
        return
    names = set()
    for i, raw in enumerate(entries):
        name = raw.get("name") if isinstance(raw, dict) else None
        w = f'analyses "{name}"' if isinstance(name, str) else f"analyses[{i}]"
        a = analysis_options.check(raw, w, errors)
        entries[i] = a
        if not isinstance(name, str) or not NAME.match(name):
            errors.append(f'{w} "name" must be a folder name (letters, digits, "_", "-", ".")')
        elif name in names:
            errors.append(f'{w}: the name "{name}" is used twice')
        names.add(name)
        if isinstance(cfg.get("record"), list) and "d_cont" not in cfg["record"]:
            errors.append(
                f'{w} needs "d_cont" recorded at every layer: add it to "record" and run `run`'
            )
        sizes = set(cfg.get("sizes") or [])
        for n in a.get("sizes") or []:
            if n not in sizes:
                errors.append(f'{w} "sizes": n = {n} is not one of "sizes" {sorted(sizes)}')
        betas = cfg.get("betas") or {}
        if a.get("beta") is None and isinstance(betas, dict) and len(betas.get("list") or []) > 1:
            errors.append(f'{w} needs "beta": the config has several betas')


def _graph_analyses(cfg: dict, errors: list) -> None:
    """Each "graph_analyses" entry checked and filled in by analysis_options: names unique among every analysis (they
    share <data>/analysis/), the sizes and betas the config's, direct sampling, at most the config's graphs."""
    from sparsegf2.study import analysis_options

    entries = cfg.get("graph_analyses")
    if not isinstance(entries, list):
        errors.append('"graph_analyses" must be a list')
        return
    analyses = cfg["analyses"] if isinstance(cfg.get("analyses"), list) else []
    names = {a.get("name") for a in analyses if isinstance(a, dict)}
    for i, raw in enumerate(entries):
        name = raw.get("name") if isinstance(raw, dict) else None
        w = f'graph_analyses "{name}"' if isinstance(name, str) else f"graph_analyses[{i}]"
        a = analysis_options.check_graph(raw, w, errors)
        entries[i] = a
        if not isinstance(name, str) or not NAME.match(name):
            errors.append(f'{w} "name" must be a folder name (letters, digits, "_", "-", ".")')
        elif name in names:
            errors.append(
                f'{w}: the name "{name}" is used twice (analyses and graph analyses share '
                "<data>/analysis/<name>)"
            )
        names.add(name)
        if not a:
            continue
        sampling = cfg.get("sampling")
        if isinstance(sampling, dict) and sampling.get("mode") != "direct":
            errors.append(
                f'{w} needs "sampling": {{"mode": "direct"}} (the graphs of each (n, beta))'
            )
        sizes = set(cfg.get("sizes") or [])
        for n in a.get("sizes") or []:
            if n not in sizes:
                errors.append(f'{w} "sizes": n = {n} is not one of "sizes" {sorted(sizes)}')
        if a.get("betas") is not None and isinstance(cfg.get("betas"), dict):
            try:
                from sparsegf2.study import points as points_mod

                keys = [p.key for p in points_mod.points_of(cfg)]
            except Exception:  # the betas themselves are wrong: reported by _betas
                keys = None
            if keys is not None:
                for b in a["betas"]:
                    if b not in keys:
                        errors.append(
                            f'{w} "betas": {json.dumps(b)} is not a beta of the config (its keys: '
                            f"{', '.join(keys[:6])}{', ...' if len(keys) > 6 else ''})"
                        )
        g = (
            cfg.get("sampling", {}).get("graphs_per_beta")
            if isinstance(cfg.get("sampling"), dict)
            else None
        )
        if a.get("graphs") is not None and g is not None:
            for n in a.get("sizes") or cfg.get("sizes") or []:
                have = g.get(str(n)) if isinstance(g, dict) else g
                if isinstance(have, int) and a["graphs"] > have:
                    errors.append(
                        f'{w} "graphs": {a["graphs"]} is more than the {have} graphs of n = {n}'
                    )
        f = a.get("figures") or {}
        if (
            isinstance(f.get("bin_width"), (int, float))
            and isinstance(a.get("bin_widths"), list)
            and f["bin_width"] not in a["bin_widths"]
        ):
            errors.append(
                f'{w} "figures" "bin_width": {f["bin_width"]} is not one of "bin_widths" {a["bin_widths"]}'
            )


def _select(blocks: list, cfg: dict, w: str, errors: list) -> None:
    """The sizes and betas of a condition figure's selection must be the config's (rates are checked when drawing,
    since they can depend on (n, beta))."""
    sizes = set(cfg.get("sizes") or [])
    for b in blocks:
        if not isinstance(b, dict):
            continue
        ns = b["n"] if isinstance(b.get("n"), list) else [b.get("n")]
        for n in ns:
            if n not in sizes:
                errors.append(
                    f'{w} "select": n = {json.dumps(n)} is not one of "sizes" {sorted(sizes)}'
                )
        if "p" not in b:
            continue
        ps = b["p"] if isinstance(b.get("p"), list) else [b.get("p")]
        for v in ps:
            _token(v, f'{w} "select" p', errors)


# ---------------------------------------------------------------------------
# values that follow from a config directly
# ---------------------------------------------------------------------------


def path(cfg: dict, p: str) -> Path:
    """A path written in the config: absolute as given, relative to the config file's folder otherwise."""
    q = Path(p)
    return (q if q.is_absolute() else Path(cfg["_dir"]) / q).resolve()


def depth(spec, n: int, point=None) -> int:
    """The depth a depth spec gives at size n and beta `point` (a points.Point; a table needs it): a number of layers
    as given; a table's entry for (beta, n), else its "default"; T(n) = ceil(coefficient * f(n)), exact where f(n) is
    rational (const, n, n2, log2n at powers of two, sqrtn at squares)."""
    if isinstance(spec, int):
        return spec
    if "table" in spec:
        if point is not None:
            for key, row in spec["table"].items():
                if _beta_is(key, point) and str(n) in row:
                    return int(row[str(n)])
        if "default" in spec:
            return depth(spec["default"], n, point)
        where = point.key_label if point is not None else "no beta given"
        raise ValueError(
            f'a depth table gives no depth for n = {n} ({where}) and has no "default": add the entry or '
            "a default"
        )
    c = Fraction(str(spec["coefficient"]))
    s = spec["scaling"]
    f: Fraction | None
    if s == "const":
        f = Fraction(1)
    elif s == "n":
        f = Fraction(n)
    elif s == "n2":
        f = Fraction(n * n)
    elif s == "log2n":
        f = Fraction(n.bit_length() - 1) if n & (n - 1) == 0 else None
        if f is None:
            return math.ceil(float(c) * math.log2(n))
    elif s == "sqrtn":
        r = math.isqrt(n)
        if r * r != n:
            return math.ceil(float(c) * math.sqrt(n))
        f = Fraction(r)
    else:
        raise ValueError(f"unknown depth scaling {s}")
    return max(1, math.ceil(c * f))


def _beta_is(key: str, point) -> bool:
    """A table key names this stratum: its key, or for a rational beta the same value ("1.0" and "1")."""
    if key == getattr(point, "key", None):
        return True
    if getattr(point, "kind", None) != "rational" or THETA_KEY.match(key):
        return False
    try:
        return Fraction(key) == point.value
    except (ValueError, ZeroDivisionError):
        return False


def stop_rule(cfg: dict, n: int, point) -> dict | None:
    """The stop rule at size n and beta `point`: {"at_least": c, "not_before": H1}, or None without one."""
    s = cfg["circuit"].get("stop_at_distance")
    if s is None:
        return None
    return {"at_least": int(s["at_least"]), "not_before": depth(s["not_before"], n, point)}


def site_depths(cfg: dict, n: int) -> tuple[int, ...]:
    """The layers at which site_information is recorded at size n, sorted (empty when it is not recorded)."""
    d = cfg.get("site_depths") or []
    if "site_information" not in cfg["record"]:
        return ()
    layers = (d.get(str(n)) or d.get("default") or []) if isinstance(d, dict) else d
    return tuple(sorted(int(x) for x in layers))


def extras_at(cfg: dict, n: int) -> dict:
    """The extra records (at_depths, erasure, prefix_information) asked at size n: kind -> {"layers", "params"}
    (extras.at); empty when none is recorded."""
    return extras_mod.at(cfg, n)


def gates_per_layer(spec, n: int) -> int:
    g = spec["gates_per_layer"]
    return {"n/2": n // 2, "n": n, "2n": 2 * n}[g] if isinstance(g, str) else g


def rate_set(r: dict) -> list[str]:
    """The decimal strings of {"from", "to", "step"}, {"list"} or {"ranges"} (sorted by value; a rate shared by two
    ranges, such as an end point, appears once)."""
    if "list" in r:
        return sorted(r["list"], key=Fraction)
    if "ranges" in r:
        merged: dict[Fraction, str] = {}
        for piece in r["ranges"]:
            if piece.get("enabled", True) is False:
                continue
            for v in rate_set({k: x for k, x in piece.items() if k != "enabled"}):
                merged.setdefault(Fraction(v), v)
        return [merged[k] for k in sorted(merged)]
    lo, hi, step = (Fraction(r[k]) for k in ("from", "to", "step"))
    places = max(len(r[k].split(".")[1]) if "." in r[k] else 0 for k in ("from", "to", "step"))
    count = int((hi - lo) / step)
    return [_decimal(lo + i * step, places) for i in range(count + 1)]


def _decimal(x: Fraction, places: int) -> str:
    """An exact fraction with a finite decimal expansion as a decimal string with at most `places` places."""
    s = f"{x.numerator * 10**places // x.denominator:0{places + 1}d}"
    s = (s[:-places] + "." + s[-places:]).rstrip("0").rstrip(".") if places else s
    return s if not s.startswith(".") else "0" + s


def theta_grid(count: int) -> list[float]:
    """beta_j = sin^2(pi j / (2 (J - 1))), j = 0..J-1: uniform in theta = arcsin sqrt(beta). As floats: plan turns
    them into the decimal strings it stores, which are authoritative from then on."""
    return [math.sin(math.pi * j / (2 * count - 2)) ** 2 for j in range(count)]
