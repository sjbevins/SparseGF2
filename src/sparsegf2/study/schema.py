"""A JSON Schema of the study config, for editors and local models (`sparsegf2 study schema`).

It describes every key: its type, allowed values, default and meaning. The plot and analysis entries are generated
from plot_options.py and analysis_options.py (the tables the checks themselves use), so they never drift. The checks
in config.py remain the authority: `sparsegf2 study check CONFIG --json` reports every problem of a config, with the
key, what was found and what is allowed.
"""

from __future__ import annotations

import json
from typing import Any

from sparsegf2.study import analysis_options, plot_options
from sparsegf2.study import config as config_mod
from sparsegf2.study.options import REQUIRED

DECIMAL: dict[str, Any] = {
    "type": "string",
    "pattern": config_mod.TOKEN.pattern,
    "description": 'a decimal string in [0, 1], such as "0.1" (strings keep rates and betas exact)',
}
POS_INT: dict[str, Any] = {"type": "integer", "minimum": 1}
LAYERS: dict[str, Any] = {
    "type": "array",
    "items": {"type": "integer", "minimum": 0},
    "minItems": 1,
    "uniqueItems": True,
}


def _opt(o) -> dict:
    """One plot_options/analysis_options Opt as a schema."""
    out: dict = {"description": o.meaning}
    if o.default is not REQUIRED:
        try:
            json.dumps(o.default)
            out["default"] = o.default
        except TypeError:
            pass
    if isinstance(o.allowed, tuple):
        out["enum"] = list(o.allowed)
    elif callable(o.allowed):
        try:
            what = o.allowed(object())
        except Exception:  # noqa: BLE001 - a check that cannot describe itself
            what = None
        if what:
            out["description"] += f" Allowed: {what}."
    elif o.default not in (None, REQUIRED):
        out["type"] = {
            bool: "boolean",
            int: "integer",
            float: "number",
            str: "string",
            list: "array",
            dict: "object",
        }.get(type(o.default), "string")
    return out


def _table(spec: dict) -> dict:
    props, required = {}, []
    for k, v in spec.items():
        if isinstance(v, dict):
            props[k] = _table(v)
        else:
            props[k] = _opt(v)
            if v.default is REQUIRED or v.default is REQUIRED:
                required.append(k)
    out = {"type": "object", "additionalProperties": False, "properties": props}
    if required:
        out["required"] = required
    return out


def _kinds(common: dict, kinds: dict, default_kind: str) -> dict:
    variants = []
    for kind, spec in kinds.items():
        t = _table(common | spec)
        t["properties"]["kind"] = dict(t["properties"].get("kind", {}), const=kind)
        if kind != default_kind:
            t.setdefault("required", []).append("kind")
        t["title"] = f'kind "{kind}"'
        variants.append(t)
    return {"oneOf": variants} if len(variants) > 1 else variants[0]


def _rate_set(extra: list | None = None) -> list:
    forms: list[dict[str, Any]] = [
        {
            "title": "list",
            "type": "object",
            "required": ["list"],
            "additionalProperties": False,
            "properties": {"list": {"type": "array", "items": DECIMAL, "minItems": 1}},
        },
        {
            "title": "from/to/step",
            "type": "object",
            "required": ["from", "to", "step"],
            "additionalProperties": False,
            "properties": {"from": DECIMAL, "to": DECIMAL, "step": DECIMAL},
        },
        {
            "title": "ranges",
            "type": "object",
            "required": ["ranges"],
            "additionalProperties": False,
            "properties": {
                "ranges": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["from", "to", "step"],
                        "additionalProperties": False,
                        "properties": {
                            "from": DECIMAL,
                            "to": DECIMAL,
                            "step": DECIMAL,
                            "enabled": {"type": "boolean", "default": True},
                        },
                    },
                }
            },
            "description": 'several from/to/step pieces (their union); a piece with "enabled": false is kept but unused',
        },
    ]
    return forms + (extra or [])


def _depth_spec(low: int, what: str, scaling: dict | None = None) -> dict:
    """A depth: {"scaling", "coefficient"}, a number of layers, or a table per beta and size with a default."""
    scaling = scaling or {
        "title": "scaling",
        "type": "object",
        "additionalProperties": False,
        "required": ["scaling", "coefficient"],
        "properties": {
            "scaling": {"enum": list(config_mod.DEPTH_SCALINGS)},
            "coefficient": {"type": "number", "exclusiveMinimum": 0},
        },
        "description": "ceil(coefficient * f(n)), f(n): const (1), log2n, sqrtn, n or n2",
    }
    layers = {
        "title": "layers",
        "type": "integer",
        "minimum": low,
        "description": "this many layers everywhere",
    }
    table = {
        "title": "table",
        "type": "object",
        "required": ["table"],
        "additionalProperties": False,
        "description": 'per beta and size: {"table": {"<beta>": {"<n>": layers}}, "default": DEPTH}; '
        "the default (a scaling or a number of layers) covers what the table leaves out, and "
        "without it the table must cover every size and beta (direct sampling only)",
        "properties": {
            "table": {
                "type": "object",
                "minProperties": 1,
                "additionalProperties": {
                    "type": "object",
                    "minProperties": 1,
                    "additionalProperties": {"type": "integer", "minimum": low},
                },
            },
            "default": {"oneOf": [scaling, layers]},
        },
    }
    return {"description": what, "oneOf": [scaling, layers, table]}


def build() -> dict:
    """The schema (JSON Schema 2020-12)."""
    D = config_mod.DEFAULTS
    size_entry = {
        "oneOf": [
            {"type": "integer", "minimum": 8, "multipleOf": 2},
            {
                "type": "object",
                "required": ["n"],
                "additionalProperties": False,
                "properties": {
                    "n": {"type": "integer", "minimum": 8, "multipleOf": 2},
                    "enabled": {"type": "boolean", "default": True},
                },
            },
        ]
    }
    record_entry = {
        "oneOf": [
            {"enum": list(config_mod.RECORDABLE)},
            {
                "type": "object",
                "required": ["name"],
                "additionalProperties": False,
                "properties": {
                    "name": {"enum": list(config_mod.RECORDABLE)},
                    "enabled": {"type": "boolean", "default": True},
                    "cap": {
                        "type": "integer",
                        "minimum": 2,
                        "description": "d_cont, or at_depths with d_cont: record min(d_cont, cap)",
                    },
                    "observables": {
                        "type": "array",
                        "items": {"enum": ["d_cont", "N_log"]},
                        "minItems": 1,
                        "uniqueItems": True,
                        "default": ["d_cont"],
                        "description": "at_depths only: what to record at the depths",
                    },
                    "max_size": {
                        "type": "integer",
                        "minimum": 1,
                        "default": 4,
                        "description": "erasure only: the largest region size w whose uncorrectable "
                        "regions are counted exactly (every m-subset, m = 1..w)",
                    },
                    "orderings": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 4294967295,
                        "default": 1000,
                        "description": "erasure only: the random orderings M of the first-failure "
                        "histogram (a larger M extends a stored one)",
                    },
                    "logical_sites": {
                        "type": "boolean",
                        "default": False,
                        "description": "erasure only: also N_log at the depths",
                    },
                    "snapshots": {
                        "type": "boolean",
                        "default": False,
                        "description": "erasure only: also the tableau of the joint state at the depths",
                    },
                    "depths": {
                        "description": "required by site_information, at_depths, erasure and "
                        "prefix_information: the layers at which they are recorded (for "
                        "site_information, I(i:R) of every qubit); "
                        'a list, or per size {"<n>": [...], "default": '
                        "[...]} (without default every size is listed)",
                        "oneOf": [
                            LAYERS,
                            {"type": "object", "minProperties": 1, "additionalProperties": LAYERS},
                        ],
                    },
                },
            },
        ]
    }
    per_size_int = {
        "oneOf": [
            POS_INT,
            {
                "type": "object",
                "additionalProperties": POS_INT,
                "description": 'per size: {"64": 1000, "1024": 4000}',
            },
        ]
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "WS survey study config",
        "description": "One study: which monitored circuits to simulate (Watts-Strogatz graphs, purification picture), "
        "what to record at every layer, and which figures and analyses to make. Check a config with "
        "`sparsegf2 study check CONFIG --json`; docs/STUDIES.md explains every key with examples.",
        "type": "object",
        "additionalProperties": False,
        "required": ["study", "betas", "sizes", "rates"],
        "properties": {
            "study": {
                "type": "string",
                "pattern": config_mod.NAME.pattern,
                "description": "the study's name; its data folder is runs/<study> by default. Keep it for the "
                "study's whole life: a new name starts a new, empty data folder",
            },
            "location": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "data": {
                        "type": "string",
                        "description": "the data folder (default ../../runs/<study>, relative "
                        "to the config's folder)",
                    },
                    "figures": {
                        "type": "string",
                        "description": "where plots go (default <data>/figures)",
                    },
                },
            },
            "graphs": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "law": {
                        "enum": ["ws-range2-vertex-major/2"],
                        "default": D["graphs"]["law"],
                        "description": "the Watts-Strogatz rewiring law of the ws-bank",
                    },
                    "k": {
                        "enum": [4],
                        "default": 4,
                        "description": "ring degree: two neighbors on each side",
                    },
                },
            },
            "betas": {
                "description": "the rewiring probabilities beta",
                "oneOf": [
                    {
                        "title": "list",
                        "type": "object",
                        "required": ["list"],
                        "additionalProperties": False,
                        "properties": {"list": {"type": "array", "items": DECIMAL, "minItems": 1}},
                    },
                    {
                        "title": "theta_grid",
                        "type": "object",
                        "required": ["theta_grid"],
                        "additionalProperties": False,
                        "properties": {
                            "theta_grid": {
                                "type": "object",
                                "required": ["count"],
                                "properties": {
                                    "count": {
                                        "type": "integer",
                                        "minimum": 2,
                                        "description": "J points t = j/(J-1), beta = sin^2(pi t / 2)",
                                    },
                                    "indices": {
                                        "type": "array",
                                        "items": {"type": "integer", "minimum": 0},
                                        "description": "which j (default: all)",
                                    },
                                },
                            }
                        },
                    },
                ],
            },
            "sampling": {
                "type": "object",
                "description": 'how graphs are drawn: "direct" (graphs_per_beta graphs '
                'per (n, beta)) or "mixture" (see docs/STUDIES.md)',
                "properties": {
                    "mode": {"enum": ["direct", "mixture"], "default": "direct"},
                    "graphs_per_beta": per_size_int,
                },
            },
            "sizes": {
                "type": "array",
                "items": size_entry,
                "minItems": 1,
                "description": 'system sizes n (even); {"n": 4096, "enabled": false} keeps a size unused',
            },
            "rates": {
                "description": "the measurement rates p (decimal strings); one form",
                "oneOf": _rate_set(
                    [
                        {
                            "title": "table",
                            "type": "object",
                            "required": ["table"],
                            "description": 'rates per size and beta: {"default": RATESET, "<n>": {"<beta>": RATESET}}',
                        },
                        {
                            "title": "window",
                            "type": "object",
                            "required": ["window"],
                            "description": "a window around a center per (n, beta) from a table file (see docs/STUDIES.md)",
                        },
                        {
                            "title": "bands",
                            "type": "object",
                            "required": ["bands"],
                            "description": "rates between band edges per (n, beta) from a table file (see docs/STUDIES.md)",
                        },
                        {
                            "title": "coverage",
                            "type": "object",
                            "required": ["coverage"],
                            "description": "mixture designs only (see docs/STUDIES.md)",
                        },
                    ]
                ),
            },
            "depth": _depth_spec(
                1,
                "the horizon T: ceil(coefficient * f(n)), a number of layers, or a table per "
                "beta and size; trajectories stop earlier when they purify (or meet the stop "
                "rule)",
                {
                    "title": "scaling",
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "scaling": {
                            "enum": list(config_mod.DEPTH_SCALINGS),
                            "default": D["depth"]["scaling"],
                            "description": "f(n): const (1), log2n, sqrtn, n or n2",
                        },
                        "coefficient": {
                            "type": "number",
                            "exclusiveMinimum": 0,
                            "default": D["depth"]["coefficient"],
                        },
                    },
                },
            ),
            "circuit": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "picture": {"enum": ["purification"], "default": "purification"},
                    "schedule": {
                        "enum": list(config_mod.SCHEDULES),
                        "default": D["circuit"]["schedule"],
                    },
                    "gates_per_layer": {
                        "enum": list(config_mod.GATES),
                        "default": D["circuit"]["gates_per_layer"],
                    },
                    "periodic": {"type": "boolean", "default": True},
                    "random_orientation": {"type": "boolean", "default": False},
                    "circuits_per_graph": POS_INT | {"default": 1},
                    "stop_at_purification": {"type": "boolean", "default": True},
                    "stop_at_distance": {
                        "default": None,
                        "description": "a stop rule: each trajectory ends at the first layer t >= not_before (H1) by "
                        "which d_cont >= at_least was seen while it holds a code; null: none. Needs "
                        'd_cont in "record" (a cap of at least at_least)',
                        "oneOf": [
                            {"type": "null"},
                            {
                                "type": "object",
                                "additionalProperties": False,
                                "properties": {
                                    "at_least": {"type": "integer", "minimum": 2, "default": 2},
                                    "not_before": _depth_spec(
                                        0,
                                        "H1 (default 0): every trajectory is followed to it, so "
                                        "P(d_cont(T) >= at_least) is exact for T <= H1",
                                    ),
                                },
                            },
                        ],
                    },
                },
            },
            "record": {
                "type": "array",
                "items": record_entry,
                "minItems": 1,
                "description": 'observables stored at every layer: "k" always; "d_cont" (the contiguous '
                'distance) or {"name": "d_cont", "cap": 2} for min(d_cont, 2), enough '
                'for d_cont >= 2 and far cheaper at large n; "N_log" (the qubits that carry '
                'a weight-one logical operator, at every layer); {"name": '
                '"site_information", "depths": [...]} (I(i:R) of every qubit at those '
                'layers); "first_touch" (each qubit\'s first gate or measurement: N_bare); at '
                'the given "depths" only: "at_depths" (d_cont, N_log), "erasure" (region '
                'counts and the first-failure histogram) and "prefix_information" (I(A:R) of '
                "the first a qubits)",
            },
            "same_circuits_as": {
                "type": "string",
                "minLength": 1,
                "description": "the data folder of another study whose circuits this config's must "
                "equal at the conditions they share (identity, graphs and first passages: "
                "checked by plan and verify)",
            },
            "seeds": {
                "type": "object",
                "additionalProperties": False,
                "description": "master seeds (defaults: the ws-bank's); an existing data folder refuses others",
                "properties": {
                    k: {"type": "integer", "minimum": 0, "default": v}
                    for k, v in D["seeds"].items()
                },
            },
            "run": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "threads": {
                        "oneOf": [{"enum": ["auto", "all"]}, POS_INT],
                        "default": D["run"]["threads"],
                        "description": '"auto": the fastest count measured at each size n >= 2048',
                    },
                    "chunk": POS_INT
                    | {
                        "default": D["run"]["chunk"],
                        "description": "trajectories per simulation call, each stored when done",
                    },
                },
            },
            "plots": {
                "type": "array",
                "items": _kinds(plot_options.COMMON, plot_options.KINDS, "heatmap"),
                "description": "figure families drawn by `sparsegf2 study plot` (see `sparsegf2 study options`)",
            },
            "analyses": {
                "type": "array",
                "items": _kinds(analysis_options.COMMON, analysis_options.KINDS, "onset"),
                "description": "analyses run by `sparsegf2 study analyze`, each into <data>/analysis/<name>/",
            },
            "graph_analyses": {
                "type": "array",
                "items": _kinds(
                    analysis_options.GRAPH_COMMON,
                    analysis_options.GRAPH_KINDS,
                    "laplacian_spectrum",
                ),
                "description": "analyses of the graph ensemble at each (n, beta), no rate and no "
                "depth (the Laplacian spectrum), run by `sparsegf2 study analyze`, each into "
                "<data>/analysis/<name>/",
            },
        },
    }


def json_schema() -> dict:
    """The JSON Schema of the study config (see :func:`build`)."""
    return build()
