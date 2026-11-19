"""What a config asks for, compared with what is stored.

make(cfg) resolves the config (strata, rates per (n, stratum), depths, rows) and reads the stored conditions, giving a
Plan: every condition with the work it needs, the study's identity, and the problems that block a run. write(plan)
stores the resolved values under <data>/resolved/.

Strata: in direct sampling, one per beta (its graphs drawn from P_{n,beta}). In a mixture design (mixture.py), the
anchors (graphs drawn from P_{n,beta_j}) and the fixed-m strata (graphs drawn from Q_{n,m}); the betas are then the
anchors, and the targets of the figures.

The work a condition can need:
    new        nothing stored: simulate every row over 0..T
    rows       rows the config asks for that are not stored (more graphs, more circuits per graph): simulate them
    extend     rows not purified by the depth they were stored to, when the config's T is larger: rerun them to T and
               store only the new layers (the old ones are checked against the stored ones on the way). Under a stop
               rule ("circuit.stop_at_distance") a row the rule ended is complete and never extended: only rows
               censored at the old depth without meeting the rule are
    rerecord   an observable in "record" missing from the stored data (d_cont, or capped below the config's cap;
               N_log or the first touches in some segment; a site layer of the config inside some segment's layers):
               rerun every row and replace the condition, recording the config's observables and every one stored
               (the first passages, and N_log, first touches and I(i:R) where stored, are checked against the
               stored ones)
A smaller T, fewer rows or a shorter "record" need no simulation: the stored data covers them.

A stored row is complete when it is purified, known to the condition's depth T, or ended by the stop rule. The depth T
and the rule's H1 may depend on (n, beta) (a depth table, docs/STUDIES.md): Plan.horizon(n, key) gives T, Condition.stop the
rule; Plan.depth[n] is T where it is the same at every beta of size n, and refuses with a message where it is not.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

from sparsegf2.study import config as config_mod
from sparsegf2.study import extras as extras_mod
from sparsegf2.study import mixture, samecircuits, simulate, store
from sparsegf2.study import points as points_mod

FORMAT = "ws-survey/1"
IDENTITY_CIRCUIT_KEYS = (
    "picture",
    "schedule",
    "gates_per_layer",
    "periodic",
    "random_orientation",
    "stop_at_purification",
)


@dataclass
class Condition:
    n: int
    stratum: Any  # a points.Point (a beta) or points.FixedM (a fixed-m stratum)
    p: str
    T: int
    folder: Path
    target: list  # the rows (g, c) the config asks for
    stored: int = 0  # rows stored
    new_rows: list = field(default_factory=list)
    extend: dict = field(default_factory=dict)  # old depth -> rows to continue from it
    rerecord: list = field(default_factory=list)  # the observables to add
    known_to: int | None = (
        None  # deepest layer at which every target row is known (None: any depth)
    )
    engines: set = field(default_factory=set)
    # what its new rows and extensions record of d_cont: min(d_cont, cap), or the full distance (None). The config's
    # cap for a new condition; a stored condition keeps what it holds (the full distance stays full: never downgraded)
    dcont_cap: int | None = None
    stop: dict | None = (
        None  # the stop rule at this (n, beta): {"at_least": c, "not_before": H1}, or None
    )
    stopped: int = 0  # target rows the stop rule ended (complete)
    problem: str | None = None  # what blocks its run (a stored stop rule other than the config's)
    # a rerecord's record (simulate.Record): the config's and every observable the condition stores (nothing stored
    # is dropped); None: the config's (simulate.record_of)
    record: object = None

    @property
    def actions(self) -> list[str]:
        if self.rerecord:
            return ["rerecord"]
        return (["new"] if self.stored == 0 else ["rows"] if self.new_rows else []) + (
            ["extend"] if self.extend else []
        )

    @property
    def done(self) -> bool:
        return not self.actions

    @property
    def rows_to_simulate(self) -> int:
        if self.rerecord:
            return max(self.stored, len(self.target))
        return len(self.new_rows) + sum(len(r) for r in self.extend.values())

    def describe(self) -> str:
        return f"n={self.n} {self.stratum.key_label} p={self.p}"


class Depths(dict):
    """n -> the depth T at size n, for readers that take one depth per size. A size whose strata have different depths
    (a depth table by beta) is refused with a message: such a reader must ask Plan.horizon(n, beta key)."""

    def __init__(self, by_stratum: dict):
        self.by_stratum = dict(by_stratum)  # (n, stratum key) -> T
        per_n: dict = {}
        for (n, _), T in by_stratum.items():
            per_n.setdefault(n, set()).add(T)
        super().__init__({n: max(ts) for n, ts in per_n.items()})
        self.mixed = {n for n, ts in per_n.items() if len(ts) > 1}

    def __getitem__(self, n):
        if n in self.mixed:
            raise ValueError(
                f"the depth at n = {n} depends on beta ("
                + ", ".join(f"{k}: {T}" for (m, k), T in sorted(self.by_stratum.items()) if m == n)
                + "): this reader takes one depth per size; read it per beta (Plan.horizon(n, beta))"
            )
        return super().__getitem__(n)

    def uniform(self, n: int) -> bool:
        return n not in self.mixed


@dataclass
class Plan:
    cfg: dict
    data: Path
    figures: Path
    points: (
        list  # the betas: the strata (direct) or the anchors (mixture); the targets of the figures
    )
    depth: Depths  # n -> T (refused where T depends on beta; horizon(n, key) then)
    rates: dict  # (n, stratum key) -> [p]
    conditions: list
    study: dict  # the identity this config gives the data folder
    stored_study: dict | None  # the identity stored in it (None: a new folder)
    problems: list = field(default_factory=list)  # block `run` (a different seed, engine, ...)
    targets: dict = field(
        default_factory=dict
    )  # (n, beta key) -> the rates of a figure at that beta
    designs: dict = field(default_factory=dict)  # mixture: n -> mixture.design_size(...)
    rate_plan: object = None  # mixture with rates.coverage: the bank's RatePlan
    stops: dict = field(
        default_factory=dict
    )  # (n, stratum key) -> the stop rule there (absent: none)

    @property
    def mixture(self) -> bool:
        return self.cfg["sampling"]["mode"] == "mixture"

    def condition(self, n: int, key: str, p: str) -> Condition:
        return self._index[(n, key, p)]

    def horizon(self, n: int, key: str) -> int:
        """The depth T of the stratum `key` (a beta key, or a fixed-m stratum's) at size n."""
        return self.depth.by_stratum[(n, key)]

    def depth_at(self, n: int, point) -> int:
        """The depth T at size n for a figure's beta `point`: the size's one depth, or where it depends on beta (a
        depth table, direct sampling only) the stratum's."""
        return self.depth[n] if self.depth.uniform(n) else self.horizon(n, point.key)

    def stop(self, n: int, key: str) -> dict | None:
        """The stop rule at (n, stratum key): {"at_least": c, "not_before": H1}, or None."""
        return self.stops.get((n, key))

    def __post_init__(self):
        self._index = {(c.n, c.stratum.key, c.p): c for c in self.conditions}


# ---------------------------------------------------------------------------
# resolving the config
# ---------------------------------------------------------------------------


def graphs_for(cfg: dict, n: int) -> int:
    g = cfg["sampling"]["graphs_per_beta"]
    return g[str(n)] if isinstance(g, dict) else g


def rates_for(cfg: dict, n: int, point, tables: dict) -> list[str]:
    """The decimal strings of the rates at (n, beta), sorted."""
    r = cfg["rates"]
    if "table" in r:
        entry = r["table"].get(str(n), {})
        rs = next((v for k, v in entry.items() if _same_beta(k, point)), r["table"]["default"])
        return config_mod.rate_set(rs)
    if "window" in r:
        w = r["window"]
        c = _interpolate(tables["window"], n, point, "center")
        hw = float(Fraction(w["half_width"]))
        lo, hi = (
            max(c - hw, float(Fraction(w["floor"]))),
            min(c + hw, float(Fraction(w["ceiling"]))),
        )
        return _grid(lo, hi, w["step"])
    if "bands" in r:
        b = r["bands"]
        return _grid(
            _interpolate(tables["bands"], n, point, "low"),
            _interpolate(tables["bands"], n, point, "high"),
            b["step"],
        )
    return config_mod.rate_set(r)


def _same_beta(token: str, point) -> bool:
    if token == point.key:
        return True
    try:
        return point.kind == "rational" and Fraction(token) == point.value
    except ValueError:
        return False


def _grid(lo: float, hi: float, step: str) -> list[str]:
    """The multiples of step in [lo, hi], as decimal strings."""
    s = Fraction(step)
    places = len(step.split(".")[1]) if "." in step else 0
    k_lo, k_hi = math.ceil(lo / float(s) - 1e-9), math.floor(hi / float(s) + 1e-9)
    return [config_mod._decimal(k * s, places) for k in range(max(k_lo, 0), k_hi + 1) if k * s <= 1]


def _read_csv(path: Path, columns: tuple) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows or not set(("n", "beta") + columns) <= set(rows[0]):
        raise ValueError(f"{path}: needs the columns n, beta, {', '.join(columns)}")
    return rows


def _interpolate(rows: list[dict], n: int, point, column: str) -> float:
    """The CSV's value at (n, beta): its own row, or linear in theta between the nearest rows at the same n."""
    at_n = []
    for r in rows:
        if int(r["n"]) != n:
            continue
        if _same_beta(r["beta"], point):
            return float(r[column])
        at_n.append((math.asin(math.sqrt(float(Fraction(r["beta"])))), float(r[column])))
    at_n.sort()
    th = point.theta
    for (a, va), (b, vb) in zip(at_n, at_n[1:], strict=False):
        if a <= th <= b:
            return va + (vb - va) * (th - a) / (b - a)
    raise ValueError(
        f"no {column} for n={n}, {point.key_label}: the CSV must list n={n} at betas on both sides of it"
    )


def tables_of(cfg: dict) -> dict:
    r = cfg["rates"]
    if "window" in r:
        return {"window": _read_csv(config_mod.path(cfg, r["window"]["centers"]), ("center",))}
    if "bands" in r:
        return {"bands": _read_csv(config_mod.path(cfg, r["bands"]["edges"]), ("low", "high"))}
    return {}


def study_identity(cfg: dict) -> dict:
    """What every trajectory of the data folder depends on besides (n, beta, p, g, c) and the engine."""
    return {
        "format": FORMAT,
        "graphs": cfg["graphs"],
        "seeds": cfg["seeds"],
        "circuit": {k: cfg["circuit"][k] for k in IDENTITY_CIRCUIT_KEYS},
    }


# ---------------------------------------------------------------------------
# the plan
# ---------------------------------------------------------------------------


def make(cfg: dict, scan: bool = True) -> Plan:
    """The plan of a validated config; scan=False skips reading the stored conditions (everything counts as new)."""
    data = config_mod.path(cfg, cfg["location"]["data"])
    figures = config_mod.path(cfg, cfg["location"]["figures"])
    pts = points_mod.points_of(cfg)
    C = cfg["circuit"]["circuits_per_graph"]
    strata: dict[int, list[tuple[Any, int]]] = {}  # n -> [(stratum, graphs)]
    rates: dict = {}
    targets: dict = {}
    designs: dict = {}
    rp: Any = None
    if cfg["sampling"]["mode"] == "direct":
        tables = tables_of(cfg)
        for n in cfg["sizes"]:
            strata[n] = [(pt, graphs_for(cfg, n)) for pt in pts]
            for pt in pts:
                rates[(n, pt.key)] = targets[(n, pt.key)] = rates_for(cfg, n, pt, tables)
    else:
        designs = mixture_designs(cfg, data, pts)
        if "coverage" in cfg["rates"]:
            rp = mixture.rate_plan(cfg, lambda q: config_mod.path(cfg, q))
        plain = None if rp else config_mod.rate_set(cfg["rates"])
        for n in cfg["sizes"]:
            d = designs[n]
            strata[n] = []
            for j, (pt, a) in enumerate(zip(pts, d["anchor_graphs"], strict=True)):
                if a:
                    strata[n].append((pt, a))
                    rates[(n, pt.key)] = plain or mixture.stratum_rates(
                        rp, n, f"anchor{j}", d["anchor_ms"][j]
                    )
            for m, f in enumerate(d["fixed_m_graphs"]):
                if f:
                    fm = points_mod.FixedM(m)
                    strata[n].append((fm, f))
                    rates[(n, fm.key)] = plain or mixture.stratum_rates(rp, n, f"fixed_m{m}", [m])
            for pt in pts:
                targets[(n, pt.key)] = plain or [
                    mixture.bankrules.p_token(x) for x in rp.window(n, _exact(pt))
                ]
    by_stratum, stops = {}, {}
    for n in sorted(cfg["sizes"]):
        for st, _ in strata[n]:
            by_stratum[(n, st.key)] = config_mod.depth(cfg["depth"], n, st)
            rule = config_mod.stop_rule(cfg, n, st)
            if rule is not None:
                stops[(n, st.key)] = rule
    depth = Depths(by_stratum)
    conditions = []
    for n in sorted(cfg["sizes"]):
        for st, count in strata[n]:
            target = [(g, c) for g in range(count) for c in range(C)]
            for p in rates[(n, st.key)]:
                cond = Condition(
                    n,
                    st,
                    p,
                    by_stratum[(n, st.key)],
                    store.condition_dir(data, n, st.tag, p),
                    target,
                    dcont_cap=cfg.get("dcont_cap"),
                    stop=stops.get((n, st.key)),
                )
                if scan:
                    _scan(cond, cfg)
                else:
                    cond.new_rows = list(target)
                conditions.append(cond)
    stored_path = data / "resolved" / "study.json"
    stored = json.loads(stored_path.read_text(encoding="utf-8")) if stored_path.exists() else None
    plan = Plan(
        cfg,
        data,
        figures,
        pts,
        depth,
        rates,
        conditions,
        study_identity(cfg),
        stored,
        targets=targets,
        designs=designs,
        rate_plan=rp,
        stops=stops,
    )
    if stops:
        why = simulate.stop_rule_missing()
        if why:
            plan.problems.append(why)
    if any(
        r in cfg["record"] for r in ("N_log", "site_information", "first_touch", *extras_mod.KINDS)
    ):
        why = simulate.records_missing(cfg)
        if why:
            plan.problems.append(why)
        plan.problems += records_problems(plan)
    if cfg.get("same_circuits_as"):
        plan.problems += samecircuits.identity_problems(plan)
    bad = [c for c in conditions if c.problem]
    for c in bad[:5]:
        plan.problems.append(c.problem)
    if len(bad) > 5:
        plan.problems.append(
            f"... and {len(bad) - 5} more conditions stored with another stop rule"
        )
    if stored is not None:
        for key in ("graphs", "seeds", "circuit"):
            if stored[key] != plan.study[key]:
                plan.problems.append(
                    f'the data folder {data} holds trajectories made with "{key}" = {json.dumps(stored[key])}; the '
                    f'config has {json.dumps(plan.study[key])}. Give the config a new "location.data" (or restore '
                    f'"{key}")'
                )
    return plan


def _exact(pt):
    """A beta for the bank's rules: the Fraction of a rational beta, the double of a theta point."""
    return pt.value if pt.kind == "rational" else pt.float


def mixture_inputs(cfg: dict, pts: list) -> dict:
    """What a mixture design depends on (resolved/mixture.json is reused while these are unchanged)."""
    return {
        "sampling": cfg["sampling"],
        "anchors": [p.record() for p in pts],
        "graph_seed": cfg["seeds"]["graph"],
        "graphs": cfg["graphs"],
    }


def _inputs_key(inputs) -> Any:
    """A design's inputs as they are compared: the anchors without their derived fields (store.DERIVED: theta, whose
    last digit can differ between platforms), so a design stored on one OS is reused on another."""
    out = json.loads(json.dumps(inputs))
    for anchor in out.get("anchors", []) if isinstance(out, dict) else []:
        for key in store.DERIVED:
            anchor.pop(key, None)
    return out


def mixture_designs(cfg: dict, data: Path, pts: list) -> dict:
    """The design of every size (mixture.design_size), reusing the stored allocation and quotas of a size whose
    inputs are unchanged."""
    path = data / "resolved" / "mixture.json"
    stored = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    if stored is not None and _inputs_key(stored.get("inputs")) != _inputs_key(
        mixture_inputs(cfg, pts)
    ):
        stored = None
    out = {}
    for n in sorted(cfg["sizes"]):
        prev = stored["sizes"].get(str(n)) if stored else None
        out[n] = mixture.design_size(
            cfg,
            n,
            pts,
            lambda pt, count, n=n: simulate.graph_ms(cfg, pt, n, count),
            lambda q: config_mod.path(cfg, q),
            prev,
        )
    return out


def _scan(cond: Condition, cfg: dict) -> None:
    """Compare a condition's stored rows with what the config asks for."""
    if not store.segments(cond.folder):
        cond.new_rows = list(cond.target)
        return
    s = store.read(cond.folder)
    cond.engines = s["engines"]
    cond.stored = len(s["g"])
    held = (s["identity"] or {}).get("circuit", {}).get("stop_at_distance")
    if held != cond.stop:

        def what(r):
            return (
                "no stop rule" if r is None else f"stop_at_distance {json.dumps(r, sort_keys=True)}"
            )

        cond.problem = (
            f"{cond.describe()}: stored with {what(held)}, the config gives {what(cond.stop)} there; "
            'a condition keeps its rule: give the config a new "location.data", or restore '
            '"circuit.stop_at_distance"'
        )
    have = {(int(g), int(c)): i for i, (g, c) in enumerate(zip(s["g"], s["c"], strict=True))}
    cond.new_rows = [r for r in cond.target if r not in have]
    if "d_cont" in cfg["record"]:
        want, have_cap = cfg.get("dcont_cap"), s["dcont_cap"]
        if s["dcont"] and (have_cap is None or (want is not None and have_cap >= want)):
            cond.dcont_cap = have_cap  # what is stored answers the config: keep recording it
        else:  # no d_cont stored, or capped below what the config asks: record the condition again
            cond.rerecord = ["d_cont"]
    _scan_records(cond, cfg, s)
    known = []
    for r in cond.target:
        i = have.get(r)
        if i is None or s["purified"][i]:  # purified: complete, known at every depth
            continue
        if s["stopped"][i]:  # ended by the stop rule: complete, known to its final layer only
            cond.stopped += 1
            known.append(int(s["final_layer"][i]))
            continue
        to = int(s["to"][i])
        if to < cond.T:  # censored at an older, smaller depth without meeting the rule: continued
            cond.extend.setdefault(to, []).append(r)
        known.append(to)
    cond.known_to = min(known) if known else None


def _scan_records(cond: Condition, cfg: dict, s: dict) -> None:
    """The other observables of "record": a condition is recorded again (rerecord) when some segment lacks N_log or the
    first touches the config asks, or a segment lacks a site layer of the config inside its layers (a layer beyond a
    segment is added by extending its rows, or is 0 for a purified row). A rerecord records what the config asks and
    everything every segment stores (d_cont with its stored cap, N_log, first touches, every stored site layer), so it
    never drops stored data."""
    rec = cfg["record"]
    if "N_log" in rec and not s["nlog"]:
        cond.rerecord = cond.rerecord + ["N_log"]
    if "first_touch" in rec and not s["touch"]:
        cond.rerecord = cond.rerecord + ["first_touch"]
    layers = [L for L in config_mod.site_depths(cfg, cond.n) if L <= cond.T]
    if layers and not store.sites_cover(s, layers):
        cond.rerecord = cond.rerecord + ["site_information"]
    asked = extras_mod.upto(config_mod.extras_at(cfg, cond.n), cond.T)
    held = _stored_extras(s)
    for kind, e in asked.items():  # a layer, a setting or a larger count the segments lack
        if store.extras_cover(s, {kind: e}):
            cond.rerecord = cond.rerecord + [kind]
    # every record the condition stores is kept (a new row or an extension records the stored kinds too)
    merged = extras_mod.merge(held, asked)
    if cond.rerecord:
        want = simulate.config_record(cfg, cond.n, cond.dcont_cap)
        cond.record = simulate.Record(
            want.dcont or s["dcont"],
            cond.dcont_cap if want.dcont else s["dcont_cap"],
            want.nlog or s["nlog"],
            tuple(sorted(set(want.sites) | set(s["site_layers"]))),
            want.touch or s["touch"],
            merged or None,
        )
    elif held:
        cond.record = simulate.config_record(cfg, cond.n, cond.dcont_cap)._replace(
            extras=merged or None
        )


def _stored_extras(s: dict) -> dict:
    """The extra records the segments of a condition (read()'s result) hold: kind -> {"layers", "params"} (the layers
    of every segment joined; the settings of the first)."""
    out: dict = {}
    for _, _, have in s["extras_segments"]:
        for kind, e in have.items():
            if kind not in out:
                out[kind] = {"layers": tuple(e["layers"]), "params": e["params"]}
            else:
                out[kind]["layers"] = tuple(sorted(set(out[kind]["layers"]) | set(e["layers"])))
    return out


def records_problems(plan: Plan) -> list[str]:
    """Site layers beyond a stratum's depth T at some size (nothing could record them there)."""
    out: list = []
    seen: set = set()
    for c in plan.conditions:
        for kind, e in config_mod.extras_at(plan.cfg, c.n).items():
            late = [L for L in e["layers"] if L > c.T]
            if late and (c.n, c.stratum.key, kind) not in seen:
                seen.add((c.n, c.stratum.key, kind))
                out.append(
                    f'"record" {kind}: depth(s) {", ".join(map(str, late))} at n = {c.n} '
                    f"({c.stratum.key_label}) lie beyond its depth T = {c.T}: lower them, or raise "
                    '"depth"'
                )
        late = [L for L in config_mod.site_depths(plan.cfg, c.n) if L > c.T]
        if late and (c.n, c.stratum.key) not in seen:
            seen.add((c.n, c.stratum.key))
            out.append(
                f'"record" site_information: depth(s) {", ".join(map(str, late))} at n = {c.n} '
                f'({c.stratum.key_label}) lie beyond its depth T = {c.T}: lower them, or raise "depth"'
            )
    return out


def summary(plan: Plan) -> dict:
    """Counts for printing: conditions by work, trajectories to simulate."""
    counts = {"done": 0, "new": 0, "rows": 0, "extend": 0, "rerecord": 0}
    for c in plan.conditions:
        if c.done:
            counts["done"] += 1
        for a in c.actions:
            counts[a] += 1
    return {
        "conditions": len(plan.conditions),
        "by_work": counts,
        "trajectories_to_simulate": sum(c.rows_to_simulate for c in plan.conditions),
        "rows_stopped_on_rule": sum(c.stopped for c in plan.conditions),
        "engines_stored": sorted(set().union(*(c.engines for c in plan.conditions)))
        if plan.conditions
        else [],
    }


# ---------------------------------------------------------------------------
# resolved/
# ---------------------------------------------------------------------------


def write(plan: Plan) -> Path:
    """Store the resolved values under <data>/resolved/ (betas, depths, rates, conditions); returns the folder."""
    folder = plan.data / "resolved"
    cfg = plan.cfg
    _atomic_json(
        folder / "betas.json", {"inputs": cfg["betas"], "betas": [p.record() for p in plan.points]}
    )
    _atomic_json(
        folder / "depth.json",
        {
            "inputs": cfg["depth"],
            "T": by_size(plan, plan.depth.by_stratum),
            "stop_at_distance": cfg["circuit"].get("stop_at_distance")
            and {
                "inputs": cfg["circuit"]["stop_at_distance"],
                "not_before": by_size(plan, {k: v["not_before"] for k, v in plan.stops.items()}),
            },
        },
    )
    _atomic_json(
        folder / "rates.json",
        {
            "inputs": {"rates": cfg["rates"], "tables": _tables_sha(cfg)},
            "strata": {f"n{n}_{k}": v for (n, k), v in plan.rates.items()},
            "targets": {f"n{n}_{k}": v for (n, k), v in plan.targets.items()},
        },
    )
    if plan.mixture:
        _atomic_json(
            folder / "mixture.json",
            {
                "inputs": mixture_inputs(cfg, plan.points),
                "sizes": {
                    str(n): {k: v for k, v in d.items() if k != "anchor_ms"}
                    for n, d in plan.designs.items()
                },
            },
        )
    _atomic_json(
        folder / "conditions.json",
        {
            "summary": summary(plan),
            "conditions": [
                {
                    "n": c.n,
                    "stratum": c.stratum.key,
                    "p": c.p,
                    "T": c.T,
                    "target_rows": len(c.target),
                    "stored_rows": c.stored,
                    "work": c.actions,
                    "rows_to_simulate": c.rows_to_simulate,
                }
                | (
                    {"not_before": c.stop["not_before"], "stopped_rows": c.stopped}
                    if c.stop
                    else {}
                )
                for c in plan.conditions
            ],
        },
    )
    return folder


def by_size(plan: Plan, values: dict) -> dict:
    """{(n, stratum key): v} as {"<n>": v} where v is the same at every stratum of n, else {"<n>": {key: v}}."""
    out = {}
    for n in sorted({n for n, _ in values}):
        at = {k: v for (m, k), v in values.items() if m == n}
        out[str(n)] = next(iter(at.values())) if len(set(at.values())) == 1 else at
    return out


def write_study(plan: Plan, engine: dict) -> None:
    """Record the data folder's identity and engine (at its first run)."""
    path = plan.data / "resolved" / "study.json"
    if not path.exists():
        _atomic_json(path, plan.study | {"study": plan.cfg["study"], "engine": engine})


def _tables_sha(cfg: dict) -> str | None:
    r = cfg["rates"]
    files = (
        [r["window"]["centers"]] if "window" in r else [r["bands"]["edges"]] if "bands" in r else []
    )
    if not files:
        return None
    return hashlib.sha256(config_mod.path(cfg, files[0]).read_bytes()).hexdigest()


def _atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    tmp.write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)
