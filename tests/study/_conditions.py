"""Helpers of the store, simulation and engine tests: a tiny config, and a stand-in for the planned condition that
simulate.execute() works from (the planner itself belongs to a later part of the package)."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

from sparsegf2.study import config, points, simulate, store

BASE = {
    "study": "tiny",
    "betas": {"list": ["0", "1"]},
    "sampling": {"mode": "direct", "graphs_per_beta": 8},
    "sizes": [16],
    "rates": {"list": ["0.05", "0.2"]},
    "depth": 40,
    "record": ["k", {"name": "d_cont", "cap": 2}],
    "run": {"chunk": 5},
}
RULE = {"stop_at_distance": {"at_least": 2, "not_before": 12}}
ALL = [
    "k",
    {"name": "d_cont", "cap": 2},
    "N_log",
    {"name": "site_information", "depths": [0, 3, 10, 30]},
    "first_touch",
]
ENGINE = {"id": "test"}


def make_config(data: Path, rule: bool = False, **changes) -> dict:
    raw = copy.deepcopy(BASE) | {"location": {"data": str(data)}}
    if rule:
        raw["circuit"] = copy.deepcopy(RULE)
    raw.update(changes)
    return config.check(raw)


def point(beta: str) -> points.Point:
    return points.Point("rational", Fraction(beta), beta)


@dataclass
class Cond:
    """What simulate.execute reads of a planned condition."""

    cfg: dict
    stratum: points.Point | points.FixedM
    n: int
    p: str
    T: int
    new_rows: list = field(default_factory=list)
    extend: dict = field(default_factory=dict)
    rerecord: list = field(default_factory=list)
    target: list = field(default_factory=list)
    record: simulate.Record | None = None

    @property
    def folder(self) -> Path:
        data = config.path(self.cfg, self.cfg["location"]["data"])
        return store.condition_dir(data, self.n, self.stratum.tag, self.p)

    @property
    def dcont_cap(self) -> int | None:
        return self.cfg.get("dcont_cap")

    @property
    def stop(self) -> dict | None:
        return config.stop_rule(self.cfg, self.n, self.stratum)


def fresh(
    cfg: dict, beta: str, p: str, graphs: int = 6, circuits: int = 1, T: int | None = None
) -> Cond:
    rows = [(g, c) for g in range(graphs) for c in range(circuits)]
    T = config.depth(cfg["depth"], 16) if T is None else T
    return Cond(cfg, point(beta), 16, p, T, new_rows=rows, target=rows)


def run(cond: Cond, threads: int = 2) -> dict:
    return simulate.execute(cond.cfg, cond, ENGINE, threads=threads)
