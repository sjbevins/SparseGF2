"""The check that a config's circuits are another stored study's, at the conditions they share ("same_circuits_as").

A study can be made of the circuits of an earlier one (the same graphs, gates and measurement masks), to record other
observables of them: set ``"same_circuits_as": "<the other study's data folder>"``. The check compares, at every
condition (n, stratum, p) that both folders hold:

``identity``  the condition's identity (condition.json: n, stratum, p, graph law, seeds, circuit settings) is equal
              (all but the stratum's derived theta: store.same_identity). This is checked by ``plan`` (a mismatch
              is a problem that blocks `run`): the circuits would differ.
``graphs``    the graphs of the two studies, edge for edge, for the graphs both caches hold (<data>/graphs/).
``rows``      the stored trajectories, row by row where both hold the row: the final layer and the first passages (k at
              every layer) over the layers both cover. Equal first passages of rows run from the same seeds mean the same
              gates and measurement masks; the check does not rerun anything (`verify` does, against the folder's own
              rows).

``check(plan)`` returns the report (``ok`` and the numbers compared, ``mismatches`` naming the first difference of each
kind per condition); `sparsegf2 study verify` prints it when the config has the key.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sparsegf2.study import config as config_mod
from sparsegf2.study import simulate, store


def other_data(cfg: dict) -> Path:
    """The other study's data folder (the config's "same_circuits_as", relative to the config's folder)."""
    return config_mod.path(cfg, cfg["same_circuits_as"])


def _shared(plan) -> list[tuple]:
    """(condition, the other study's folder of it) for every condition both studies have."""
    other = other_data(plan.cfg)
    out = []
    for c in plan.conditions:
        theirs = other / "conditions" / c.folder.name
        if (theirs / "condition.json").exists():
            out.append((c, theirs))
    return out


def identity_problems(plan) -> list[str]:
    """Why the circuits of the plan are not the other study's: its folder is missing, or a shared condition has another
    identity (the first few are named)."""
    other = other_data(plan.cfg)
    if not (other / "conditions").is_dir():
        return [f'"same_circuits_as": {other} holds no conditions (is it a study data folder?)']
    out = []
    for c, theirs in _shared(plan):  # compared without the derived theta (store.identity_key)
        mine = store.identity_key(simulate.identity(plan.cfg, c.stratum, c.n, c.p))
        got = store.identity_key(
            json.loads((theirs / "condition.json").read_text(encoding="utf-8"))
        )
        if mine != got:
            keys = sorted(k for k in set(mine) | set(got) if mine.get(k) != got.get(k))
            out.append(
                f'"same_circuits_as": {c.describe()} is not the circuits of {other}: its '
                f"{', '.join(keys)} differ"
            )
    more = len(out) - 5
    return out[:5] + ([f"... and {more} more conditions"] if more > 0 else [])


def _graphs_of(path: Path) -> list[np.ndarray]:
    with np.load(path) as z:
        ptr, edges = z["ptr"], z["edges"]
    return [edges[ptr[i] : ptr[i + 1]] for i in range(len(ptr) - 1)]


def check(plan) -> dict:
    """The full check (module docstring) of the plan's conditions against the other study's folder."""
    cfg = plan.cfg
    other = other_data(cfg)
    report: dict = {
        "other": str(other),
        "conditions_shared": 0,
        "graphs_compared": 0,
        "rows_compared": 0,
        "mismatches": identity_problems(plan),
    }
    seen = set()
    for c, theirs in _shared(plan):
        report["conditions_shared"] += 1
        key = (c.n, c.stratum.key)
        cache = other / "graphs" / f"n{c.n:04d}_{c.stratum.tag}.npz"
        if key not in seen and cache.exists():
            seen.add(key)
            theirs_g = _graphs_of(cache)
            mine_g = simulate.graphs(cfg, c.stratum, c.n, min(len(theirs_g), plan_graphs(c)))
            for g, e in enumerate(mine_g):
                report["graphs_compared"] += 1
                if not np.array_equal(e, theirs_g[g]):
                    report["mismatches"].append(f"{c.describe()}: graph {g} differs edge for edge")
                    break
        if not store.segments(c.folder):
            continue
        a = store.read(c.folder)
        b = store.read(theirs)
        index = {(int(g), int(cc)): i for i, (g, cc) in enumerate(zip(b["g"], b["c"], strict=True))}
        for i, (g, cc) in enumerate(zip(a["g"], a["c"], strict=True)):
            j = index.get((int(g), int(cc)))
            if j is None:
                continue
            report["rows_compared"] += 1
            t = min(int(a["to"][i]), int(b["to"][j]))
            fa = simulate._truncate(a["first_passage"][i], t)
            fb = simulate._truncate(b["first_passage"][j], t)
            if not np.array_equal(fa, fb) or min(int(a["final_layer"][i]), t) != min(
                int(b["final_layer"][j]), t
            ):
                report["mismatches"].append(
                    f"{c.describe()}: row (g, c) = ({g}, {cc}) has other first passages over 0..{t}"
                )
                break
    report["ok"] = not report["mismatches"]
    return report


def plan_graphs(c) -> int:
    """How many graphs a condition's rows reach (the largest g of its target, plus one)."""
    return max((g for g, _ in c.target), default=-1) + 1
