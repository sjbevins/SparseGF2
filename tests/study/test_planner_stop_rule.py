"""The planner with the stop rule: a depth and a rule per (n, beta), rows that equal the run without the rule up to their
stop, extensions of only the rows the rule did not end, a condition that keeps its rule, and the refusals."""

import copy
import json

import numpy as np
import pytest

from sparsegf2.study import config as config_mod
from sparsegf2.study import engine as engine_mod
from sparsegf2.study import planner, run, simulate, store

CAPPED = ["k", {"name": "d_cont", "cap": 2}]
DEPTH = {"table": {"0": {"16": 90, "24": 70}, "1": {"16": 60}}, "default": 50}
H1 = {"table": {"0": {"16": 12, "24": 0}, "1": {"16": 30}}, "default": 6}
BASE = {
    "study": "stop",
    "betas": {"list": ["0", "1"]},
    "sampling": {"mode": "direct", "graphs_per_beta": 10},
    "sizes": [16, 24],
    "rates": {"list": ["0.05", "0.15"]},
    "depth": DEPTH,
    "record": CAPPED,
}
RULE = {"stop_at_distance": {"at_least": 2, "not_before": H1}}


def _raw(data: str, rule=True, **changes) -> dict:
    raw = copy.deepcopy(BASE) | {"location": {"data": data}}
    if rule:
        raw["circuit"] = copy.deepcopy(RULE)
    for k, v in changes.items():
        raw[k] = v
    return raw


def _write(tmp_path, name: str, raw: dict) -> str:
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return str(path)


def _config(tmp_path, data: str, rule=True, **changes) -> dict:
    return config_mod.load(_write(tmp_path, f"config-{data}", _raw(data, rule, **changes)))


def _run(cfg) -> planner.Plan:
    plan = planner.make(cfg)
    assert not plan.problems, plan.problems
    eng = engine_mod.record()
    planner.write_study(plan, eng)
    for c in plan.conditions:
        if not c.done:
            simulate.execute(cfg, c, eng, threads=2)
    return planner.make(cfg)


def _rows(cond, T: int) -> dict:
    """(g, c) -> (first passages, final layer, d0 over 0..T as stored, stopped, known)."""
    s = store.read(cond.folder, want_dcont=True)
    d = store.dcont_dense(s["dcont_row"], s["dcont_start"], s["dcont_value"], len(s["g"]), T)
    return {
        (int(g), int(c)): (
            s["first_passage"][i],
            int(s["final_layer"][i]),
            d[i],
            bool(s["stopped"][i]),
            int(s["known"][i]),
        )
        for i, (g, c) in enumerate(zip(s["g"], s["c"], strict=True))
    }


def _expected_stop(fp, d, T: int, H1: int) -> int | None:
    """Where the rule ends a row of the run without it (first passages fp, d0 over 0..T): L = max(H1, T_ex), T_ex the
    first layer with k > 0 and d_cont >= 2, if L <= T and the row still holds a code at L; else None."""
    k = store.k_of(fp[None, :], T)[0]
    hit = np.flatnonzero((k > 0) & (d >= 2))
    if not len(hit):
        return None
    L = max(H1, int(hit[0]))
    return L if L <= T and k[L] > 0 else None


def test_a_depth_table_resolves_per_beta_and_size():
    cfg = config_mod.check(_raw("d"))
    plan = planner.make(cfg, scan=False)
    assert plan.depth.by_stratum == {(16, "0"): 90, (16, "1"): 60, (24, "0"): 70, (24, "1"): 50}
    assert {k: v["not_before"] for k, v in plan.stops.items()} == {
        (16, "0"): 12,
        (16, "1"): 30,
        (24, "0"): 0,
        (24, "1"): 6,
    }
    assert {(c.n, c.stratum.key): c.T for c in plan.conditions} == plan.depth.by_stratum
    assert plan.horizon(24, "1") == 50 and plan.stop(16, "0") == {"at_least": 2, "not_before": 12}
    with pytest.raises(ValueError, match="the depth at n = 16 depends on beta"):
        plan.depth[16]
    assert planner.by_size(plan, plan.depth.by_stratum) == {
        "16": {"0": 90, "1": 60},
        "24": {"0": 70, "1": 50},
    }
    same = planner.make(
        config_mod.check(_raw("d", depth={"table": {"1.0": {"16": 40}}, "default": 40})), scan=False
    )
    assert same.depth[16] == 40 and same.depth[24] == 40  # "1.0" names beta = 1
    assert [plan.depth_at(16, pt) for pt in plan.points] == [90, 60]
    assert same.depth_at(16, same.points[0]) == 40
    with pytest.raises(ValueError, match='no depth for n = 16 .* no "default"'):
        config_mod.depth({"table": {"1": {"24": 3}}}, 16, plan.points[1])


def test_rule_rows_equal_the_run_without_it_up_to_their_stop(tmp_path):
    ruled = _run(_config(tmp_path, "ruled"))
    plain = _run(_config(tmp_path, "plain", rule=False))
    counts = {"stopped": 0, "at_H1": 0, "at_T_ex": 0, "at_T": 0, "unchanged": 0}
    for c in ruled.conditions:
        b = plain.condition(c.n, c.stratum.key, c.p)
        H = c.stop["not_before"]
        held = json.loads((c.folder / "condition.json").read_text(encoding="utf-8"))
        assert c.done and held["circuit"]["stop_at_distance"] == {"at_least": 2, "not_before": H}
        plain_identity = json.loads((b.folder / "condition.json").read_text(encoding="utf-8"))
        assert "stop_at_distance" not in plain_identity["circuit"]
        rows, base = _rows(c, c.T), _rows(b, b.T)
        assert rows.keys() == base.keys()
        for r, (fp, final, d, stopped, known) in rows.items():
            bfp, bfinal, bd, bstopped, _ = base[r]
            assert not bstopped
            L = _expected_stop(bfp, bd, c.T, H)
            if L is None:  # purified first, or the rule never met by T: exactly the run without it
                counts["unchanged"] += 1
                assert not stopped and final == bfinal and np.array_equal(fp, bfp)
                assert np.array_equal(d, bd)
                continue
            counts["stopped"] += 1
            counts["at_H1" if L == H else "at_T" if L == c.T else "at_T_ex"] += 1
            assert stopped and final == L and known == L
            assert np.array_equal(fp, np.where(bfp > L, -1, bfp))
            assert np.array_equal(d[: L + 1], bd[: L + 1]) and np.all(d[L:] == d[L])
        assert c.stopped == sum(v[3] for v in rows.values())
        unstopped = [v[1] for v in rows.values() if not v[3] and v[0][0] < 0]
        assert c.known_to == min([v[4] for v in rows.values() if v[0][0] < 0], default=None)
        assert all(f == c.T for f in unstopped)
    assert (
        counts["stopped"] > 20 and counts["at_H1"] and counts["at_T_ex"] and counts["unchanged"]
    ), counts
    assert planner.summary(ruled)["rows_stopped_on_rule"] == counts["stopped"]


def test_a_larger_depth_continues_only_rows_censored_without_the_rule(tmp_path):
    shallow = {"table": {"0": {"16": 14, "24": 10}, "1": {"16": 20}}, "default": 8}
    _run(_config(tmp_path, "grown", depth=shallow))
    before = planner.make(_config(tmp_path, "grown", depth=shallow))
    plan = planner.make(_config(tmp_path, "grown"))
    extended = 0
    for c in plan.conditions:
        s = store.read(c.folder)
        censored = {
            (int(g), int(cc))
            for g, cc, pur, st in zip(s["g"], s["c"], s["purified"], s["stopped"], strict=True)
            if not pur and not st
        }
        assert {
            r for rows in c.extend.values() for r in rows
        } == censored  # never a purified or stopped row
        assert c.stopped == before.condition(c.n, c.stratum.key, c.p).stopped
        extended += len(censored)
    assert extended and any(c.stopped for c in plan.conditions)
    grown = _run(_config(tmp_path, "grown"))
    fresh = _run(_config(tmp_path, "fresh"))
    for c in grown.conditions:
        f = fresh.condition(c.n, c.stratum.key, c.p)
        assert c.done and c.stopped == f.stopped
        a, b = _rows(c, c.T), _rows(f, f.T)
        assert a.keys() == b.keys()
        for r in a:
            fa, fb = a[r], b[r]
            assert np.array_equal(fa[0], fb[0]) and fa[1:2] + fa[3:] == fb[1:2] + fb[3:], (
                c.describe(),
                r,
            )
            assert np.array_equal(fa[2][: fa[1] + 1], fb[2][: fb[1] + 1])
    assert all(c.done for c in planner.make(_config(tmp_path, "grown")).conditions)
    # a smaller depth needs nothing
    assert all(c.done for c in planner.make(_config(tmp_path, "grown", depth=shallow)).conditions)


def test_a_condition_keeps_its_rule(tmp_path):
    small = {"sizes": [16], "sampling": {"mode": "direct", "graphs_per_beta": 4}}
    _run(_config(tmp_path, "d", **small))
    other = copy.deepcopy(RULE)
    other["stop_at_distance"]["not_before"] = 7
    for changes in ({"circuit": other}, {"circuit": {}}):
        plan = planner.make(_config(tmp_path, "d", **small, **changes))
        assert plan.problems and all("a condition keeps its rule" in p for p in plan.problems)
        assert "location.data" in plan.problems[0]
    # `run` refuses, before anything is written
    assert (
        run.run(config_mod.load(_write(tmp_path, "changed", _raw("d", sizes=[16], circuit=other))))
        == 2
    )
    # a size the folder does not hold yet takes the rule as configured
    plan = planner.make(
        _config(tmp_path, "d", sizes=[16, 24], sampling={"mode": "direct", "graphs_per_beta": 4})
    )
    assert not plan.problems


def test_an_engine_without_the_rule_is_refused(tmp_path, monkeypatch):
    path = _write(tmp_path, "c", _raw("d", sizes=[16]))
    monkeypatch.setattr(simulate, "stop_rule_missing", lambda: "this SparseGF2 lacks the stop rule")
    assert "this SparseGF2 lacks the stop rule" in planner.make(config_mod.load(path)).problems
    lines: list[str] = []
    assert run.run(config_mod.load(path), out=lines.append) == 2
    assert lines == ["this SparseGF2 lacks the stop rule"]
    plain = _write(tmp_path, "plain", _raw("d", rule=False, sizes=[16]))
    assert not planner.make(config_mod.load(plain), scan=False).problems


def test_a_row_that_meets_the_rule_at_the_horizon_is_complete(tmp_path):
    small = {"sizes": [16], "betas": {"list": ["1"]}, "rates": {"list": ["0.05"]}}
    plain = _run(_config(tmp_path, "plain", rule=False, depth=60, **small)).conditions[0]
    first = []
    for fp, _, d, _, _ in _rows(plain, 60).values():
        L = _expected_stop(fp, d, 60, 0)
        if L is not None:
            first.append(L)
    T = min(
        first
    )  # some row first has d_cont >= 2 at T: run to depth T, the engine just reaches its last layer
    rule = {"stop_at_distance": {"not_before": 0}}
    ruled = _run(_config(tmp_path, "ruled", depth=T, circuit=rule, **small))
    c = ruled.conditions[0]
    s = store.read(c.folder)
    at_T = s["stopped"] & (s["final_layer"] == T)
    assert at_T.sum() == first.count(T) > 0 and c.stopped == int(s["stopped"].sum())
    deeper = planner.make(_config(tmp_path, "ruled", depth=60, circuit=rule, **small)).conditions[0]
    continued = {r for rows in deeper.extend.values() for r in rows}
    ended = {(int(g), int(cc)) for g, cc in zip(s["g"][at_T], s["c"][at_T], strict=True)}
    assert not continued & ended
    assert len(continued) == int((~s["purified"] & ~s["stopped"]).sum())
