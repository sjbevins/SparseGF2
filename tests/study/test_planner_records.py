"""The planner with the other observables of "record" (N_log, I(i:R), first touches) and the capped contiguous
distance: what a larger depth extends, what a new observable or a larger cap records again, and what is kept."""

import copy
import json

import numpy as np
import pytest

from sparsegf2.study import config as config_mod
from sparsegf2.study import derive, planner, run, simulate, store
from sparsegf2.study import engine as engine_mod

ALL = [
    "k",
    {"name": "d_cont", "cap": 2},
    "N_log",
    {"name": "site_information", "depths": [0, 3, 10, 30]},
    "first_touch",
]
BASE = {
    "study": "rec",
    "betas": {"list": ["0", "1"]},
    "sampling": {"mode": "direct", "graphs_per_beta": 8},
    "sizes": [16],
    "rates": {"list": ["0.05", "0.2"]},
    "depth": 40,
    "record": ALL,
    "run": {"chunk": 5},
}
RULE = {"stop_at_distance": {"at_least": 2, "not_before": 12}}


def _raw(data: str, rule=False, **changes) -> dict:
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


def _config(tmp_path, data: str, rule=False, **changes) -> dict:
    name = f"config-{data}-{len(changes)}-{rule}"
    return config_mod.load(_write(tmp_path, name, _raw(data, rule, **changes)))


def _run(cfg) -> planner.Plan:
    plan = planner.make(cfg)
    assert not plan.problems, plan.problems
    eng = engine_mod.record()
    planner.write_study(plan, eng)
    for c in plan.conditions:
        if not c.done:
            simulate.execute(cfg, c, eng, threads=2)
    return planner.make(cfg)


def _stored(cond, T: int) -> dict:
    """(g, c) -> what is stored of the row: first passages, final layer, stopped, known, d0, N_log over 0..T, first
    touches, I(i:R) at the stored site layers."""
    s = store.read(cond.folder, want_dcont=True, want_nlog=True, want_touch=True, want_sites=True)
    rows = len(s["g"])
    d = (
        store.dcont_dense(s["dcont_row"], s["dcont_start"], s["dcont_value"], rows, T)
        if s["dcont"]
        else None
    )
    nl = (
        store.runs_dense(s["nlog_row"], s["nlog_start"], s["nlog_value"], rows, T)
        if s["nlog"]
        else None
    )
    out = {}
    for i, (g, c) in enumerate(zip(s["g"], s["c"], strict=True)):
        out[(int(g), int(c))] = {
            "fp": s["first_passage"][i],
            "final": int(s["final_layer"][i]),
            "stopped": bool(s["stopped"][i]),
            "d": None if d is None else d[i],
            "nlog": None if nl is None else nl[i],
            "touch": s["first_touch"][i] if s["touch"] else None,
            "sites": {L: s["site_information"][i, b] for b, L in enumerate(s["site_layers"])},
        }
    return out


@pytest.fixture(params=[False, True], ids=["no-rule", "rule"])
def rule(request):
    return request.param


def test_a_site_layer_beyond_the_depth_is_refused(tmp_path):
    path = _write(
        tmp_path,
        "late",
        _raw(
            "d",
            depth={"table": {"0": {"16": 40}, "1": {"16": 20}}},
            record=["k", {"name": "site_information", "depths": [8, 30]}],
        ),
    )
    plan = planner.make(config_mod.load(path), scan=False)
    assert plan.problems == [
        '"record" site_information: depth(s) 30 at n = 16 (beta=1) lie beyond its depth T = 20: '
        'lower them, or raise "depth"'
    ]
    lines: list[str] = []
    assert run.run(config_mod.load(path), out=lines.append) == 2
    assert lines == plan.problems


def test_an_engine_without_the_observables_is_refused(tmp_path, monkeypatch):
    from sparsegf2 import mipt

    path = _write(tmp_path, "c", _raw("d"))
    monkeypatch.delattr(mipt, "logical_sites")
    why = simulate.records_missing(config_mod.load(path))
    assert why and why.startswith(
        '"record" asks for N_log (mipt.logical_sites), which the installed SparseGF2'
    )
    assert why in planner.make(config_mod.load(path)).problems
    lines: list[str] = []
    assert run.run(config_mod.load(path), out=lines.append) == 2 and why in lines
    plain = _write(tmp_path, "plain", _raw("d", record=["k", "first_touch"]))
    assert why not in planner.make(config_mod.load(plain), scan=False).problems


def test_a_larger_depth_extends_the_records_as_a_fresh_run(tmp_path, rule):
    shallow = _config(
        tmp_path,
        "grown",
        rule,
        depth=20,
        record=[*ALL[:3], {"name": "site_information", "depths": [0, 3, 10]}, "first_touch"],
    )
    _run(shallow)
    deep = _config(
        tmp_path, "grown", rule
    )  # layer 30 too, beyond the stored segments: rows are extended
    plan = planner.make(deep)
    assert any(c.extend for c in plan.conditions) and not any(c.rerecord for c in plan.conditions)
    grown = _run(deep)
    fresh = _run(_config(tmp_path, "fresh", rule))
    layers_30 = 0  # rows known at layer 30 that had not purified by layer 20: their values came from extensions
    for c in grown.conditions:
        a, b = _stored(c, c.T), _stored(fresh.condition(c.n, c.stratum.key, c.p), c.T)
        assert a.keys() == b.keys()
        for r in a:
            x, y = a[r], b[r]
            assert x["final"] == y["final"] and x["stopped"] == y["stopped"]
            assert np.array_equal(x["fp"], y["fp"])
            f = x["final"]
            assert np.array_equal(x["nlog"][: f + 1], y["nlog"][: f + 1])
            assert np.array_equal(x["touch"], y["touch"])
            for L in (0, 3, 10, 30):
                assert np.array_equal(x["sites"][L], y["sites"][L]), (r, L)
            layers_30 += int(x["sites"][30][0] != store.UNKNOWN_SITE and not 0 <= x["fp"][0] <= 20)
    assert layers_30


def test_a_new_observable_rerecords_and_keeps_what_is_stored(tmp_path):
    cfg = _config(tmp_path, "d", record=["k", {"name": "d_cont", "cap": 2}])
    _run(cfg)
    # N_log and first touches asked, d_cont no longer: every condition recorded again, d_cont kept
    more = _config(tmp_path, "d", record=["k", "N_log", "first_touch"])
    plan = planner.make(more)
    assert all(c.rerecord == ["N_log", "first_touch"] for c in plan.conditions)
    assert all(c.record == simulate.Record(True, 2, True, (), True) for c in plan.conditions)
    _run(more)
    # a site layer inside the stored layers rerecords again (keeping N_log, touches, d_cont); one beyond would not
    sites = _config(tmp_path, "d", record=["k", {"name": "site_information", "depths": [5]}])
    plan = planner.make(sites)
    assert all(
        c.rerecord == ["site_information"]
        and c.record == simulate.Record(True, 2, True, (5,), True)
        for c in plan.conditions
    )
    _run(sites)
    full = [
        "k",
        {"name": "d_cont", "cap": 2},
        "N_log",
        {"name": "site_information", "depths": [5]},
        "first_touch",
    ]
    fresh = _run(_config(tmp_path, "fresh", record=full))
    done = planner.make(sites)
    assert all(c.done for c in done.conditions)
    for c in done.conditions:
        s = store.read(c.folder)
        assert s["dcont"] and s["dcont_cap"] == 2 and s["nlog"] and s["touch"]
        assert s["site_layers"] == [5]
        a, b = _stored(c, c.T), _stored(fresh.condition(c.n, c.stratum.key, c.p), c.T)
        for r in a:
            assert np.array_equal(a[r]["nlog"], b[r]["nlog"]) and np.array_equal(
                a[r]["d"], b[r]["d"]
            )
            assert np.array_equal(a[r]["touch"], b[r]["touch"])
            assert np.array_equal(a[r]["sites"][5], b[r]["sites"][5])
    deeper = _config(
        tmp_path, "d", depth=60, record=["k", {"name": "site_information", "depths": [5, 50]}]
    )
    assert not any(
        c.rerecord for c in planner.make(deeper).conditions
    )  # layer 50 comes with the extensions


# the capped contiguous distance ------------------------------------------------------------------------------------

CAP = {
    "study": "cap",
    "location": {"data": "data"},
    "betas": {"list": ["1"]},
    "sampling": {"mode": "direct", "graphs_per_beta": 6},
    "sizes": [16],
    "rates": {"list": ["0.05", "0.1", "0.2", "0.3"]},
    "depth": {"scaling": "const", "coefficient": 24},
    "record": ["k", "d_cont"],
}
CAPPED = ["k", {"name": "d_cont", "cap": 2}]


def _cap_config(tmp_path, name: str, **changes) -> dict:
    return config_mod.load(_write(tmp_path, name, copy.deepcopy(CAP) | changes))


def _dcont(cond) -> np.ndarray:
    s = store.read(cond.folder, want_dcont=True)
    return store.dcont_dense(
        s["dcont_row"], s["dcont_start"], s["dcont_value"], len(s["g"]), cond.T
    )


def _headers(cond) -> list:
    return [store.read_segment(p, want_dcont=False)[1] for p in store.segments(cond.folder)]


def test_a_capped_run_stores_the_full_distance_capped_and_keeps_full_data_full(tmp_path):
    _run(_cap_config(tmp_path, "full"))
    capped = _cap_config(tmp_path, "capped", sizes=[16, 24], record=CAPPED)
    pc = _run(capped)
    fresh = _cap_config(tmp_path, "fresh", sizes=[24], location={"data": "fresh"})
    pf = _run(fresh)
    assert all(c.done for c in pc.conditions)
    reached = set()
    for c in pc.conditions:
        caps = {h["dcont_cap"] for h in _headers(c)}
        if c.n == 16:
            assert caps == {None} and store.read(c.folder)["dcont_cap"] is None  # never downgraded
            continue
        assert caps == {2} and store.read(c.folder)["dcont_cap"] == 2
        f = pf.condition(c.n, c.stratum.key, c.p)
        s, sf = store.read(c.folder), store.read(f.folder)
        assert s["g"].tolist() == sf["g"].tolist() and s["c"].tolist() == sf["c"].tolist()
        d, ref = _dcont(c), _dcont(f)
        assert np.array_equal(d, np.minimum(ref, 2))
        reached |= set(np.unique(ref).tolist())
        with pytest.raises(store.Capped, match="stored capped at 2"):
            store.require(store.read(c.folder, want_dcont=True), c.folder)
        with pytest.raises(store.Capped, match="stored capped at 2"):
            store.require(store.read(c.folder, want_dcont=True), c.folder, at_least=3)
        store.require(store.read(c.folder, want_dcont=True), c.folder, at_least=2)
        sums = derive.load(pc.data, c.folder, c.n, len(c.target), 1)
        derive.at(sums, "k_sum", c.T)
        with pytest.raises(store.Capped, match="its mean needs the full distance"):
            derive.at(sums, "d_sum", c.T)
    assert {0, 1, 2} <= reached and max(
        reached
    ) >= 3  # values below, at and above the cap were capped


def test_a_full_record_rerecords_capped_conditions_and_extensions_check_the_cap(tmp_path):
    shallow = {"scaling": "const", "coefficient": 12}
    _run(_cap_config(tmp_path, "capped", record=CAPPED, depth=shallow))
    # deeper, still capped: the stored rows are extended (their rerun checked against what is stored)
    deeper = _cap_config(tmp_path, "capped", record=CAPPED)
    plan = planner.make(deeper)
    assert any(c.extend for c in plan.conditions) and not any(c.rerecord for c in plan.conditions)
    _run(deeper)
    # a larger cap than the stored one rerecords; the same cap does not
    cap3 = _cap_config(tmp_path, "capped", record=["k", {"name": "d_cont", "cap": 3}])
    assert all(c.rerecord == ["d_cont"] for c in planner.make(cap3).conditions)
    assert all(c.done for c in planner.make(deeper).conditions)
    # a full record over capped data: every condition is recorded again, in full
    full = _cap_config(tmp_path, "capped")
    assert all(c.rerecord == ["d_cont"] for c in planner.make(full).conditions)
    pa = _run(full)
    pf = _run(_cap_config(tmp_path, "fresh", location={"data": "fresh"}))
    for c in pa.conditions:
        f = pf.condition(c.n, c.stratum.key, c.p)
        assert store.read(c.folder)["dcont_cap"] is None
        assert np.array_equal(_dcont(c), _dcont(f))
    # full data answers any cap: nothing to rerecord
    assert all(c.done for c in planner.make(cap3).conditions)


# engines -----------------------------------------------------------------------------------------------------------


def test_run_refuses_another_engine_until_it_is_adopted(tmp_path, monkeypatch):
    cfg = _cap_config(tmp_path, "c", sizes=[16])
    plan = _run(cfg)
    real = engine_mod.record()
    assert run.check_engine(plan, real) is None
    fake = json.loads(json.dumps(real)) | {"id": "feedfacefeedface"}
    monkeypatch.setattr(engine_mod, "record", lambda: json.loads(json.dumps(fake)))
    more = _cap_config(tmp_path, "c", sizes=[16, 24])
    plan = planner.make(more)
    lines: list[str] = []
    assert run.run(more, out=lines.append) == 2
    assert "PROBLEM: the data folder" in lines[0] and "feedfacefeedface" in lines[0]
    assert real["id"] in lines[0] and "study verify c.json --adopt" in lines[0]
    assert run.accepted_engines(plan) == {real["id"]}
    # an adopted engine is accepted
    record = {"adopted": [{"id": fake["id"]}]}
    path = plan.data / "resolved" / run.ENGINES_FILE
    path.write_text(json.dumps(record), encoding="utf-8")
    assert run.accepted_engines(plan) == {real["id"], fake["id"]}
    assert run.check_engine(plan, fake) is None
    # a stored condition with work made by an unaccepted engine is refused too
    cond = next(c for c in plan.conditions if c.engines)
    cond.engines = {"deadbeefdeadbeef"}
    cond.new_rows = [(99, 0)]
    assert "PROBLEM" in (run.check_engine(plan, fake) or "")
