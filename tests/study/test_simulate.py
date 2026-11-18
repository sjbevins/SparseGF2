"""The simulation of a condition: what is stored against the engine's own arrays (with and without the stop rule),
the circuit the builder hands the simulator, extensions, rerecords, the checks of reruns, the audits, the graph cache,
and the refusals of an installed SparseGF2 that lacks an observable."""

import dataclasses
import multiprocessing

import numpy as np
import pytest
from _conditions import ALL, ENGINE, Cond, fresh, make_config, point, run

from sparsegf2.study import config, simulate, store

BETAS = ("0", "1")
RATES = ("0.05", "0.2")


def _stored(cond: Cond, T: int) -> dict:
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
            "known": int(s["known"][i]),
            "d": None if d is None else d[i],
            "nlog": None if nl is None else nl[i],
            "touch": s["first_touch"][i] if s["touch"] else None,
            "sites": {L: s["site_information"][i, b] for b, L in enumerate(s["site_layers"])},
        }
    return out


def _engine_rows(cond: Cond, rows: list, T: int) -> dict:
    """The engine's arrays for the rows, from a MonitoredCircuit built here (not by build_circuit): (g, c) -> final
    layer, logical_sites (every layer), first_touch, site_information {layer: values}, bare counts."""
    from sparsegf2 import mipt

    cfg = cond.cfg
    stop = cfg["circuit"]["stop_at_distance"]
    rule = (
        {}
        if stop is None
        else {"stop_when_distance": 2, "stop_not_before": cond.stop["not_before"]}
    )
    layers = [L for L in config.site_depths(cfg, cond.n) if L <= T]
    edges = simulate.graphs(cfg, cond.stratum, cond.n, max(g for g, _ in rows) + 1)
    mc = mipt.MonitoredCircuit(
        num_system=cond.n,
        edges=edges,
        layers=T,
        measurement_rate=float(store.p_float(cond.p)),
        schedule="random_edges",
        gates_per_layer=cond.n // 2,
        reference="purification",
        checkpoints="every_layer",
        periodic=True,
        random_orientation=False,
        stop_when_purified=True,
        circuits_per_graph=store.STRIDE,
        probes=[
            mipt.contiguous_distance(cap=2),
            mipt.logical_sites(),
            mipt.site_information(checkpoints=layers),
        ],
        record_first_touch=True,
        **rule,
    )
    seed = list(cond.stratum.run_seed(cond.n, cfg["seeds"]["circuit"], cfg["seeds"]["measurement"]))
    res = mc.run(indices=[g * store.STRIDE + c for g, c in rows], seed=seed, num_threads=2)
    sites = np.asarray(res.values["site_information"]).reshape(len(rows), len(layers), cond.n)
    return {
        r: {
            "final": int(res.final_layer[j]),
            "nlog": np.asarray(res.values["logical_sites"])[j],
            "touch": np.asarray(res.first_touch)[j],
            "sites": {L: sites[j, b] for b, L in enumerate(layers)},
            "bare": res.bare_counts()[1][j],
        }
        for j, r in enumerate(rows)
    }


def _run_all(cfg, circuits: int = 1, graphs: int = 8) -> list:
    conds = [fresh(cfg, b, p, graphs, circuits) for b in BETAS for p in RATES]
    for c in conds:
        run(c)
    return conds


# what is stored ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("rule", [False, True])
def test_the_stored_records_are_the_engines_arrays(tmp_path, rule):
    cfg = make_config(tmp_path, rule, record=ALL)
    seen = {
        "stopped": 0,
        "purified": 0,
        "nlog_positive": 0,
        "last_touch": 0,
        "unknown_sites": 0,
        "site_values": set(),
    }
    for c in _run_all(cfg):
        rows = _stored(c, c.T)
        eng = _engine_rows(c, sorted(rows), c.T)
        for r, st in rows.items():
            e = eng[r]
            f = st["final"]
            assert f == e["final"]
            assert np.array_equal(
                st["nlog"][: f + 1], e["nlog"][: f + 1]
            )  # every layer the row was simulated to
            if st["fp"][0] >= 0:  # purified: N_log = 0 for good
                seen["purified"] += 1
                assert np.all(st["nlog"][f:] == 0)
            if st[
                "stopped"
            ]:  # after a rule stop the stored runs hold the stop layer's value; the engine has NaN
                seen["stopped"] += 1
                assert np.all(st["nlog"][f:] == st["nlog"][f]) and np.all(
                    np.isnan(e["nlog"][f + 1 :])
                )
            assert np.array_equal(st["touch"], e["touch"])
            seen["last_touch"] = max(seen["last_touch"], int(st["touch"].max()))
            for L, v in st["sites"].items():
                w = e["sites"][L]
                if np.isnan(w).any():  # after a rule stop: unknown
                    assert np.isnan(w).all() and f < L and np.all(v == store.UNKNOWN_SITE)
                    seen["unknown_sites"] += 1
                else:
                    assert np.array_equal(v, w.astype(np.uint8))
                    seen["site_values"] |= set(np.unique(v).tolist())
                    if f >= L:  # the count of qubits with I(i:R) > 0 is N_log
                        assert int((v > 0).sum()) == st["nlog"][L]
            # d_cont >= 2 exactly when k > 0 and N_log = 0, wherever known
            k = store.k_of(st["fp"][None, :], c.T)[0]
            assert np.array_equal(((k > 0) & (st["nlog"] == 0))[: f + 1], (st["d"] >= 2)[: f + 1])
            bare = store.bare_counts(st["touch"][None, :], c.T)[0]
            known = store.bare_known(bare[None, :], [f])[0]
            assert np.array_equal(bare[known], e["bare"][known]) and np.all(
                np.isnan(e["bare"][~known])
            )
            seen["nlog_positive"] += int((st["nlog"] > 0).any())
    assert seen["purified"] and seen["nlog_positive"] and seen["last_touch"] >= 3, seen
    assert seen["site_values"] == {0, 1, 2}, seen
    if rule:
        assert seen["stopped"] and seen["unknown_sites"], seen


def test_rule_rows_equal_the_run_without_it_up_to_their_stop(tmp_path):
    ruled = _run_all(make_config(tmp_path / "ruled", True))
    plain = _run_all(make_config(tmp_path / "plain", False))
    counts = {"stopped": 0, "unchanged": 0}
    for c, b in zip(ruled, plain, strict=True):
        H = c.stop["not_before"]
        rows, base = _stored(c, c.T), _stored(b, b.T)
        assert rows.keys() == base.keys()
        for r, st in rows.items():
            bs = base[r]
            assert not bs["stopped"]
            k = store.k_of(bs["fp"][None, :], c.T)[0]
            hit = np.flatnonzero((k > 0) & (bs["d"] >= 2))
            L = None
            if len(hit):
                L = max(H, int(hit[0]))
                L = L if L <= c.T and k[L] > 0 else None
            if L is None:  # purified first, or the rule never met by T: exactly the run without it
                counts["unchanged"] += 1
                assert (
                    not st["stopped"]
                    and st["final"] == bs["final"]
                    and np.array_equal(st["fp"], bs["fp"])
                )
                assert np.array_equal(st["d"], bs["d"])
                continue
            counts["stopped"] += 1
            assert st["stopped"] and st["final"] == L and st["known"] == L
            assert np.array_equal(st["fp"], np.where(bs["fp"] > L, -1, bs["fp"]))
            assert np.array_equal(st["d"][: L + 1], bs["d"][: L + 1]) and np.all(
                st["d"][L:] == st["d"][L]
            )
    assert counts["stopped"] > 5 and counts["unchanged"], counts


def test_a_condition_stores_its_identity_with_the_rule_only_when_there_is_one(tmp_path):
    plain, ruled = make_config(tmp_path / "a"), make_config(tmp_path / "b", True)
    a = simulate.identity(plain, point("1"), 16, "0.05")
    b = simulate.identity(ruled, point("1"), 16, "0.05")
    assert "stop_at_distance" not in a["circuit"] and b["circuit"]["stop_at_distance"] == {
        "at_least": 2,
        "not_before": 12,
    }
    assert (
        a["format"] == "ws-survey/1"
        and a["n"] == 16
        and a["p"] == "0.05"
        and a["circuit"]["gates_per_layer"] == 8
    )
    assert b["circuit"].pop("stop_at_distance") and a == b
    assert a["stratum"] == point("1").record() and a["seeds"] == plain["seeds"]


# extensions and rerecords ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("rule", [False, True])
def test_a_larger_depth_extends_the_records_as_a_fresh_run(tmp_path, rule):
    shallow = make_config(
        tmp_path / "grown",
        rule,
        depth=20,
        record=ALL[:3] + [{"name": "site_information", "depths": [0, 3, 10]}, "first_touch"],
    )
    _run_all(shallow, graphs=6)
    deep = make_config(
        tmp_path / "grown", rule, record=ALL
    )  # layer 30 too, beyond the stored segments
    grown, other = [], make_config(tmp_path / "fresh", rule, record=ALL)
    layers_30 = 0  # rows known at layer 30 that had not purified by layer 20: their values came from extensions
    for b in BETAS:
        for p in RATES:
            cond = fresh(deep, b, p, 6)
            s = store.read(cond.folder)
            held = {(int(g), int(c)): t for g, c, t in zip(s["g"], s["c"], s["to"], strict=True)}
            cond.new_rows = []
            ext = sorted(
                r
                for r, pur, st in zip(held, s["purified"], s["stopped"], strict=True)
                if not pur and not st
            )
            cond.extend = {20: ext}
            assert run(cond)["rows"] == len(ext)
            f = fresh(other, b, p, 6)
            run(f)
            grown.append((cond, f))
    for cond, f in grown:
        a, b = _stored(cond, cond.T), _stored(f, f.T)
        assert a.keys() == b.keys()
        for r in a:
            x, y = a[r], b[r]
            assert (
                x["final"] == y["final"]
                and x["stopped"] == y["stopped"]
                and np.array_equal(x["fp"], y["fp"])
            )
            f_ = x["final"]
            assert np.array_equal(x["nlog"][: f_ + 1], y["nlog"][: f_ + 1]) and np.array_equal(
                x["touch"], y["touch"]
            )
            assert set(x["sites"]) == {0, 3, 10} | ({30} if cond.extend[20] else set())
            for L in x["sites"]:
                assert np.array_equal(x["sites"][L], y["sites"][L]), (r, L)
            if 30 in x["sites"]:
                layers_30 += int(
                    x["sites"][30][0] != store.UNKNOWN_SITE and not 0 <= x["fp"][0] <= 20
                )
    assert layers_30


def test_a_new_observable_rerecords_and_keeps_what_is_stored(tmp_path):
    first = make_config(tmp_path / "d", record=["k", {"name": "d_cont", "cap": 2}])
    conds = _run_all(first, graphs=6)
    # N_log, first touches and I(i:R) at layer 5 asked, d_cont kept: every condition recorded again, nothing dropped
    want = simulate.Record(True, 2, True, (5,), True)
    more = make_config(
        tmp_path / "d", record=["k", {"name": "d_cont", "cap": 2}, "N_log", "first_touch"]
    )
    assert simulate.config_record(more, 16) == simulate.Record(True, 2, True, (), True)
    other = make_config(
        tmp_path / "fresh",
        record=[
            "k",
            {"name": "d_cont", "cap": 2},
            "N_log",
            {"name": "site_information", "depths": [5]},
            "first_touch",
        ],
    )
    for c in conds:
        re = Cond(
            more, c.stratum, c.n, c.p, c.T, target=c.new_rows, rerecord=["N_log"], record=want
        )
        run(re)
        f = fresh(other, c.stratum.key, c.p, 6)
        run(f)
        s = store.read(re.folder)
        assert (
            s["dcont"]
            and s["dcont_cap"] == 2
            and s["nlog"]
            and s["touch"]
            and s["site_layers"] == [5]
        )
        assert not (re.folder.with_name(re.folder.name + ".new")).exists()
        a, b = _stored(re, c.T), _stored(f, c.T)
        for r in a:
            assert np.array_equal(a[r]["nlog"], b[r]["nlog"]) and np.array_equal(
                a[r]["d"], b[r]["d"]
            )
            assert np.array_equal(a[r]["touch"], b[r]["touch"]) and np.array_equal(
                a[r]["sites"][5], b[r]["sites"][5]
            )
            assert np.array_equal(a[r]["fp"], b[r]["fp"]) and a[r]["final"] == b[r]["final"]


def test_a_rerecord_adds_the_missing_rows_and_removes_a_leftover_folder(tmp_path):
    cfg = make_config(tmp_path, record=["k", {"name": "d_cont", "cap": 2}])
    c = fresh(cfg, "1", "0.2", 4)
    run(c)
    leftover = c.folder.with_name(c.folder.name + ".new")
    leftover.mkdir()
    (leftover / "junk").write_text("x")
    c.new_rows, c.target = [], [(g, 0) for g in range(6)]  # two more rows asked
    c.rerecord, c.record = ["N_log"], simulate.Record(True, 2, True, (), False)
    stats = run(c)
    assert stats["rows"] == 6 and not leftover.exists()
    s = store.read(c.folder, want_nlog=True)
    assert s["g"].tolist() == list(range(6)) and s["nlog"]


def _tamper(cond: Cond, key: str, change) -> tuple:
    """Change one stored row's array `key` in the condition's first segment; returns that row's (g, c)."""
    seg = store.segments(cond.folder)[0]
    with np.load(seg) as f:
        z = dict(f)
    i = change(z)
    seg.unlink()
    np.savez(seg, **z)
    return int(z["g"][i]), int(z["c"][i])


@pytest.mark.parametrize(
    "key,what",
    [
        ("nlog_values", "N_log"),
        ("first_touch", "first touches"),
        ("site_information", "I(i:R) at layer 3"),
        ("site_information:unknown", "I(i:R) at layer 3"),
        ("first_passage", "first passages"),
        ("dcont_values", "contiguous distance"),
    ],
)
def test_reruns_are_compared_with_what_is_stored(tmp_path, key, what):
    # "unknown": a stored value the row's segment recorded, overwritten with UNKNOWN_SITE (a reader would count it as
    # I(i:R) > 0); it is caught like any other changed value
    key, _, how = key.partition(":")
    record = ALL[:3] + [{"name": "site_information", "depths": [0, 3, 10]}, "first_touch"]
    cfg = make_config(tmp_path, depth=20, record=record)
    c = fresh(cfg, "1", "0.05", 6)
    run(c)

    def change(z):
        i = int(np.flatnonzero(z["first_passage"][:, 0] < 0)[0])
        if key in ("nlog_values", "dcont_values"):
            z[key][z[key.split("_")[0] + "_ptr"][i]] += 1  # its value at layer 0
        elif key == "first_touch":
            z[key][i, 0] = 19 if z[key][i, 0] != 19 else 18
        elif key == "first_passage":
            z[key][i, 1] = 3
        elif how == "unknown":
            z[key][i, 1, 0] = store.UNKNOWN_SITE  # layer 3, qubit 0
        else:
            z[key][i, 1, 0] = (z[key][i, 1, 0] + 1) % 3  # layer 3, qubit 0
        return i

    r = _tamper(c, key, change)
    deeper = make_config(tmp_path, depth=40, record=record)
    d = fresh(deeper, "1", "0.05", 6)
    s = store.read(d.folder)
    d.new_rows, d.extend = (
        [],
        {
            20: [
                (int(g), int(cc))
                for g, cc, p in zip(s["g"], s["c"], s["purified"], strict=True)
                if not p
            ]
        },
    )
    assert d.extend[20]
    with pytest.raises(
        simulate.Mismatch,
        match="row \\(g, c\\) = " + str(r).replace("(", "\\(").replace(")", "\\)"),
    ) as e:
        simulate.execute(deeper, d, ENGINE, threads=2)
    assert what in str(e.value)


def test_an_extension_of_a_row_that_the_rerun_ends_early_is_refused(tmp_path):
    cfg = make_config(tmp_path, depth=20)
    c = fresh(cfg, "1", "0.2", 6)
    run(c)
    s = store.read(c.folder)
    purified = np.flatnonzero(s["purified"])
    assert len(purified), "need a purified row"
    i = int(purified[np.argmin(s["final_layer"][purified])])
    t_old = int(s["final_layer"][i])
    # claims the row ran on after layer t_old, where it purified: the rerun stops by then
    c.new_rows, c.extend = [], {t_old: [(int(s["g"][i]), int(s["c"][i]))]}
    with pytest.raises(
        simulate.Mismatch, match=f"the rerun stopped by layer {t_old}, where the stored row ran on"
    ):
        simulate.execute(cfg, c, ENGINE, threads=2)


# the circuit ---------------------------------------------------------------------------------------------------


def test_build_circuit_hands_the_simulator_the_configs_circuit(tmp_path):
    cfg = make_config(tmp_path, True, record=ALL)
    edges = simulate.graphs(cfg, point("0"), 16, 2)
    stop = config.stop_rule(cfg, 16, point("0"))
    mc = simulate.build_circuit(cfg, 16, 12, "0.05", edges, True, 2, stop, True, (0, 5), True)
    assert (mc.num_system, mc.layers, mc.measurement_rate, mc.schedule) == (
        16,
        12,
        0.05,
        "random_edges",
    )
    assert (mc.gates_per_layer, mc.reference, mc.checkpoints, mc.periodic) == (
        8,
        "purification",
        "every_layer",
        True,
    )
    assert (
        mc.random_orientation is False
        and mc.stop_when_purified is True
        and mc.circuits_per_graph == store.STRIDE
    )
    assert (mc.stop_when_distance, mc.stop_not_before, mc.record_first_touch) == (2, 12, True)
    assert [p.kind for p in mc.probes] == [
        "contiguous_distance",
        "logical_sites",
        "site_information",
    ]
    plain = simulate.build_circuit(cfg, 16, 12, "0.05", edges, False)
    assert (
        len(plain.probes) == 0 and plain.stop_when_distance is None and not plain.record_first_touch
    )
    with pytest.raises(ValueError, match="record d_cont"):
        simulate.build_circuit(cfg, 16, 12, "0.05", edges, False, None, stop)


def test_record_forms(tmp_path):
    cfg = make_config(tmp_path, record=ALL)
    r = simulate.config_record(cfg, 16)
    assert r == simulate.Record(True, 2, True, (0, 3, 10, 30), True)
    assert simulate.config_record(cfg, 16, None).cap is None
    assert simulate.Record(*(True, 2)) == simulate.Record(
        True, 2, False, (), False
    )  # the 2-tuple of older callers
    plain = make_config(tmp_path, record=["k"])
    assert simulate.config_record(plain, 16) == simulate.Record(False, None, False, (), False)
    cond = Cond(cfg, point("1"), 16, "0.05", 10)
    assert simulate.record_of(cfg, cond) == r
    assert simulate.record_of(cfg, cond).cap == 2
    cond.record = simulate.Record(True, 3)
    assert simulate.record_of(cfg, cond) == simulate.Record(True, 3)
    assert simulate.common_cap(None, None) is None and simulate.common_cap(None, 3) == 3
    assert simulate.common_cap(2, 3) == 2


def test_chunks_without_rows_yield_nothing_and_the_memory_budget_splits_chunks(
    tmp_path, monkeypatch
):
    cfg = make_config(tmp_path, record=ALL)
    assert list(simulate.chunks(cfg, point("1"), 16, "0.05", [], 10)) == []
    rows = [(g, 0) for g in range(6)]
    one = list(simulate.chunks(cfg, point("1"), 16, "0.05", rows, 10, threads=2))
    assert [len(c["rows"]) for c in one] == [5, 1]  # "run": {"chunk": 5}
    assert (
        simulate.rerun(cfg, point("1"), 16, "0.05", rows[:2], 10, threads=2)[0]["rows"] == rows[:2]
    )
    monkeypatch.setattr(simulate, "MEMORY_BUDGET", 1.0)
    tiny = list(simulate.chunks(cfg, point("1"), 16, "0.05", rows, 10, threads=2))
    assert [len(c["rows"]) for c in tiny] == [1] * 6
    assert np.array_equal(
        np.vstack([c["first_passage"] for c in one]), np.vstack([c["first_passage"] for c in tiny])
    )


# the audits and the converters ----------------------------------------------------------------------------------


def test_the_audits_refuse_inconsistent_records():
    rows, T, n = [(0, 0)], 3, 2
    k = np.array([[2, 2, 1, 1]])
    final = np.array([3])
    d0 = np.array([[1, 1, 2, 2]], np.uint16)
    nl = np.array([[2, 2, 0, 0]], np.uint16)
    simulate._audit(
        rows, T, n, k, final, d0, nl, (1,), np.array([[[2, 2]]], np.uint8), np.array([[2, 2]])
    )
    with pytest.raises(RuntimeError, match="d_cont >= 2 differs"):
        simulate._audit(
            rows, T, n, k, final, d0, np.array([[2, 2, 1, 0]], np.uint16), (), None, None
        )
    with pytest.raises(RuntimeError, match="not N_log"):
        simulate._audit(rows, T, n, k, final, d0, nl, (1,), np.array([[[2, 0]]], np.uint8), None)
    with pytest.raises(RuntimeError, match="N_bare"):
        simulate._audit(rows, T, n, k, final, d0, nl, (), None, np.array([[-1, 1]]))
    with pytest.raises(RuntimeError, match="untouched qubit with I"):
        simulate._audit(
            rows,
            T,
            n,
            k,
            final,
            None,
            None,
            (1,),
            np.array([[[1, 2]]], np.uint8),
            np.array([[2, 3]]),
        )
    with pytest.raises(RuntimeError, match="unknown at layer 1"):
        simulate._audit(
            rows, T, n, k, final, None, None, (1,), np.array([[[255, 2]]], np.uint8), None
        )
    with pytest.raises(RuntimeError, match="a first touch outside"):
        simulate._audit(rows, T, n, k, final, None, None, (), None, np.array([[2, 9]]))
    with pytest.raises(RuntimeError, match="I.i:R. > 0 at layer 1, k = 0"):
        simulate._audit(
            rows,
            T,
            n,
            np.array([[2, 0, 0, 0]]),
            final,
            None,
            None,
            (1,),
            np.array([[[2, 0]]], np.uint8),
            None,
        )
    with pytest.raises(RuntimeError, match="known at layer 1 after the row ended"):
        simulate._audit(
            rows, T, n, k, np.array([0]), None, None, (1,), np.array([[[2, 1]]], np.uint8), None
        )
    with pytest.raises(ValueError, match="must be 0 wherever k = 0"):
        simulate.to_nlog(np.array([[1.0, 1.0]]), np.array([[1, 0]]), 2)
    with pytest.raises(ValueError, match="NaN where a value"):
        simulate.to_nlog(np.array([[np.nan, 1.0]]), np.array([[1, 1]]), 2)
    with pytest.raises(ValueError, match="integers in 0..n"):
        simulate.to_nlog(np.array([[3.0, 1.0]]), np.array([[1, 1]]), 2)
    assert simulate.to_nlog(np.array([[2.0, 0.0]]), np.array([[1, 0]]), 2).dtype == np.uint16
    with pytest.raises(ValueError, match="0, 1 or 2"):
        simulate.to_sites(np.array([[[3.0, 0.0]]]), 2)
    s = simulate.to_sites(np.array([[[2.0, np.nan]]]), 2)
    assert s.dtype == np.uint8 and s.tolist() == [[[2, 255]]]


def test_a_row_the_engine_ran_past_its_stop_is_refused():
    T, rule = 10, {"at_least": 2, "not_before": 2}
    d = np.array([[1.0] * 4 + [2.0] * 7, [1.0] * 4 + [2.0] + [np.nan] * 6])
    fp = np.full((2, 3), -1)  # neither purified
    held, stopped = simulate._hold_after_stop(d[1:], fp[1:], np.array([4]), T, rule, [(1, 0)])
    assert stopped.tolist() == [True] and np.all(
        held[0, 4:] == 2
    )  # ended at max(H1, T_ex) = 4: held there
    with pytest.raises(
        RuntimeError, match=r"ended at layer 10, but the rule ends it at max\(H1, T_ex\) = 4"
    ):
        simulate._hold_after_stop(d[:1], fp[:1], np.array([10]), T, rule, [(0, 0)])
    with pytest.raises(RuntimeError, match="stopped at layer 4 without the rule's reason"):
        simulate._hold_after_stop(
            d[1:], fp[1:], np.array([4]), T, {"at_least": 3, "not_before": 0}, [(1, 0)]
        )


# the engine lacks an observable ---------------------------------------------------------------------------------


def test_an_engine_without_the_observables_is_refused(tmp_path, monkeypatch):
    from sparsegf2 import mipt

    cfg = make_config(tmp_path, record=ALL)
    assert (
        simulate.records_missing(cfg) is None
        and simulate.records_missing(make_config(tmp_path, record=["k"])) is None
    )
    monkeypatch.delattr(mipt, "logical_sites")
    why = simulate.records_missing(cfg)
    assert why.startswith(
        '"record" asks for N_log (mipt.logical_sites), which the installed SparseGF2'
    )
    with pytest.raises(NotImplementedError, match="lacks"):
        simulate.build_circuit(cfg, 16, 8, "0.1", [np.array([[0, 1]])], False, nlog=True)
    monkeypatch.delattr(mipt, "site_information")
    assert "site_information (mipt.site_information)" in simulate.records_missing(cfg)
    assert simulate.records_missing(make_config(tmp_path, record=["k", "first_touch"])) is None


def test_an_engine_without_the_rule_is_refused(tmp_path, monkeypatch):
    cfg = make_config(tmp_path, True)
    assert simulate.stop_rule_missing() is None
    monkeypatch.setattr(simulate, "stop_rule_missing", lambda: "this SparseGF2 lacks the stop rule")
    with pytest.raises(NotImplementedError, match="lacks the stop rule"):
        simulate.build_circuit(
            cfg, 16, 8, "0.1", [np.array([[0, 1]])], True, 2, {"at_least": 2, "not_before": 0}
        )


def test_the_missing_messages_name_what_to_change(tmp_path, monkeypatch):
    from sparsegf2 import mipt

    fields = [
        f for f in dataclasses.fields(mipt.MonitoredCircuit) if f.name != "stop_when_distance"
    ]
    monkeypatch.setattr(dataclasses, "fields", lambda cls: fields)
    why = simulate.stop_rule_missing()
    assert why.startswith(
        '"circuit.stop_at_distance" needs a SparseGF2 with MonitoredCircuit(stop_when_distance='
    )
    with pytest.raises(NotImplementedError, match="has neither"):
        simulate.require_stop_rule()
    assert "record_first_touch" in {f.name for f in fields}
    monkeypatch.setattr(
        dataclasses, "fields", lambda cls: [f for f in fields if f.name != "record_first_touch"]
    )
    assert "first_touch (MonitoredCircuit(record_first_touch=))" in simulate._missing(
        False, False, True
    )
    with pytest.raises(NotImplementedError, match="lacks"):
        simulate.require_records(False, False, True)


# the graph cache ------------------------------------------------------------------------------------------------


def test_graphs_are_drawn_once_and_the_cache_extends(tmp_path):
    cfg = make_config(tmp_path)
    p = point("0.3")
    assert simulate.cached_graph_count(cfg, p, 16) == 0
    seen = []
    a = simulate.graphs(cfg, p, 16, 3, on_drawn=seen.append)
    assert len(a) == 3 and sum(seen) == 3 and simulate.cached_graph_count(cfg, p, 16) == 3
    b = simulate.graphs(cfg, p, 16, 5)
    assert simulate.cached_graph_count(cfg, p, 16) == 5
    assert all(np.array_equal(x, y) for x, y in zip(a, b[:3], strict=True))
    assert len(simulate.graph_ms(cfg, p, 16, 4)) == 4
    again = simulate.graphs(cfg, p, 16, 2)  # fewer than the cache holds
    assert len(again) == 2 and np.array_equal(again[1], a[1])
    drawn, ms = p.graph(16, 4, cfg["seeds"]["graph"]).edges, simulate.graph_ms(cfg, p, 16, 5)[4]
    assert np.array_equal(drawn, b[4]) and ms == p.graph(16, 4, cfg["seeds"]["graph"]).attempted_m


def test_drawing_in_a_pool_gives_the_same_graphs(tmp_path, monkeypatch):
    # The pool is a thread pool here: spawning worker processes under the whole suite is slow and, on some
    # machines, stalls; the tasks and their order are what is tested.
    from concurrent import futures

    cfg = make_config(tmp_path)
    p = point("0.3")
    want = simulate.draw_graphs(p, 16, 0, 6, cfg["seeds"]["graph"])
    monkeypatch.setattr(simulate, "PARALLEL_DRAW", 2)
    monkeypatch.setattr(simulate, "PARALLEL_WORK", 1)
    monkeypatch.setattr("os.cpu_count", lambda: 2)
    monkeypatch.setattr(futures, "ProcessPoolExecutor", futures.ThreadPoolExecutor)
    seen = []
    got = simulate.draw_graphs(p, 16, 0, 6, cfg["seeds"]["graph"], on_drawn=seen.append)
    assert sum(seen) == 6 and len(got) == len(want)
    assert all(np.array_equal(a[0], b[0]) and a[1] == b[1] for a, b in zip(got, want, strict=True))
    monkeypatch.setattr(
        multiprocessing.current_process(), "_config", {"daemon": True}
    )  # a daemon draws one by one
    assert multiprocessing.current_process().daemon
    assert len(simulate.draw_graphs(p, 16, 0, 4, cfg["seeds"]["graph"])) == 4


def test_the_cache_is_saved_between_blocks(tmp_path, monkeypatch):
    cfg = make_config(tmp_path)
    p = point("1")
    monkeypatch.setattr(simulate, "BLOCK_WORK", 16 * 2)  # blocks of PARALLEL_DRAW graphs
    monkeypatch.setattr(simulate, "PARALLEL_DRAW", 2)
    monkeypatch.setattr(simulate, "SAVE_EVERY", 0.0)
    assert len(simulate.graphs(cfg, p, 16, 5)) == 5 and simulate.cached_graph_count(cfg, p, 16) == 5
