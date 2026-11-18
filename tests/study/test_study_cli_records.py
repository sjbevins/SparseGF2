"""The command-line parts of the stop rule, the other observables of "record" and the capped contiguous distance:
`check` refuses what this SparseGF2 cannot run or record, `plan` and `status` say what is kept and recorded again,
`--estimate` prices the rule, `verify` compares every stored record (and names what differs), and `verify --adopt`
adopts another engine only after enough identical reruns, writing only resolved/engines.json."""

import copy
import json
import re

import numpy as np
import pytest

from sparsegf2 import cli
from sparsegf2.study import config as config_mod
from sparsegf2.study import engine as engine_mod
from sparsegf2.study import planner, run, simulate, store

CAPPED = ["k", {"name": "d_cont", "cap": 2}]
DEPTH = {"table": {"0": {"16": 90, "24": 70}, "1": {"16": 60}}, "default": 50}
H1 = {"table": {"0": {"16": 12, "24": 0}, "1": {"16": 30}}, "default": 6}
STOP = {
    "study": "stop",
    "betas": {"list": ["0", "1"]},
    "sampling": {"mode": "direct", "graphs_per_beta": 10},
    "sizes": [16, 24],
    "rates": {"list": ["0.05", "0.15"]},
    "depth": DEPTH,
    "record": CAPPED,
    "circuit": {"stop_at_distance": {"at_least": 2, "not_before": H1}},
}
ALL = [
    "k",
    {"name": "d_cont", "cap": 2},
    "N_log",
    {"name": "site_information", "depths": [0, 3, 10, 30]},
    "first_touch",
]
REC = {
    "study": "rec",
    "betas": {"list": ["0", "1"]},
    "sampling": {"mode": "direct", "graphs_per_beta": 8},
    "sizes": [16],
    "rates": {"list": ["0.05", "0.2"]},
    "depth": 40,
    "record": ALL,
    "run": {"chunk": 5},
}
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


def study(*args) -> int:
    return cli.main(["study", *map(str, args)])


def _write(tmp_path, name: str, base: dict, data: str = "d", **changes) -> str:
    raw = copy.deepcopy(base) | {"location": {"data": data}} | changes
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return str(path)


def _tamper(cond, change) -> tuple:
    """Change one stored row in the condition's first segment (change(z) -> the row index); returns its (g, c)."""
    seg = store.segments(cond.folder)[0]
    with np.load(seg) as f:
        z = dict(f)
    i = change(z)
    seg.unlink()
    np.savez(seg, **z)
    return int(z["g"][i]), int(z["c"][i])


# the stop rule ----------------------------------------------------------------------------------------------------


def test_an_engine_without_the_stop_rule_is_refused(tmp_path, monkeypatch, capsys):
    path = _write(tmp_path, "c", STOP, sizes=[16])
    monkeypatch.setattr(simulate, "stop_rule_missing", lambda: "this SparseGF2 lacks the stop rule")
    assert study("check", path, "--json") == 2
    assert json.loads(capsys.readouterr().out)["problems"] == ["this SparseGF2 lacks the stop rule"]
    assert study("check", path) == 2
    assert "this SparseGF2 lacks the stop rule" in capsys.readouterr().out
    assert study("run", path) == 2
    plain = copy.deepcopy(STOP)
    del plain["circuit"]
    assert study("check", _write(tmp_path, "plain", plain, sizes=[16])) == 0


def test_a_condition_keeps_its_rule(tmp_path, capsys):
    small = {"sizes": [16], "sampling": {"mode": "direct", "graphs_per_beta": 4}}
    assert study("run", _write(tmp_path, "c", STOP, **small), "--threads", 2) == 0
    other = {"stop_at_distance": {"at_least": 2, "not_before": 7}}
    capsys.readouterr()
    assert study("run", _write(tmp_path, "changed", STOP, circuit=other, **small)) == 2
    out = capsys.readouterr().out
    assert "a condition keeps its rule" in out and "location.data" in out


def test_estimate_status_and_verify_with_the_rule(tmp_path, capsys):
    path = _write(tmp_path, "c", STOP, sizes=[16])
    capsys.readouterr()
    assert study("plan", path, "--estimate", "--json", "--threads", 2) == 0
    est = json.loads(capsys.readouterr().out)["estimate"]
    assert est["total_seconds"] > 0
    full = json.loads((tmp_path / "d" / "resolved" / "estimate.json").read_text(encoding="utf-8"))
    assert full["pilots"] and all(
        p["rows"] == 2 * 2 and "stopped" in p and p["mean_layers"] <= p["longest"]
        for p in full["pilots"]
    )
    assert study("plan", path) == 0
    out = capsys.readouterr().out
    assert "depth T = beta=0: 90; beta=1: 60  (table, default 50 layers)" in out
    assert (
        "stop     each trajectory at the first layer t >= H1 by which d_cont >= 2 was seen; "
        "H1 = beta=0: 12; beta=1: 30" in out
    )
    assert study("run", path, "--threads", 2) == 0
    capsys.readouterr()
    assert study("status", path, "--json") == 0
    st = json.loads(capsys.readouterr().out)
    plan = planner.make(config_mod.load(path))
    assert st["done"] == st["conditions"] == 4 and st["trajectories_to_simulate"] == 0
    stopped = sum(c.stopped for c in plan.conditions)
    assert st["rows_stopped_on_rule"] == st["by_size"]["16"]["rows_stopped_on_rule"] == stopped > 0
    assert study("plan", path) == 0 and study("status", path) == 0
    assert "stopped on the rule (complete)" in capsys.readouterr().out
    assert study("verify", path, "--samples", 12, "--seed", 3, "--threads", 2) == 0
    assert "all 12 identical" in capsys.readouterr().out


def test_verify_compares_the_stored_stop(tmp_path, capsys):
    raw = {
        "sizes": [16],
        "betas": {"list": ["1"]},
        "depth": 20,
        "circuit": {"stop_at_distance": {"not_before": 30}},  # H1 > T: censored
    }
    path = _write(tmp_path, "c", STOP, **raw)
    assert study("run", path, "--threads", 2) == 0
    c = planner.make(config_mod.load(path)).conditions[0]

    def change(z):
        censored = np.flatnonzero(~z["stopped"] & (z["first_passage"][:, 0] < 0))
        assert len(censored) and not z["stopped"].any()
        z["stopped"][censored[0]] = True  # a stored row claims a stop its rerun does not make
        return int(censored[0])

    r = _tamper(c, change)
    capsys.readouterr()
    assert study("verify", path, "--samples", 20, "--seed", 0, "--threads", 2) == 1
    assert f"(g, c) = {r}: stop differ" in capsys.readouterr().out


# the other observables ----------------------------------------------------------------------------------------------


def test_a_site_layer_beyond_the_depth_is_refused(tmp_path, capsys):
    path = _write(
        tmp_path,
        "late",
        REC,
        depth={"table": {"0": {"16": 40}, "1": {"16": 20}}},
        record=["k", {"name": "site_information", "depths": [8, 30]}],
    )
    plan = planner.make(config_mod.load(path), scan=False)
    assert plan.problems == [
        '"record" site_information: depth(s) 30 at n = 16 (beta=1) lie beyond its depth T = 20: '
        'lower them, or raise "depth"'
    ]
    capsys.readouterr()
    assert study("check", path, "--json") == 2
    assert json.loads(capsys.readouterr().out)["problems"] == plan.problems
    assert study("run", path) == 2


def test_an_engine_without_the_observables_is_refused(tmp_path, monkeypatch, capsys):
    from sparsegf2 import mipt

    path = _write(tmp_path, "c", REC)
    monkeypatch.delattr(mipt, "logical_sites")
    why = simulate.records_missing(config_mod.load(path))
    assert why and why.startswith('"record" asks for N_log (mipt.logical_sites)')
    assert study("check", path, "--json") == 2
    assert json.loads(capsys.readouterr().out)["problems"] == [why]
    assert why in planner.make(config_mod.load(path)).problems
    assert study("run", path) == 2
    plain = _write(tmp_path, "plain", REC, record=["k", "first_touch"])
    assert study("check", plain) == 0


def test_a_new_observable_is_listed_and_recorded_again(tmp_path, capsys):
    assert study("run", _write(tmp_path, "d0", REC, record=CAPPED), "--threads", 2) == 0
    path = _write(tmp_path, "more", REC, record=["k", "N_log", "first_touch"])
    capsys.readouterr()
    assert study("plan", path) == 0
    out = capsys.readouterr().out
    assert (
        "rerecord N_log missing in 4 stored condition(s), first_touch missing in 4 stored condition(s)"
        in out
    )
    assert "to rerecord" in out
    assert study("run", path, "--threads", 2) == 0
    capsys.readouterr()
    assert study("status", path, "--json") == 0
    st = json.loads(capsys.readouterr().out)
    assert st["done"] == st["conditions"] == 4 and st["rerecord"] == {}


def test_estimate_status_and_check_with_every_observable(tmp_path, capsys):
    path = _write(
        tmp_path, "c", REC, circuit={"stop_at_distance": {"at_least": 2, "not_before": 12}}
    )
    capsys.readouterr()
    assert study("plan", path, "--estimate", "--json", "--threads", 2) == 0
    assert json.loads(capsys.readouterr().out)["estimate"]["total_seconds"] > 0
    assert study("run", path, "--threads", 2) == 0
    capsys.readouterr()
    assert study("status", path, "--json") == 0
    st = json.loads(capsys.readouterr().out)
    assert st["done"] == st["conditions"] == 4 and st["rerecord"] == {}
    assert st["record"] == (
        "k, d_cont (capped at 2: min(d_cont, 2)), N_log, site_information at T = 0, 3, 10, 30, "
        "first_touch"
    )
    assert study("check", path, "--json") == 0
    assert json.loads(capsys.readouterr().out)["site_depths"] == {"16": [0, 3, 10, 30]}
    assert study("check", path) == 0


@pytest.mark.parametrize(
    "key,what",
    [
        ("nlog_values", "N_log"),
        ("first_touch", "first touches"),
        ("site_information", "I(i:R) at layer 3"),
        ("site_information:unknown", "I(i:R) at layer 3"),
    ],
)
def test_verify_names_the_record_that_differs(tmp_path, capsys, key, what):
    # "unknown": a stored value overwritten with UNKNOWN_SITE (a reader would count it as I(i:R) > 0)
    key, _, how = key.partition(":")
    record = [*ALL[:3], {"name": "site_information", "depths": [0, 3, 10]}, "first_touch"]
    path = _write(
        tmp_path, "c", REC, depth=20, betas={"list": ["1"]}, rates={"list": ["0.05"]}, record=record
    )
    assert study("run", path, "--threads", 2) == 0
    c = planner.make(config_mod.load(path)).conditions[0]

    def change(z):
        i = int(np.flatnonzero(z["first_passage"][:, 0] < 0)[0])
        if key == "nlog_values":
            z[key][z["nlog_ptr"][i]] += 1  # its N_log at layer 0
        elif key == "first_touch":
            z[key][i, 0] = 19 if z[key][i, 0] != 19 else 18
        elif how == "unknown":
            z[key][i, 1, 0] = store.UNKNOWN_SITE  # layer 3, qubit 0
        else:
            z[key][i, 1, 0] = (z[key][i, 1, 0] + 1) % 3
        return i

    r = _tamper(c, change)
    capsys.readouterr()
    assert study("verify", path, "--samples", 8, "--seed", 0, "--threads", 2) == 1
    assert f"(g, c) = {r}: {what} differ" in capsys.readouterr().out
    deeper = _write(
        tmp_path,
        "deeper",
        REC,
        depth=40,
        betas={"list": ["1"]},
        rates={"list": ["0.05"]},
        record=record,
    )
    cfg = config_mod.load(deeper)
    cond = planner.make(cfg).conditions[0]
    assert cond.extend
    with pytest.raises(
        simulate.Mismatch,
        match=re.escape(f"row (g, c) = {r}: the rerun and the stored {what} differ"),
    ):
        simulate.execute(cfg, cond, engine_mod.record(), threads=2)


# the capped distance and the adoption of an engine -----------------------------------------------------------------


def test_plan_says_what_a_capped_config_keeps(tmp_path, capsys):
    assert study("run", _write(tmp_path, "full", CAP, data="data"), "--threads", 2) == 0
    capped = _write(tmp_path, "capped", CAP, data="data", sizes=[16, 24], record=CAPPED)
    capsys.readouterr()
    assert study("plan", capped) == 0
    out = capsys.readouterr().out
    assert "d_cont (capped at 2: min(d_cont, 2))" in out
    assert "n = 16: stored with the full distance, kept for their new rows" in out
    assert study("run", capped, "--threads", 2) == 0
    capsys.readouterr()
    # capped data under a larger cap: recorded again, and the plan says nothing is kept
    assert (
        study(
            "plan",
            _write(
                tmp_path,
                "c3",
                CAP,
                data="data",
                sizes=[24],
                record=["k", {"name": "d_cont", "cap": 3}],
            ),
        )
        == 0
    )
    assert "n = 24: stored with min(d_cont, 2)" not in capsys.readouterr().out


def _other_engine(monkeypatch, new_id="feedfacefeedface"):
    real = engine_mod.record()
    fake = json.loads(json.dumps(real)) | {"id": new_id}
    monkeypatch.setattr(engine_mod, "record", lambda: json.loads(json.dumps(fake)))
    return real, fake


def test_run_refuses_another_engine_until_verify_adopts_it(tmp_path, capsys, monkeypatch):
    cfg = _write(tmp_path, "c", CAP, data="data")
    assert study("run", cfg, "--threads", 2) == 0
    real, fake = _other_engine(monkeypatch)
    more = _write(
        tmp_path, "more", CAP, data="data", sampling={"mode": "direct", "graphs_per_beta": 8}
    )
    capsys.readouterr()
    assert study("run", more, "--threads", 2) == 2
    out = capsys.readouterr().out
    assert "PROBLEM" in out and "--adopt" in out and fake["id"] in out
    assert "sparsegf2 study verify more.json --adopt" in out
    assert study("plan", more) == 0
    assert "is not this data folder's" in capsys.readouterr().out
    assert study("status", more) == 0
    assert (
        "is not this data folder's: `sparsegf2 study verify CONFIG --adopt`"
        in capsys.readouterr().out
    )
    # too few trajectories compared: not adopted
    assert study("verify", more, "--adopt", "--samples", 5, "--seed", 1) == 2
    assert "adopting needs at least 20" in capsys.readouterr().out
    # a rerun that differs: not adopted
    chunks = simulate.chunks

    def wrong(*a, **k):
        for ch in chunks(*a, **k):
            ch["first_passage"] = ch["first_passage"].copy()
            ch["first_passage"][:, 0] = 3  # every row "purified at layer 3"
            yield ch

    monkeypatch.setattr(simulate, "chunks", wrong)
    assert study("verify", more, "--adopt", "--samples", 20, "--seed", 1) == 1
    assert "not adopted" in capsys.readouterr().out
    monkeypatch.setattr(simulate, "chunks", chunks)
    engines = tmp_path / "data" / "resolved" / run.ENGINES_FILE
    assert not engines.exists()
    # every rerun identical: adopted (only resolved/engines.json is written), and run continues the data with it
    before = {
        p: p.stat().st_mtime_ns
        for p in (tmp_path / "data" / "conditions").rglob("*")
        if p.is_file()
    }
    assert study("verify", more, "--adopt", "--samples", 20, "--seed", 1) == 0
    assert f"adopted engine {fake['id']}" in capsys.readouterr().out
    assert before == {
        p: p.stat().st_mtime_ns
        for p in (tmp_path / "data" / "conditions").rglob("*")
        if p.is_file()
    }
    rec = json.loads(engines.read_text(encoding="utf-8"))
    assert [a["id"] for a in rec["adopted"]] == [fake["id"]]
    assert rec["adopted"][0]["accepted_with"] == real["id"]
    assert rec["adopted"][0]["verified"]["trajectories"] == 20
    assert rec["adopted"][0]["verified"]["with_d_cont"] == 20
    assert study("verify", more, "--adopt") == 0  # once is enough
    assert "already" in capsys.readouterr().out
    assert study("plan", more) == 0
    assert f"engine   {fake['id']}, adopted" in capsys.readouterr().out
    assert study("run", more, "--threads", 2) == 0
    plan = planner.make(config_mod.load(more))
    assert all(c.done for c in plan.conditions)
    assert {e for c in plan.conditions for e in c.engines} == {real["id"], fake["id"]}
    assert study("verify", more, "--samples", 8, "--seed", 2) == 0
    assert study("status", more) == 0
    assert "is not this data folder's" not in capsys.readouterr().out


def test_adopting_needs_a_recorded_engine_and_compared_distances(tmp_path, capsys, monkeypatch):
    cfg = _write(tmp_path, "c", CAP, data="data", record=["k"])
    assert study("run", cfg, "--threads", 2) == 0
    plan = planner.make(config_mod.load(cfg))
    args = type("A", (), {"config": cfg})()
    # no engine recorded in the study: nothing to adopt
    plan.stored_study = {}
    from sparsegf2.study import cli as study_cli

    assert study_cli._adopt(plan, args, 0, 25, 2, 0) == 2
    assert "nothing to adopt" in capsys.readouterr().out
    # d_cont asked but no compared trajectory has it stored
    real, fake = _other_engine(monkeypatch)
    plan = planner.make(config_mod.load(cfg))
    plan.cfg["record"] = ["k", "d_cont"]
    assert study_cli._adopt(plan, args, 0, 25, 2, 0) == 2
    assert "no compared trajectory had d_cont stored" in capsys.readouterr().out
