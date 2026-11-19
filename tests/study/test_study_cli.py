"""The ``sparsegf2 study`` commands end to end, through ``sparsegf2.cli.main`` on small synthetic studies: new, check,
schema, options, config, plan (with --estimate), run, status, verify, the stubs of the optional layer, the exit codes
and messages. Grown data are compared row by row with data simulated in one go."""

import copy
import json

import numpy as np
import pytest

from sparsegf2 import cli
from sparsegf2.study import cli as study_cli
from sparsegf2.study import config as config_mod
from sparsegf2.study import derive, planner, simulate, store
from sparsegf2.study import engine as engine_mod

BASE = {
    "study": "commands",
    "location": {"data": "data"},
    "betas": {"list": ["1"]},
    "sampling": {"mode": "direct", "graphs_per_beta": 4},
    "sizes": [16],
    "rates": {"list": ["0.1", "0.2", "0.3", "0.4"]},
    "depth": {"scaling": "const", "coefficient": 8},
    "record": ["k", "d_cont"],
}


def study(*args) -> int:
    return cli.main(["study", *map(str, args)])


def _write(tmp_path, name: str, **changes) -> str:
    """A config file in tmp_path (every config of a test shares the data folder tmp_path/<location.data>)."""
    raw = copy.deepcopy(BASE) | changes
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return str(path)


def _json(capsys, *args) -> tuple[int, dict]:
    capsys.readouterr()
    code = study(*args, "--json")
    return code, json.loads(capsys.readouterr().out)


def _estimate(tmp_path, data="data") -> dict:
    return json.loads((tmp_path / data / "resolved" / "estimate.json").read_text(encoding="utf-8"))


def _rows(cond) -> dict:
    """(g, c) -> k(t) and d_cont(t) over layers 0..T, as a figure or analysis at the condition's depth reads them."""
    s = store.read(cond.folder, want_dcont=True)
    T = cond.T
    dense = store.dcont_dense(s["dcont_row"], s["dcont_start"], s["dcont_value"], len(s["g"]), T)
    k = store.k_of(s["first_passage"], T)
    return {
        (int(g), int(c)): (k[i].tolist(), dense[i, : T + 1].tolist())
        for i, (g, c) in enumerate(zip(s["g"], s["c"], strict=True))
    }


def _same(cfg_a: dict, cfg_b: dict) -> None:
    """Every condition of both data folders, read at the config's depth (k and d_cont at every layer 0..T, per row),
    is the same, and so are the derived per-layer sums; the folders may hold different depths."""
    pa, pb = planner.make(cfg_a), planner.make(cfg_b)
    assert all(c.done for c in pa.conditions) and all(c.done for c in pb.conditions)
    for ca in pa.conditions:
        cb = pb.condition(ca.n, ca.stratum.key, ca.p)
        assert ca.T == cb.T
        assert _rows(ca) == _rows(cb), ca.describe()
        sa = derive.load(pa.data, ca.folder, ca.n, len(ca.target), 1)
        sb = derive.load(pb.data, cb.folder, cb.n, len(cb.target), 1)
        for name in ("alive", "k_sum", "k_sq", "d_sum", "d_sq"):
            assert np.array_equal(derive.at(sa, name, ca.T), derive.at(sb, name, cb.T)), (
                ca.describe(),
                name,
            )


def test_plan_estimate_run_and_nothing_left(tmp_path, capsys):
    cfg = _write(
        tmp_path,
        "c",
        sizes=[16, 24],
        rates={
            "ranges": [
                {"from": "0.1", "to": "0.2", "step": "0.1"},
                {"from": "0.2", "to": "0.3", "step": "0.1"},
            ]
        },
    )
    assert study("plan", cfg, "--estimate", "--threads", 2) == 0
    out = capsys.readouterr().out
    assert "6 new" in out and "estimate (2 threads" in out and "n=16 " in out and "n=24 " in out
    est = _estimate(tmp_path)
    assert set(est["by_size"]) == {"16", "24"} and est["total_seconds"] > 0
    assert len(est["conditions"]) == 6
    code, j = _json(capsys, "plan", cfg, "--estimate", "--threads", 2)
    assert code == 0 and j["estimate"]["threads"] == 2 and j["estimate"]["total_seconds"] > 0
    assert study("run", cfg, "--threads", 2) == 0
    assert "done: 6 conditions, 24 trajectories" in capsys.readouterr().out
    # nothing left: the estimate is zero for every size
    assert study("plan", cfg, "--estimate", "--threads", 2) == 0
    out = capsys.readouterr().out
    assert "6 done" in out and "n=16 0:00:00, n=24 0:00:00;  total 0:00:00" in out
    code, j = _json(capsys, "plan", cfg, "--estimate")
    assert j["summary"]["trajectories_to_simulate"] == 0
    assert j["estimate"]["by_size"] == {"16": 0.0, "24": 0.0}
    assert study("run", cfg) == 0
    assert "nothing to simulate" in capsys.readouterr().out


def test_switching_rates_and_depth_on_stored_data_reruns_nothing(tmp_path, capsys):
    """A coarse scan at a short depth, then a denser low-rate grid at a larger depth (new rates, and stored rates
    extended), then a scan at the short depth with a new size: every stored trajectory is reused, and the result
    equals a fresh run of the last config."""
    coarse = _write(tmp_path, "coarse")
    assert study("run", coarse, "--threads", 2) == 0
    dense = _write(
        tmp_path,
        "dense",
        rates={"ranges": [{"from": "0.05", "to": "0.2", "step": "0.05"}]},
        depth={"scaling": "const", "coefficient": 20},
    )
    code, j = _json(capsys, "plan", dense)
    assert j["summary"]["by_work"] == {"done": 0, "new": 2, "rows": 0, "extend": 2, "rerecord": 0}
    assert j["summary"]["trajectories_to_simulate"] == 16
    assert study("plan", dense, "--estimate", "--threads", 2) == 0
    est = _estimate(tmp_path)
    assert set(est["conditions"]) == {"n16_b1_p0.05", "n16_b1_p0.1", "n16_b1_p0.15", "n16_b1_p0.2"}
    assert all(v > 0 for v in est["conditions"].values())
    assert study("run", dense, "--threads", 2) == 0
    capsys.readouterr()
    assert study("verify", dense, "--samples", 4, "--seed", 3) == 0
    assert "all 4 identical" in capsys.readouterr().out

    scan = _write(tmp_path, "scan", sizes=[16, 24], rates={"list": ["0.2", "0.3", "0.4"]})
    code, j = _json(capsys, "plan", scan)
    assert j["summary"]["by_work"] == {"done": 3, "new": 3, "rows": 0, "extend": 0, "rerecord": 0}
    assert j["summary"]["trajectories_to_simulate"] == 12  # only the new size
    assert study("plan", scan, "--estimate", "--threads", 2) == 0
    est = _estimate(tmp_path)
    assert est["by_size"]["16"] == 0 and est["by_size"]["24"] > 0
    assert study("run", scan, "--threads", 2) == 0
    assert "done: 3 conditions, 12 trajectories" in capsys.readouterr().out
    fresh = _write(
        tmp_path,
        "fresh",
        sizes=[16, 24],
        rates={"list": ["0.2", "0.3", "0.4"]},
        location={"data": "fresh"},
    )
    assert study("run", fresh, "--threads", 2) == 0
    _same(config_mod.load(scan), config_mod.load(fresh))


def test_an_interrupted_condition_resumes_where_it_stopped(tmp_path, capsys):
    cfg = config_mod.load(
        _write(
            tmp_path,
            "c",
            rates={"list": ["0.2"]},
            run={"chunk": 2},
            sampling={"mode": "direct", "graphs_per_beta": 6},
        )
    )
    plan = planner.make(cfg)
    eng = engine_mod.record()
    planner.write_study(plan, eng)

    class Stop(Exception):
        pass

    def stop(rows, layers):
        raise Stop

    with pytest.raises(Stop):  # stopped after the first chunk (2 of 6 rows) was stored
        simulate.execute(cfg, plan.conditions[0], eng, threads=2, on_chunk=stop)
    c = planner.make(cfg).conditions[0]
    assert c.stored == 2 and c.actions == ["rows"] and len(c.new_rows) == 4
    assert study("run", tmp_path / "c.json", "--threads", 2) == 0
    assert "done: 1 conditions, 4 trajectories" in capsys.readouterr().out
    fresh = _write(
        tmp_path,
        "fresh",
        rates={"list": ["0.2"]},
        location={"data": "fresh"},
        sampling={"mode": "direct", "graphs_per_beta": 6},
    )
    assert study("run", fresh, "--threads", 2) == 0
    _same(cfg, config_mod.load(fresh))


def test_a_run_that_needs_many_new_graphs_draws_them_with_a_display(tmp_path, capsys, monkeypatch):
    """`run` simulates in a daemon process, which may not start the processes of the parallel draw: the graphs are
    drawn first, in the command's own process, with a progress display, and they are the bank's graphs."""
    monkeypatch.setattr(simulate, "PARALLEL_WORK", 0)  # in parallel at this small size
    G = simulate.PARALLEL_DRAW + 6
    cfg = _write(
        tmp_path, "c", sampling={"mode": "direct", "graphs_per_beta": G}, rates={"list": ["0.2"]}
    )
    assert study("run", cfg, "--threads", 2) == 0
    out = capsys.readouterr().out
    assert f"done: 1 conditions, {G} trajectories" in out and f"graphs drawn {G:,}/{G:,}" in out
    loaded = config_mod.load(cfg)
    pt = planner.make(loaded).conditions[0].stratum
    assert simulate.cached_graph_count(loaded, pt, 16) == G


def test_ctrl_c_outside_the_simulation_stops_with_a_message(tmp_path, capsys, monkeypatch):
    """Ctrl+C while graphs are drawn ends the command with status 130 and a line saying what is kept, not a
    traceback; nothing half-written is left."""
    cfg = _write(tmp_path, "c")

    def interrupted(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(simulate, "draw_graphs", interrupted)
    assert study("run", cfg, "--threads", 2) == 130
    assert "stopped (Ctrl+C)" in capsys.readouterr().out
    graphs = tmp_path / "data" / "graphs"
    assert not list(graphs.glob("*")) if graphs.exists() else True


def test_run_sizes_simulates_only_those_sizes(tmp_path, capsys):
    cfg = _write(
        tmp_path,
        "c",
        sizes=[16, 20, 24, 28, 30, {"n": 32, "enabled": False}],
        rates={"list": ["0.2", "0.3"]},
    )
    assert study("run", cfg, "--sizes", 32, "--threads", 2) == 2
    assert (
        "n = 32 not switched on in the config (on: 16, 20, 24, 28, 30)" in capsys.readouterr().out
    )
    assert study("run", cfg, "--sizes", 16, "--threads", 2) == 0
    out = capsys.readouterr().out
    assert "n=16 " in out and "n=20 " not in out
    assert "this run n = 16 only (--sizes): 2 conditions" in out
    assert "done: 2 conditions, 8 trajectories" in out
    code, j = _json(capsys, "plan", cfg)
    assert j["summary"]["by_work"] == {"done": 2, "new": 8, "rows": 0, "extend": 0, "rerecord": 0}
    assert study("run", cfg, "--sizes", 24, 16, "--threads", 2) == 0
    assert "done: 2 conditions, 8 trajectories" in capsys.readouterr().out
    assert study("run", cfg, "--sizes", 16, "--threads", 2) == 0
    assert "nothing to simulate" in capsys.readouterr().out


def test_a_study_from_nothing(tmp_path, capsys):
    cfg = tmp_path / "tiny.json"
    code, made = _json(capsys, "new", "tiny", "--out", cfg, "--data", tmp_path / "data")
    assert code == 0 and made["config"] == str(cfg.resolve())
    assert made["next"][0].startswith("sparsegf2 study plan")
    raw = json.loads(cfg.read_text(encoding="utf-8"))
    assert raw["record"] == ["k", {"name": "d_cont", "cap": 2}]
    assert raw["plots"] == [] and raw["analyses"] == []
    # the edit a person or model makes: a small study
    raw |= {
        "sizes": [16, 24],
        "rates": {"list": ["0.05", "0.2"]},
        "sampling": {"mode": "direct", "graphs_per_beta": 12},
        "depth": {"scaling": "const", "coefficient": 24},
        "run": {"threads": 2, "chunk": 512},
    }
    cfg.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    code, ok = _json(capsys, "check", cfg)
    assert code == 0 and ok["ok"] and ok["conditions"] == 4 and ok["trajectories"] == 48
    assert not (tmp_path / "data").exists()  # check writes nothing
    code, plan = _json(capsys, "plan", cfg)
    assert code == 0 and plan["summary"]["trajectories_to_simulate"] == 48
    assert study("run", cfg) == 0
    capsys.readouterr()
    code, st = _json(capsys, "status", cfg)
    assert code == 0 and st["done"] == 4 and not st["running"]
    assert st["trajectories_to_simulate"] == 0 and st["engine_accepted"]
    assert st["by_size"]["16"] == {
        "conditions": 2,
        "done": 2,
        "rows_asked": 24,
        "rows_stored": 24,
        "rows_stopped_on_rule": 0,
    }
    assert study("status", cfg) == 0
    out = capsys.readouterr().out
    assert "study tiny: 4/4 conditions done" in out and "n=16    2/2 done, 24/24 rows stored" in out


def test_what_new_and_check_refuse(tmp_path, capsys):
    cfg = tmp_path / "a.json"
    assert study("new", "a", "--out", cfg, "--data", tmp_path / "data") == 0
    assert "wrote" in capsys.readouterr().out
    assert study("new", "a", "--out", cfg, "--data", tmp_path / "data") == 2
    assert "exists" in capsys.readouterr().out
    assert study("new", "a", "--out", cfg, "--data", tmp_path / "data", "--force") == 0
    assert study("new", "bad name", "--out", tmp_path / "b.json") == 2
    assert "not a study name" in capsys.readouterr().out
    # a name whose data folder holds trajectories
    (tmp_path / "data" / "conditions" / "n0016_b1_p0.1").mkdir(parents=True)
    assert study("new", "c", "--out", tmp_path / "c.json", "--data", tmp_path / "data") == 2
    assert "already has data" in capsys.readouterr().out
    # --like takes the science keys, not the plots, analyses or data folder
    like = tmp_path / "like.json"
    like.write_text(
        json.dumps(
            BASE | {"plots": [{"name": "01", "quantity": "k/n"}], "analyses": [{"name": "02_a"}]}
        ),
        encoding="utf-8",
    )
    code, made = _json(
        capsys, "new", "d", "--like", like, "--out", tmp_path / "d.json", "--data", tmp_path / "dd"
    )
    raw = json.loads((tmp_path / "d.json").read_text(encoding="utf-8"))
    assert code == 0 and raw["sizes"] == BASE["sizes"] and raw["rates"] == BASE["rates"]
    assert (
        raw["analyses"] == []
        and raw["plots"] == []
        and raw["location"] == {"data": str(tmp_path / "dd")}
    )
    # check names every problem, as a list
    bad = tmp_path / "bad.json"
    bad.write_text(
        json.dumps(
            {
                "study": "bad",
                "beta": {"list": ["1"]},
                "sizes": [64, 65],
                "rates": {"lst": ["0.1"]},
                "record": ["k", "dcont"],
            }
        ),
        encoding="utf-8",
    )
    code, r = _json(capsys, "check", bad)
    assert code == 2 and not r["ok"]
    text = "\n".join(r["problems"])
    for want in (
        'did you mean "betas"',
        "sizes[1] = 65",
        'did you mean "list"',
        'did you mean "d_cont"',
    ):
        assert want in text, text
    assert study("check", bad) == 2
    assert 'did you mean "betas"' in capsys.readouterr().out
    assert study("check", tmp_path / "missing.json") == 2  # a config that is not there
    assert "error:" in capsys.readouterr().out


def test_check_says_what_it_asks_for(tmp_path, capsys):
    cfg = _write(tmp_path, "c")
    assert study("check", cfg) == 0
    out = capsys.readouterr().out
    assert out.startswith("ok: ") and "4 conditions, 16 trajectories asked" in out


def test_the_schema_config_and_options_commands(tmp_path, capsys):
    out = tmp_path / "schema.json"
    assert study("schema", "--out", out) == 0
    assert "wrote" in capsys.readouterr().out
    s = json.loads(out.read_text(encoding="utf-8"))
    assert s["type"] == "object" and "sizes" in s["properties"]
    assert study("schema") == 0
    assert json.loads(capsys.readouterr().out) == s
    cfg = _write(tmp_path, "c")
    assert study("config", cfg) == 0
    shown = capsys.readouterr().out
    assert '"study": "commands"' in shown and '"circuit"' in shown and "_dir" not in shown
    assert study("options", "heatmap") == 0
    assert "quantity" in capsys.readouterr().out
    assert study("options", "T_half") == 0
    assert "refits" in capsys.readouterr().out
    assert study("options") == 0
    assert "heatmap" in capsys.readouterr().out


def test_the_commands_end_to_end_with_betas_and_a_changed_seed(tmp_path, capsys):
    raw = {
        "study": "cli",
        "location": {"data": "data"},
        "betas": {"list": ["0", "1"]},
        "sampling": {"mode": "direct", "graphs_per_beta": 3},
        "sizes": [16],
        "rates": {"list": ["0.1", "0.3"]},
        "depth": {"scaling": "n", "coefficient": 4},
        "record": ["k", "d_cont"],
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    cfgarg = str(path)
    code, j = _json(capsys, "plan", cfgarg)
    assert code == 0 and j["summary"]["by_work"]["new"] == 4
    assert study("run", cfgarg, "--threads", 2) == 0
    assert study("verify", cfgarg, "--samples", 5, "--seed", 1) == 0
    assert "all 5 identical" in capsys.readouterr().out
    raw["seeds"] = {"graph": 1, "circuit": 2, "measurement": 3}
    path.write_text(json.dumps(raw), encoding="utf-8")
    assert study("run", cfgarg) == 2
    assert 'new "location.data"' in capsys.readouterr().out
    assert study("plan", cfgarg) == 2  # the problem is listed, and the exit status says so
    assert "PROBLEM:" in capsys.readouterr().out


def test_verify_without_data_and_a_corrupted_row(tmp_path, capsys):
    cfg = _write(tmp_path, "c", rates={"list": ["0.2"]})
    assert study("verify", cfg) == 0
    assert "nothing stored yet" in capsys.readouterr().out
    assert study("run", cfg, "--threads", 2) == 0
    c = planner.make(config_mod.load(cfg)).conditions[0]
    seg = store.segments(c.folder)[0]
    with np.load(seg) as f:
        z = dict(f)
    z["dcont_values"] = z["dcont_values"].copy()
    z["dcont_values"][1] += 1  # row 0's second run of the contiguous distance
    seg.unlink()
    np.savez(seg, **z)
    capsys.readouterr()
    assert study("verify", cfg, "--samples", 4, "--seed", 0, "--threads", 2, "--adopt") == 1
    out = capsys.readouterr().out
    assert "MISMATCH" in out and "contiguous distance" in out and "not adopted" in out


def test_off_switches_and_the_optional_layer(tmp_path, capsys):
    cfg = _write(
        tmp_path,
        "c",
        plots=[
            {"name": "01_k", "quantity": "k/n"},
            {"name": "02_d", "quantity": "d_cont/n", "enabled": False},
        ],
        analyses=[{"name": "03_onset", "enabled": False}, {"name": "04_onset"}],
        sizes=[16, {"n": 24, "enabled": False}],
    )
    assert study("plan", cfg) == 0
    out = capsys.readouterr().out
    assert "plot 02_d: off" in out and "analysis 03_onset: off" in out and "off: 24" in out
    # the plotting and analysis layer is not in this SparseGF2: the lines say so
    assert "plot 01_k: heatmap, not drawn" in out and "analysis 04_onset: onset, not run" in out
    assert study("run", cfg, "--threads", 2) == 0
    assert (
        "done: 4 conditions" in capsys.readouterr().out
    )  # n = 24 is off: only n = 16 is simulated
    code, st = _json(capsys, "status", cfg)
    assert code == 0 and st["plots"][0] == {
        "name": "01_k",
        "enabled": True,
        "figures": None,
        "waiting": None,
    }
    assert st["plots"][1] == {"name": "02_d", "enabled": False}
    assert [a["enabled"] for a in st["analyses"]] == [False, True]
    assert study("status", cfg) == 0
    out = capsys.readouterr().out
    assert (
        "plot 01_k: not drawn" in out
        and "plot 02_d: off" in out
        and "analysis 03_onset: off" in out
    )
    assert "analysis 04_onset: not made yet" in out
    for name in ("plot", "analyze", "all"):
        assert study(name, cfg) == 2
        assert (
            f"sparsegf2 study {name}: the optional plotting and analysis layer"
            in capsys.readouterr().out
        )


def test_graph_analyses_and_plots_use_the_layer_when_it_is_there(tmp_path, capsys, monkeypatch):
    """When the optional modules exist, plan and status ask them (stand-ins here: they are a later item)."""

    class Plots:
        @staticmethod
        def status(plan, spec):
            return {"figures": 3, "blocked": ["x"]}

    class Onset:
        @staticmethod
        def selection(plan, spec):
            if spec["name"] == "bad":
                raise ValueError("no rates")
            return None, [16], ["0.1", "0.2"], [("a", "b")]

    class Spectra:
        @staticmethod
        def status(plan, spec):
            return {
                "sizes": [16],
                "betas": ["1"],
                "strata": 2,
                "stored": 1,
                "made": False,
                "out": tmp_path,
            }

    layers = {"plots": Plots, "onset_fss": Onset, "graph_spectra": Spectra}
    monkeypatch.setattr(study_cli, "_layer", layers.get)
    cfg = _write(
        tmp_path,
        "c",
        plots=[{"name": "01_k", "quantity": "k/n"}],
        analyses=[{"name": "03_onset"}, {"name": "bad"}],
        graph_analyses=[{"name": "05_spectrum"}, {"name": "06", "enabled": False}],
    )
    assert study("plan", cfg) == 0
    out = capsys.readouterr().out
    assert "plot 01_k: k/n, 3 figure(s), 1 waiting for data" in out
    assert "analysis 03_onset: onset, n = 16, 2 rates, 1 of 2 conditions waiting for data" in out
    assert "analysis bad: no rates" in out
    assert (
        "graph analysis 05_spectrum: laplacian_spectrum, n = 16, 1 beta(s); 1 of 2 graph ensembles stored"
        in out
    )
    assert "graph analysis 06: off" in out
    code, st = _json(capsys, "status", cfg)
    assert st["plots"][0]["waiting"] == 1 and st["analyses"][0]["conditions_waiting"] == 1
    assert st["analyses"][1]["problem"] == "no rates" and st["graph_analyses"][0]["stored"] == 1
    assert study("status", cfg) == 0
    out = capsys.readouterr().out
    assert "plot 01_k: 3 figure(s), 1 waiting for data" in out
    assert (
        "analysis 03_onset: not made yet, 1 conditions waiting" in out
        and "analysis bad: no rates" in out
    )
    assert "graph analysis 05_spectrum: not made yet, 1 of 2 graph ensembles stored" in out


def test_status_shows_the_folders_of_analyses_and_a_stale_marker(tmp_path, capsys):
    cfg = _write(tmp_path, "c", rates={"list": ["0.2"]})
    assert study("run", cfg, "--threads", 2) == 0
    folder = tmp_path / "data" / "analysis" / "01_mine"
    folder.mkdir(parents=True)
    (folder / "README.md").write_text("# My analysis\n\ntext\n", encoding="utf-8")
    (tmp_path / "data" / store.MARKER).write_text(
        json.dumps(
            {
                "host": "elsewhere",
                "pid": 1,
                "command": {"command": "run"},
                "started": 0,
                "renewed": 0,
            }
        ),
        encoding="utf-8",
    )
    capsys.readouterr()
    code, st = _json(capsys, "status", cfg)
    assert st["analysis_folders"] == [{"name": "01_mine", "title": "My analysis"}]
    assert st["stale_marker"] is not None and not st["running"]
    assert study("status", cfg) == 0
    out = capsys.readouterr().out
    assert "ignored: a marker" in out and "analysis folders in" in out and "01_mine" in out


def test_errors_of_the_commands_are_reported_not_raised(tmp_path, capsys, monkeypatch):
    cfg = _write(tmp_path, "c")
    # a writer in the data folder: a Busy error, exit 2
    monkeypatch.setattr(
        study_cli.run, "run", lambda *a, **k: (_ for _ in ()).throw(store.Busy("busy now"))
    )
    assert study("run", cfg) == 2
    assert "error: busy now" in capsys.readouterr().out
    monkeypatch.setattr(
        study_cli.run, "run", lambda *a, **k: (_ for _ in ()).throw(simulate.Mismatch("differs"))
    )
    assert study("run", cfg) == 1
    assert "MISMATCH: differs" in capsys.readouterr().out
    monkeypatch.setattr(
        study_cli.run, "run", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("broken"))
    )
    capsys.readouterr()
    assert (
        cli.main(["study", "run", cfg]) == 1
    )  # internal: reported by the sparsegf2 command, on stderr
    assert "internal error: broken" in capsys.readouterr().err
    # a usage error of a study command goes through the sparsegf2 command's usage handling
    assert cli.main(["study", "plan", cfg, "--bogus"]) == 2
    assert cli.main(["study"]) == 2


def test_the_study_command_is_in_the_help_and_runs_on_its_own(tmp_path, capsys):
    with pytest.raises(SystemExit) as stop:
        cli._build_parser().parse_args(["study", "-h"])
    assert stop.value.code == 0
    assert "sparsegf2 study run" in capsys.readouterr().out
    cfg = _write(tmp_path, "c")
    assert study_cli.main(["check", cfg]) == 0
    assert study_cli.main(["config", cfg]) == 0
    assert "ok: " in capsys.readouterr().out


def test_run_and_verify_print_one_json_object(tmp_path, capfd):
    cfg = _write(tmp_path, "c", rates={"list": ["0.2", "0.3"]})
    capfd.readouterr()
    assert study("run", cfg, "--threads", 2, "--json") == 0
    out, err = capfd.readouterr()
    r = json.loads(out)  # stdout is the object alone: the progress went to stderr
    assert r["ok"] and r["status"] == 0 and r["conditions"] == 2 and r["trajectories"] == 8
    assert r["seconds"] > 0 and r["engine"] == engine_mod.record()["id"]
    assert any(m.startswith("done: 2 conditions") for m in r["messages"]), r["messages"]
    assert "conditions" in err  # the display
    assert study("run", cfg, "--json") == 0
    r = json.loads(capfd.readouterr().out)
    assert r["ok"] and r["conditions"] == 0 and r["messages"][-1] == "nothing to simulate"
    assert study("run", cfg, "--sizes", 99, "--json") == 2
    r = json.loads(capfd.readouterr().out)
    assert not r["ok"] and r["status"] == 2 and "not switched on" in r["messages"][0]
    # verify: identical
    assert (
        study("verify", cfg, "--samples", 6, "--seed", 4, "--threads", 2, "--json", "--adopt") == 0
    )
    v = json.loads(capfd.readouterr().out)
    assert v["ok"] and v["identical"] is True and v["seed"] == 4 and v["trajectories"] == 6
    assert v["records_compared"] == ["k", "d_cont"] and v["mismatches"] == []
    assert sum(c["trajectories"] for c in v["conditions"]) == 6 and all(
        c["identical"] for c in v["conditions"]
    )
    assert v["adopt"]["adopted"] is False and v["adopt"]["already"] is True
    assert v["adopt"]["engine"] == engine_mod.record()["id"]
    # verify: a mismatch, with the fields and the (g, c) of each
    c = planner.make(config_mod.load(cfg)).conditions[0]
    seg = store.segments(c.folder)[0]
    with np.load(seg) as f:
        z = dict(f)
    z["dcont_values"] = z["dcont_values"].copy()
    z["dcont_values"][1] += 1
    seg.unlink()
    np.savez(seg, **z)
    assert (
        study("verify", cfg, "--samples", 8, "--seed", 0, "--threads", 2, "--json", "--adopt") == 1
    )
    v = json.loads(capfd.readouterr().out)
    assert not v["ok"] and v["status"] == 1 and v["identical"] is False
    assert v["mismatches"] and v["mismatches"][0]["fields"] == ["contiguous distance"]
    assert {"condition", "g", "c", "n", "p"} <= set(v["mismatches"][0])
    assert v["adopt"] == {"adopted": False, "reason": "stored trajectories differ"}
    assert not all(c["identical"] for c in v["conditions"])
    # nothing stored: identical, no seed
    empty = _write(tmp_path, "empty", location={"data": "empty"})
    assert study("verify", empty, "--json") == 0
    v = json.loads(capfd.readouterr().out)
    assert v["ok"] and v["seed"] is None and v["conditions"] == []


def _one_object(capfd) -> tuple[dict, str]:
    """stdout parsed as the one JSON object it must be, and stderr."""
    out, err = capfd.readouterr()
    return json.loads(out), err


def test_json_errors_are_one_object_on_stdout(tmp_path, capfd, monkeypatch):
    """With --json a command that fails prints one JSON object on stdout too: ok false, the exit status, the error
    and the messages; the human text goes to stderr. The exit statuses are those without --json."""
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"study": "bad", "beta": {"list": ["1"]}}), encoding="utf-8")
    capfd.readouterr()
    for command in ("plan", "run", "status", "verify", "check"):  # a config error
        assert study(command, bad, "--json") == 2, command
        r, err = _one_object(capfd)
        assert r["ok"] is False and r["status"] == 2, command
        assert any('did you mean "betas"' in p for p in r["problems"]), command
        assert any('did you mean "betas"' in m for m in r["messages"]), command
        if command != "check":
            assert r["error"]["type"] == "ConfigError" and 'did you mean "betas"' in err
    for args, kind, text in (  # a missing config, a folder that is not a data folder, a bad name
        (("plan", tmp_path / "missing.json"), "FileNotFoundError", "missing.json"),
        (("digest", tmp_path), "ValueError", "not a study data folder"),
        (("new", "bad name", "--out", tmp_path / "b.json"), "ValueError", "not a study name"),
    ):
        assert study(*args, "--json") == 2, args
        r, err = _one_object(capfd)
        assert r["ok"] is False and r["status"] == 2 and r["error"]["type"] == kind, args
        assert text in r["error"]["message"] and r["messages"][0].startswith("error: ")
        assert text in err
    # a data error: a condition that holds a row twice (store.read refuses it), in every reading command
    cfg = _write(tmp_path, "c", rates={"list": ["0.2"]})
    assert study("run", cfg, "--threads", 2) == 0
    c = planner.make(config_mod.load(cfg)).conditions[0]
    seg = store.segments(c.folder)[0]
    (c.folder / seg.name.replace("-00000.npz", "-00009.npz")).write_bytes(seg.read_bytes())
    capfd.readouterr()
    for command in ("plan", "status", "verify", "run"):
        assert study(command, cfg, "--json") == 2, command
        r, _ = _one_object(capfd)
        assert r["status"] == 2 and r["error"]["type"] == "ValueError", command
        assert "stored twice" in r["error"]["message"], command
    # errors raised during a run: another writer (2), a mismatch (1), Ctrl+C (130), an internal error (1)
    cfg = _write(tmp_path, "d", location={"data": "d"})
    for exc, code, kind in (
        (store.Busy("busy now"), 2, "Busy"),
        (simulate.Mismatch("differs"), 1, "Mismatch"),
        (KeyboardInterrupt(), 130, "Interrupted"),
        (RuntimeError("broken"), 1, "RuntimeError"),
    ):
        monkeypatch.setattr(
            study_cli.run, "run", lambda *a, exc=exc, **k: (_ for _ in ()).throw(exc)
        )
        assert study("run", cfg, "--json") == code, kind
        r, err = _one_object(capfd)
        assert (
            r
            == {
                "ok": False,
                "status": code,
                "error": r["error"],
                "messages": r["messages"],
            }
            and r["error"]["type"] == kind
        ), kind
        assert r["messages"] and r["messages"][-1] in err
