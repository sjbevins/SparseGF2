"""The run: threads per size (tune.py), what the worker stores, resume after an interruption, growth by running again,
the data folder's marker while a run writes, and the refusals of `run`.

The real run starts the simulation in a spawned process, which imports numba and the kernels afresh: those tests are
few and small. The others drive the worker in this process through a plain queue."""

import copy
import io
import json
import queue
import time

import numpy as np
import pytest

from sparsegf2.study import config as config_mod
from sparsegf2.study import engine as engine_mod
from sparsegf2.study import planner, progress, run, simulate, store, tune

BASE = {
    "study": "threads",
    "location": {"data": "data"},
    "betas": {"list": ["1"]},
    "sampling": {"mode": "direct", "graphs_per_beta": 6},
    "sizes": [16, 24],
    "rates": {"list": ["0.1", "0.3"]},
    "depth": {"scaling": "const", "coefficient": 16},
    "record": ["k", {"name": "d_cont", "cap": 2}],
}
KEYS = ("g", "c", "first_passage", "final_layer", "dcont_row", "dcont_start", "dcont_value")


def _cfg(tmp_path, data: str, **changes) -> dict:
    raw = copy.deepcopy(BASE) | {"location": {"data": data}} | changes
    path = tmp_path / f"{data}.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return config_mod.load(path)


def _silent() -> progress.Display:
    return progress.Display(stream=io.StringIO(), log_every=1e9)


def _drive(cfg, setting) -> tuple[planner.Plan, list]:
    """The worker over the plan's work, in this process; the messages it put."""
    plan = planner.make(cfg)
    work = [c for c in plan.conditions if not c.done]
    run.draw_graphs_first(cfg, work)
    q: queue.Queue = queue.Queue()
    run.worker(cfg, work, engine_mod.record(), setting, q)
    msgs = []
    while not q.empty():
        msgs.append(q.get())
    return plan, msgs


def _same_data(pa, pb) -> None:
    for c in pa.conditions:
        f = pb.condition(c.n, c.stratum.key, c.p)
        a, b = store.read(c.folder, want_dcont=True), store.read(f.folder, want_dcont=True)
        for k in KEYS:
            assert np.array_equal(a[k], b[k]), (c.describe(), k)


# threads ---------------------------------------------------------------------------------------------------------


def test_the_counts_tried_and_the_settings():
    assert tune.candidates(32) == [32, 24, 16, 12, 8]
    assert tune.candidates(2) == [2, 1] and tune.candidates(1) == [1]
    assert tune.fixed("all", 32, 4096) == 32 and tune.fixed(12, 32, 4096) == 12
    assert tune.fixed("auto", 32, tune.TUNE_MIN_N - 2) == 32
    assert tune.fixed("auto", 32, tune.TUNE_MIN_N) is None
    assert config_mod.check(BASE)["run"] == {"threads": "auto", "chunk": 512}
    for bad in ("some", 0, 2.5):
        with pytest.raises(config_mod.ConfigError, match="run.threads"):
            config_mod.check(BASE | {"run": {"threads": bad}})
    assert tune.policy({"run": {"threads": "auto"}}, None) == "auto"
    assert tune.policy({"run": {"threads": "auto"}}, 3) == 3
    assert tune.policy({"run": {"threads": "7"}}, None) == 7
    assert run.threads_label(4) == "4 threads"
    assert run.threads_label("all") == f"{run.thread_count(None)} threads"
    assert f"({run.thread_count(None)} below n = {tune.TUNE_MIN_N})" in run.threads_label("auto")
    assert "n=24: 2" in run.threads_label("auto", {"24": 2, "16": run.thread_count(None)})


def test_the_worker_tunes_each_large_size_once_and_stores_what_a_fixed_count_stores(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(tune, "TUNE_MIN_N", 24)  # n = 24 is tuned, n = 16 uses every thread
    tried = []
    best = tune.best_threads
    monkeypatch.setattr(tune, "best_threads", lambda *a, **k: tried.append(a[1].n) or best(*a, **k))
    out = {}
    for data, setting in (("auto", "auto"), ("fixed", 2)):
        out[data] = _drive(_cfg(tmp_path, data), setting)
        assert out[data][1][-1] == ("finished",)
    assert tried == [24]  # once, at the first condition of the only size it tunes
    every = run.thread_count(None)
    tuned = [m for m in out["auto"][1] if m[0] == "tuned"]
    assert len(tuned) == 1 and tuned[0][1] == 24 and tuned[0][2] in tune.candidates(every)
    assert set(tuned[0][3]) == set(tune.candidates(every))
    assert not [m for m in out["fixed"][1] if m[0] in ("tuning", "tuned")]
    _same_data(out["auto"][0], out["fixed"][0])


def test_threads_do_not_change_data(tmp_path):
    plans = {}
    for threads in (1, 3):
        plans[threads], msgs = _drive(_cfg(tmp_path, f"t{threads}", sizes=[16]), threads)
        assert msgs[-1] == ("finished",)
        assert sum(m[3] for m in msgs if m[0] == "chunk") == sum(
            m[3] for m in msgs if m[0] == "done"
        )
    _same_data(plans[1], plans[3])
    assert all(planner.make(_cfg(tmp_path, f"t{t}", sizes=[16])).conditions[0].done for t in (1, 3))


def test_the_worker_reports_a_mismatch_and_an_error(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, "bad", sizes=[16])
    plan = planner.make(cfg)
    work = [c for c in plan.conditions if not c.done]
    for exc, kind in (
        (simulate.Mismatch("row differs"), "mismatch"),
        (RuntimeError("boom"), "error"),
    ):

        def fail(*a, exc=exc, **k):
            raise exc

        monkeypatch.setattr(simulate, "execute", fail)
        q: queue.Queue = queue.Queue()
        run.worker(cfg, work, engine_mod.record(), 1, q)
        assert q.get() == ("start", 0)
        msg = q.get()
        assert msg[0] == kind and ("row differs" in msg[1] or "boom" in msg[1])


# resume and growth -----------------------------------------------------------------------------------------------


CUT = {
    "sizes": [16],
    "sampling": {"mode": "direct", "graphs_per_beta": 12},
    "run": {"chunk": 5},
}


def _resumes_to_a_fresh_run(tmp_path, cfg, name: str) -> None:
    lines: list[str] = []
    assert run.run(cfg, threads=2, display=_silent(), out=lines.append) == 0
    resumed = planner.make(cfg)
    assert all(c.done for c in resumed.conditions) and not resumed.problems
    assert not (resumed.data / store.MARKER).exists()
    assert not list(
        resumed.data.rglob("*.tmp")
    )  # a torn temporary file is gone or ignored, never read
    fresh_plan, _ = _drive(_cfg(tmp_path, name, **CUT), 2)
    _same_data(resumed, fresh_plan)
    lines.clear()
    assert run.run(cfg, display=_silent(), out=lines.append) == 0 and lines == [
        "nothing to simulate"
    ]


def test_resume_after_interrupt(tmp_path, monkeypatch):
    """A run that dies inside a condition, after its first chunk of 5 of 12 rows, keeps that chunk; running again
    simulates only the other rows and ends with exactly the trajectories of a run that was never interrupted."""
    cfg = _cfg(tmp_path, "cut", **CUT)
    real = simulate._segment
    calls = []

    def dying(*a, **k):
        if len(calls) == 1:
            raise KeyboardInterrupt  # the second chunk of the first condition
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(simulate, "_segment", dying)
    _, msgs = _drive(cfg, 2)
    monkeypatch.setattr(simulate, "_segment", real)
    assert msgs[-1][0] == "error" and "KeyboardInterrupt" in msg_text(msgs)
    again = planner.make(cfg)
    first = again.conditions[0]
    assert 0 < first.stored < len(first.target) and first.stored == 5
    assert first.actions == ["rows"] and len(first.new_rows) == 7 and not again.problems
    assert [c.actions for c in again.conditions[1:]] == [["new"]] * (len(again.conditions) - 1)
    _resumes_to_a_fresh_run(tmp_path, cfg, "fresh")
    # the first chunk was kept, not rerun: its segment is the one written before the interrupt
    assert len(store.segments(planner.make(cfg).conditions[0].folder)) == 3


def test_resume_after_a_torn_segment_write(tmp_path, monkeypatch):
    """The interrupt comes while a segment is being written (after its temporary file, before the rename): the file
    the run leaves is a temporary one that no reader takes for data, and the next run redoes that chunk."""
    cfg = _cfg(tmp_path, "torn", **CUT)
    real = store.os.replace
    hits = []

    def tearing(src, dst):
        if str(dst).endswith(".npz") and "seg-" in str(dst) and len(hits) == 1:
            hits.append(1)
            raise KeyboardInterrupt
        if str(dst).endswith(".npz") and "seg-" in str(dst):
            hits.append(0)
        return real(src, dst)

    monkeypatch.setattr(store.os, "replace", tearing)
    _, msgs = _drive(cfg, 2)
    monkeypatch.setattr(store.os, "replace", real)
    assert msgs[-1][0] == "error" and "KeyboardInterrupt" in msg_text(msgs)
    folder = planner.make(cfg).conditions[0].folder
    assert len(list(folder.glob("seg-*.npz.tmp"))) == 1  # the torn write's leftover
    tmp = next(folder.glob("seg-*.npz.tmp"))
    tmp.write_bytes(tmp.read_bytes()[:100])  # and it is a truncated file, as a crash would leave
    again = planner.make(cfg)
    first = again.conditions[0]
    assert first.stored == 5 and first.actions == ["rows"] and not again.problems
    s = store.read(first.folder)  # readable: the partial file is not a segment
    assert len(s["g"]) == 5
    _resumes_to_a_fresh_run(tmp_path, cfg, "fresh_torn")


def msg_text(msgs) -> str:
    return "".join(str(m[1]) for m in msgs if len(m) > 1 and isinstance(m[1], str))


def test_a_partly_stored_condition_resumes_its_missing_rows(tmp_path):
    """The rows of a condition stored before the interruption are kept and the planner lists only the others."""
    cfg = _cfg(tmp_path, "part", sizes=[16], run={"chunk": 4})
    plan = planner.make(cfg)
    eng = engine_mod.record()
    planner.write_study(plan, eng)
    c0 = plan.conditions[0]
    c0.new_rows = c0.target[:4]  # the first chunk only
    simulate.execute(cfg, c0, eng, threads=2)
    again = planner.make(cfg)
    c = again.conditions[0]
    assert c.stored == 4 and c.actions == ["rows"] and c.new_rows == c0.target[4:]
    assert c.rows_to_simulate == 2
    for cond in again.conditions:
        if not cond.done:
            simulate.execute(cfg, cond, eng, threads=2)
    whole = planner.make(cfg)
    assert all(x.done for x in whole.conditions)
    s = store.read(whole.conditions[0].folder)
    assert sorted(zip(s["g"].tolist(), s["c"].tolist(), strict=True)) == c0.target
    assert len(store.segments(c.folder)) == 2


def test_running_a_grown_config_simulates_only_the_difference(tmp_path):
    first = _cfg(tmp_path, "grow", sizes=[16], rates={"list": ["0.1"]})
    assert run.run(first, threads=2, display=_silent(), out=lambda s: None) == 0
    before = store.read(planner.make(first).conditions[0].folder)
    grown = _cfg(tmp_path, "grow", sizes=[16], rates={"list": ["0.1", "0.3"]})
    plan = planner.make(grown)
    assert [c.actions for c in plan.conditions] == [[], ["new"]]
    lines: list[str] = []
    assert run.run(grown, threads=2, display=_silent(), out=lines.append) == 0
    assert lines[-1].startswith("done: 1 conditions, 6 trajectories")
    after = store.read(planner.make(grown).conditions[0].folder)
    assert np.array_equal(
        before["first_passage"], after["first_passage"]
    )  # saved trajectories never change


# the marker, the lock and the refusals ---------------------------------------------------------------------------


def _foreign(folder, age=0.0, **changes):
    """A marker as a run on another machine writes it, last renewed `age` seconds ago."""
    folder.mkdir(parents=True, exist_ok=True)
    now = time.time()
    mark = {
        "command": "run",
        "config": "C:\\Projects\\x.json",
        "engine": "905e80a202852361",
        "host": "other-machine",
        "platform": "win32" if store.machine()["platform"] != "win32" else "linux",
        "pid": 4242,
        "token": "t" * 32,
        "started": now - age - 60,
        "started_text": "2026-10-25 01:00:00 -0400",
        "heartbeat": now - age,
        **changes,
    }
    (folder / store.MARKER).write_text(json.dumps(mark), encoding="utf-8")
    return mark


def test_run_marks_the_folder_while_it_writes(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, "mark", sizes=[16], rates={"list": ["0.2"]})
    seen = []
    write_study = planner.write_study

    def spy(plan, eng):  # called by run inside the lock, after the graphs are drawn
        seen.append(store.marker(plan.data))
        write_study(plan, eng)

    monkeypatch.setattr(planner, "write_study", spy)
    lines: list[str] = []
    path = tmp_path / "mark.json"
    assert run.run(cfg, threads=1, display=_silent(), out=lines.append, config_path=path) == 0
    assert seen[0]["command"] == "run" and seen[0]["config"] == str(path.resolve())
    assert seen[0]["this_machine"] and seen[0]["engine"] == engine_mod.ENGINE_ID
    assert not (tmp_path / "mark" / store.MARKER).exists()
    assert (tmp_path / "mark" / "resolved" / "study.json").exists()


def test_run_is_refused_while_another_machine_writes(tmp_path):
    cfg = _cfg(tmp_path, "busy", sizes=[16])
    _foreign(tmp_path / "busy", age=12)
    with pytest.raises(store.Busy, match="other-machine"):
        run.run(cfg, display=_silent(), out=lambda s: None)
    assert (
        not (tmp_path / "busy" / "conditions").exists()
        and not (tmp_path / "busy" / "graphs").exists()
    )
    assert (
        json.loads((tmp_path / "busy" / store.MARKER).read_text(encoding="utf-8"))["host"]
        == "other-machine"
    )


def test_sizes_not_switched_on_and_problems_stop_the_run(tmp_path):
    cfg = _cfg(tmp_path, "s", sizes=[16])
    lines: list[str] = []
    assert run.run(cfg, sizes=[16, 99], out=lines.append) == 2
    assert lines == ["--sizes: n = 99 not switched on in the config (on: 16)"]
    seeds = dict(config_mod.DEFAULTS["seeds"], circuit=5)
    first = _cfg(tmp_path, "s", sizes=[16], seeds=seeds)
    assert run.run(first, display=_silent(), out=lines.append) == 0  # a new folder
    assert (
        run.run(_cfg(tmp_path, "s", sizes=[16], seeds=seeds | {"circuit": 6}), out=lines.append)
        == 2
    )
    assert '"seeds"' in lines[-1]
    shown = []
    assert (
        run.run(
            _cfg(tmp_path, "s", sizes=[16], seeds=seeds | {"circuit": 6}),
            describe=lambda plan, sizes: [f"{len(plan.conditions)} conditions"],
            out=shown.append,
        )
        == 2
    )
    assert shown[0] == "2 conditions" and len(shown) == 1


def test_only_the_chosen_sizes_run(tmp_path):
    cfg = _cfg(tmp_path, "only", sizes=[16, 24], rates={"list": ["0.2"]})
    lines: list[str] = []
    assert run.run(cfg, threads=2, sizes=[24], display=_silent(), out=lines.append) == 0
    plan = planner.make(cfg)
    assert [(c.n, c.done) for c in plan.conditions] == [(16, False), (24, True)]


def test_ctrl_c_stops_the_run_and_keeps_what_is_stored(tmp_path):
    cfg = _cfg(tmp_path, "stop", sizes=[16], rates={"list": ["0.2"]})
    plan = planner.make(cfg)
    work = [c for c in plan.conditions if not c.done]
    eng = engine_mod.record()
    prog = progress.RunProgress("s", work, 1, eng["id"], every=1)

    class Interrupting(progress.Display):
        def __init__(self):
            super().__init__(stream=io.StringIO(), log_every=1e9)
            self.calls = 0

        def draw(self, prog, force=False):
            self.calls += 1
            if self.calls > 1:
                raise KeyboardInterrupt

        def close(self, prog):
            pass

    lines: list[str] = []
    run.draw_graphs_first(cfg, work)
    assert run.run_worker(cfg, work, eng, 1, prog, Interrupting(), lines.append) == 130
    assert lines == [
        "stopped: every stored chunk is kept; run `sparsegf2 study run` again to continue"
    ]
