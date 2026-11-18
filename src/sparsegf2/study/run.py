"""The run of a survey: what the plan lists, simulated condition by condition into the data folder.

run(cfg, ...) is NEXT's `cmd_run` without its argument parsing: it plans, refuses what blocks a run (a changed seed, an
engine other than the data's, a changed stop rule), takes the data folder's lock and marker, draws the graphs, and
simulates every condition with work (new rows, more rows, an extension, a rerecord) in a separate process, so that the
display runs in the parent. Every chunk of trajectories is stored as soon as it is done: an interrupted run resumes
where it stopped, and growing the config (more graphs, a larger depth, another observable) runs only the difference.

Exit status as the commands': 0 done, 2 a config or data problem (the message says what to change), 1 a mismatch or an
internal error, 130 stopped (Ctrl+C). A writer already in the folder raises store.Busy.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

from sparsegf2.study import engine as engine_mod
from sparsegf2.study import planner, progress, simulate, store, tune

ENGINES_FILE = "engines.json"  # <data>/resolved/: the engines adopted after `verify --adopt`


def hms(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def thread_count(threads: int | None) -> int:
    """The threads of a setting: the given count, else every thread numba has."""
    import numba

    return threads or numba.config.NUMBA_NUM_THREADS


def threads_label(setting, by_size: dict | None = None) -> str:
    """For headers: "32 threads", or "auto threads (n=4096: 16, others 32)"."""
    if setting not in ("auto", "all"):
        return f"{setting} threads"
    every = thread_count(None)
    if setting == "all":
        return f"{every} threads"
    tuned = {int(n): t for n, t in (by_size or {}).items() if t != every}
    return "auto threads" + (
        f" ({', '.join(f'n={n}: {t}' for n, t in sorted(tuned.items()))}, others {every})"
        if tuned
        else f" ({every} below n = {tune.TUNE_MIN_N})"
    )


def accepted_engines(plan) -> set:
    """The engine ids whose trajectories this data folder takes: the one that made it, and every one adopted since by
    `verify --adopt` (each reproduced stored trajectories bit for bit)."""
    ids = set()
    stored = (plan.stored_study or {}).get("engine", {}).get("id")
    if stored:
        ids.add(stored)
    path = plan.data / "resolved" / ENGINES_FILE
    if path.exists():
        ids |= {a["id"] for a in json.loads(path.read_text(encoding="utf-8"))["adopted"]}
    return ids


def draw_graphs_first(cfg: dict, work: list) -> None:
    """Draw and cache every graph the work needs, here: the simulation runs in a daemon process, which may not start
    the processes of the parallel draw (simulate.draw_graphs)."""
    need: dict = {}  # (n, stratum key) -> (stratum, graphs needed)
    for c in work:
        rows = list(c.target)
        if c.rerecord:  # a rerecord reruns the stored rows too
            s = store.read(c.folder)
            rows += list(zip(s["g"].tolist(), s["c"].tolist(), strict=False))
        count = max(g for g, _ in rows) + 1
        key = (c.n, c.stratum.key)
        need[key] = (c.stratum, max(count, need.get(key, (None, 0))[1]))
    todo = []  # (n, stratum, cached, needed)
    for (n, _), (st, count) in sorted(need.items(), key=lambda kv: kv[0][0]):
        have = simulate.cached_graph_count(cfg, st, n)
        if have < count:
            todo.append((n, st, have, count))
    if not todo:
        return
    # the work of a graph grows as n: progress counts graphs x n
    prog = progress.StepProgress(f"graphs {cfg['study']}", sum((c - h) * n for n, _, h, c in todo))
    total = sum(c - h for _, _, h, c in todo)
    prog.count("graphs drawn", 0, total=total)
    with progress.Ticker(progress.Display(), prog):
        for n, st, have, count in todo:
            prog.set_now(f"n={n} {st.key_label}: {count - have:,} graphs ({have:,} cached)")
            t0 = time.perf_counter()

            def drawn(k, n=n):
                prog.count("graphs drawn", k)
                prog.advance(k * n)

            simulate.graphs(cfg, st, n, count, on_drawn=drawn)
            prog.set_last(
                f"n={n} {st.key_label}: {count - have:,} graphs in {hms(time.perf_counter() - t0)}"
            )


def worker(cfg, work, eng, setting, q) -> None:
    """The simulation, in its own process (the kernels hold the GIL, so the display runs in the parent). setting: the
    threads ("auto": each size n >= tune.TUNE_MIN_N tuned at its first condition, tune.best_threads). Messages on q:
    start, tuning, tuned, chunk, done, then finished, mismatch or error."""
    every = thread_count(None)
    by_size: dict = {}
    try:
        for i, c in enumerate(work):
            q.put(("start", i))
            if c.n not in by_size:
                by_size[c.n] = tune.fixed(setting, every, c.n)
                if by_size[c.n] is None:
                    q.put(("tuning", c.n))
                    by_size[c.n], rates = tune.best_threads(cfg, c, every)
                    q.put(("tuned", c.n, by_size[c.n], rates))
            stats = simulate.execute(
                cfg,
                c,
                eng,
                by_size[c.n],
                on_chunk=lambda r, n_layers, i=i: q.put(("chunk", i, r, n_layers)),
            )
            q.put(("done", i, stats["rows"], stats["layers"]))
        q.put(("finished",))
    except simulate.Mismatch as e:
        q.put(("mismatch", str(e)))
    except BaseException:  # noqa: BLE001 - reported to the parent, which decides
        import traceback

        q.put(("error", traceback.format_exc()))


def run_worker(cfg, work, eng, setting, prog, display, out: Callable = print) -> int:
    import multiprocessing as mp
    import queue as queue_mod

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    proc = ctx.Process(target=worker, args=(cfg, work, eng, setting, q), daemon=True)
    proc.start()
    outcome = None
    try:
        display.draw(prog, force=True)
        while outcome is None:
            msgs = []
            try:
                msgs.append(q.get(timeout=display.interval))
                while True:
                    msgs.append(q.get_nowait())
            except queue_mod.Empty:
                pass
            if not msgs and not proc.is_alive():
                outcome = ("error", "the simulation process ended without a message")
            for m in msgs:
                if m[0] == "start":
                    prog.start(m[1])
                elif m[0] == "chunk":
                    prog.chunk(*m[1:])
                elif m[0] == "done":
                    prog.done(*m[1:])
                elif m[0] == "tuning":
                    prog.tuning(m[1])
                elif m[0] == "tuned":
                    prog.tuned(*m[1:])
                else:
                    outcome = m
            display.draw(prog)
    except KeyboardInterrupt:
        proc.terminate()
        proc.join()
        display.close(prog)
        out("stopped: every stored chunk is kept; run `sparsegf2 study run` again to continue")
        return 130
    proc.join()
    display.close(prog)
    if outcome[0] == "finished":
        out(
            f"done: {len(work)} conditions, {prog.rows_done:,} trajectories, {prog.layers_done:,} layers applied in "
            f"{hms(prog.clock() - prog.started)} on {prog._threads_text()}; draw with `sparsegf2 study plot`"
        )
        return 0
    if outcome[0] == "mismatch":
        out(f"MISMATCH: {outcome[1]}")
        return 1
    out(f"error in the simulation process:\n{outcome[1]}")
    return 1


def check_engine(plan, eng: dict, config_name: str = "config.json") -> str | None:
    """The refusal when this SparseGF2 is not an engine the data folder takes (None when it is): the data's engine, or
    a stored condition with work made with another one, until `verify --adopt` reproduces stored trajectories."""
    stored_engine = (plan.stored_study or {}).get("engine", {}).get("id")
    accepted = accepted_engines(plan) | {eng["id"]} if not stored_engine else accepted_engines(plan)
    other = {e for c in plan.conditions if not c.done for e in c.engines} - accepted
    if (stored_engine and eng["id"] not in accepted) or other:
        return (
            f"PROBLEM: the data folder {plan.data} was made with engine {stored_engine or sorted(other)}; this "
            f"SparseGF2 is engine {eng['id']} (sparsegf2 {eng['sparsegf2']}, commit "
            f"{eng['provenance']['git_commit'][:10]}). New trajectories might not continue the stored ones: run "
            f"`sparsegf2 study verify {config_name} --adopt` (it reruns stored trajectories with this engine and "
            'adopts it if every one is identical), give the config a new "location.data", or run with the '
            "SparseGF2 that made the data."
        )
    return None


def run(
    cfg: dict,
    threads=None,
    sizes=None,
    describe: Callable | None = None,
    display=None,
    out: Callable = print,
    config_path=None,
) -> int:
    """Plan the config and simulate what it lists. threads: the setting of the command (an int; None: the config's
    "run.threads", "auto" by default); sizes: only these sizes; describe(plan, sizes) -> lines printed before the run
    (the plan's text); display: a progress.Display (default: one on stdout); out: where messages go."""
    setting = tune.policy(cfg, threads)
    if sizes:
        off = sorted(set(sizes) - set(cfg["sizes"]))
        if off:
            out(
                f"--sizes: n = {', '.join(map(str, off))} not switched on in the config (on: "
                f"{', '.join(map(str, sorted(cfg['sizes'])))})"
            )
            return 2
    plan = planner.make(cfg)
    if describe is not None:
        out("\n".join(describe(plan, sizes or None)))
    if plan.problems:
        for problem in plan.problems:
            if describe is None:
                out(problem)
        return 2
    source = str(config_path or cfg.get("_source") or Path(cfg["_dir"]) / "config.json")
    eng = engine_mod.record()
    refusal = check_engine(plan, eng, Path(source).name)
    if refusal:
        out(refusal)
        return 2
    work = [c for c in plan.conditions if not c.done and (not sizes or c.n in sizes)]
    if not work:
        out("nothing to simulate")
        return 0
    est_path = plan.data / "resolved" / "estimate.json"
    est = json.loads(est_path.read_text(encoding="utf-8")) if est_path.exists() else None
    prog = progress.RunProgress(
        cfg["study"], work, setting, eng["id"], est, every=thread_count(None)
    )
    with store.lock(
        plan.data, {"command": "run", "config": str(Path(source).resolve()), "engine": eng["id"]}
    ):
        draw_graphs_first(cfg, work)
        planner.write(plan)
        planner.write_study(plan, eng)
        return run_worker(cfg, work, eng, setting, prog, display or progress.Display(), out)
