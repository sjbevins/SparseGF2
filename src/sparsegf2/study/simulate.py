"""Simulation of a condition (n, beta, p) of a survey, direct sampling, and the work plan asks of it.

The circuit is the ws-bank's protocol with the config's settings: purification picture, random_edges with n/2 gates
per layer, periodic, no random orientation, every layer a checkpoint (purification is tested there), stopped at
purification; the contiguous distance probe at every layer when d_cont is recorded (capped: min(d_cont, c),
SparseGF2's contiguous_distance(cap=c)). With the ws-bank's default seeds a rational beta gives that study's graphs
and trajectories (tests/study/test_simulate.py and test_simulate_fixture.py pin them against recorded values: first
passages, graphs and the digests of test_digest_golden.py); a probe never changes a trajectory.

With "circuit.stop_at_distance" the circuit also stops each trajectory at the first layer t >= H1 by which
d_cont >= c has been seen, if it still holds a code there (SparseGF2's stop_when_distance = c, stop_not_before = H1):
every value up to that layer is the run without the rule's, bit for bit, and nothing after it is known.

The other observables of "record" are probes too, and change no trajectory: N_log (SparseGF2's logical_sites) at
every layer, I(i:R) of every qubit (site_information) at the config's diagnostic depths, and the first touches
(record_first_touch). Each chunk is audited against the identities they obey (simulate._audit).

The extra records of "record" (extras.py: at_depths, erasure, prefix_information) are probes with their own checkpoints
too; prefix_information also runs the same circuits a second time with the system in the reverse order (the pass that
gives S of each complement), and refuses a chunk whose two passes differ in first passages or k.

Use: execute(cfg, condition, engine) does a planned condition's work (new rows, extensions, a new observable);
chunks(...) simulates rows over 0..T.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from sparsegf2.study import config as config_mod
from sparsegf2.study import extras as extras_mod
from sparsegf2.study import store

MEMORY_BUDGET = 2e8  # bytes of per-layer probe values held at once (rows x (T + 1) doubles)
UNKNOWN_SITE = store.UNKNOWN_SITE  # a site_information entry after a stop by the rule (unknown)


class Record(NamedTuple):
    """What a chunk records besides k: d_cont (and its cap: None, the full distance), N_log at every layer, I(i:R) at
    the layers `sites` (those up to the chunk's depth are recorded), and the first touches. A 2-tuple (d_cont, cap),
    as older callers pass it, means the rest off."""

    dcont: bool
    cap: int | None = None
    nlog: bool = False
    sites: tuple = ()
    touch: bool = False
    extras: dict | None = None  # extras.at(): kind -> {"layers", "params"}; None or empty: none


_CONFIG_CAP = object()


def config_record(cfg: dict, n: int, cap=_CONFIG_CAP) -> Record:
    """What the config records at size n (cap: d_cont's, None the full distance; default the config's)."""
    r = cfg["record"]
    return Record(
        "d_cont" in r,
        cfg.get("dcont_cap") if cap is _CONFIG_CAP else cap,
        "N_log" in r,
        config_mod.site_depths(cfg, n),
        "first_touch" in r,
        config_mod.extras_at(cfg, n) or None,
    )


def build_circuit(
    cfg: dict,
    n: int,
    T: int,
    p: str,
    edges: Any,
    record_dcont: bool,
    dcont_cap: int | None = None,
    stop: dict | None = None,
    nlog: bool = False,
    site_layers=(),
    first_touch: bool = False,
    extra_probes=(),
    reverse: bool = False,
):
    """The monitored circuit on a list of graphs (graph g = trajectory u // 2^32); dcont_cap: record min(d_cont, cap)
    instead of d_cont (None: the full distance); stop: the stop rule {"at_least": c, "not_before": H1}
    (config.stop_rule; None: none), which reads the d_cont probe. nlog: N_log at every layer; site_layers: the layers
    (0..T) at which I(i:R) of every qubit is recorded; first_touch: record the first touches. The probes and the
    first touches change no trajectory. extra_probes: more probes (extras.probes); reverse: the system in the
    reverse label order (the second pass of prefix_information; the trajectories are the same)."""
    from sparsegf2 import mipt

    c = cfg["circuit"]
    rule = {}
    if stop is not None:
        require_stop_rule()
        if not record_dcont:
            raise ValueError("the stop rule reads d_cont at every layer: record d_cont")
        rule = {"stop_when_distance": stop["at_least"], "stop_not_before": stop["not_before"]}
    probes = [mipt.contiguous_distance(cap=dcont_cap)] if record_dcont else []
    order: dict = {"system_order": list(range(n))[::-1]} if reverse else {}
    touches: dict = {}  # no key without first touches, as with an engine that predates them
    if nlog or site_layers or first_touch:
        require_records(nlog, bool(site_layers), first_touch)
        probes += [mipt.logical_sites()] if nlog else []
        probes += [mipt.site_information(checkpoints=sorted(site_layers))] if site_layers else []
        touches = {"record_first_touch": True} if first_touch else {}
    probes += list(extra_probes)
    return mipt.MonitoredCircuit(
        num_system=n,
        edges=edges,
        layers=T,
        measurement_rate=float(Fraction(p)),
        schedule=c["schedule"],
        gates_per_layer=config_mod.gates_per_layer(c, n),
        reference="purification",
        checkpoints="every_layer",
        periodic=c["periodic"],
        random_orientation=c["random_orientation"],
        probes=probes,
        stop_when_purified=c["stop_at_purification"],
        circuits_per_graph=store.STRIDE,
        **rule,
        **touches,
        **order,
    )


def records_missing(cfg: dict) -> str | None:
    """Why the installed SparseGF2 cannot record the config's N_log, site_information or first_touch (None: it can)."""
    want = [r for r in ("N_log", "site_information", "first_touch") if r in cfg["record"]]
    return (
        _missing(*(r in want for r in ("N_log", "site_information", "first_touch")))
        if want
        else None
    )


def _missing(nlog: bool, sites: bool, touch: bool) -> str | None:
    import dataclasses

    import sparsegf2
    from sparsegf2 import mipt

    lack = [
        name
        for name, want, have in (
            ("N_log (mipt.logical_sites)", nlog, hasattr(mipt, "logical_sites")),
            ("site_information (mipt.site_information)", sites, hasattr(mipt, "site_information")),
            (
                "first_touch (MonitoredCircuit(record_first_touch=))",
                touch,
                "record_first_touch" in {f.name for f in dataclasses.fields(mipt.MonitoredCircuit)},
            ),
        )
        if want and not have
    ]
    if not lack:
        return None
    return (
        f'"record" asks for {", ".join(lack)}, which the installed SparseGF2 ({sparsegf2.__file__}, version '
        f"{getattr(sparsegf2, '__version__', '?')}) lacks: install SparseGF2 with them (branch "
        '"stop-at-distance"), or remove them from "record"'
    )


def require_records(nlog: bool, sites: bool, touch: bool) -> None:
    """Refuse, with what to change, when the installed SparseGF2 lacks an observable asked for."""
    why = _missing(nlog, sites, touch)
    if why:
        raise NotImplementedError(why)


def stop_rule_missing() -> str | None:
    """Why the installed SparseGF2 cannot run "circuit.stop_at_distance" (None: it can)."""
    import dataclasses

    import sparsegf2
    from sparsegf2 import mipt

    fields = {f.name for f in dataclasses.fields(mipt.MonitoredCircuit)}
    if {"stop_when_distance", "stop_not_before"} <= fields:
        return None
    return (
        f'"circuit.stop_at_distance" needs a SparseGF2 with MonitoredCircuit(stop_when_distance=, '
        f"stop_not_before=); the installed one ({sparsegf2.__file__}, version "
        f"{getattr(sparsegf2, '__version__', '?')}) has neither: install SparseGF2 with the stop rule (branch "
        '"stop-at-distance"), or remove "circuit.stop_at_distance" from the config'
    )


def require_stop_rule() -> None:
    """Refuse, with what to change, when the installed SparseGF2 lacks the stop rule."""
    why = stop_rule_missing()
    if why:
        raise NotImplementedError(why)


def record_of(cfg: dict, cond) -> Record:
    """What a planned condition records: the config's record at its size, with d_cont's cap the condition's (a stored
    condition keeps its own), or for a rerecord what planner set (the config's and everything stored)."""
    rec = getattr(cond, "record", None)
    return rec if rec is not None else config_record(cfg, cond.n, cond.dcont_cap)


def identity(cfg: dict, point, n: int, p: str) -> dict:
    """What a condition's trajectories depend on, besides the graph index, the depth and what is recorded. A stop rule
    enters as "stop_at_distance": {"at_least": c, "not_before": H1} at this n and beta (no key without one, so the
    conditions stored before the rule existed keep their identity)."""
    c = cfg["circuit"]
    out = {
        "format": "ws-survey/1",
        "n": n,
        "stratum": point.record(),
        "p": p,
        "law": cfg["graphs"]["law"],
        "k": cfg["graphs"]["k"],
        "seeds": cfg["seeds"],
        "circuit": {
            "picture": c["picture"],
            "schedule": c["schedule"],
            "gates_per_layer": config_mod.gates_per_layer(c, n),
            "periodic": c["periodic"],
            "random_orientation": c["random_orientation"],
            "stop_at_purification": c["stop_at_purification"],
        },
    }
    stop = config_mod.stop_rule(cfg, n, point)
    if stop is not None:
        out["circuit"]["stop_at_distance"] = stop
    return out


def graphs(cfg: dict, point, n: int, count: int, on_drawn=None) -> list[np.ndarray]:
    """Graphs 0..count-1 of the stratum at size n, cached under <data>/graphs/ (drawn once; more graphs extend the
    cache). on_drawn(k): called as each batch of k missing graphs is drawn."""
    return _graph_cache(cfg, point, n, count, on_drawn)[0]


def graph_ms(cfg: dict, point, n: int, count: int) -> list[int]:
    """The rewiring attempt counts m of graphs 0..count-1 of the stratum at size n (drawn and cached if needed)."""
    return _graph_cache(cfg, point, n, count)[1]


# Drawing in worker processes pays when it saves more than starting them costs (a few seconds on Windows): at least
# PARALLEL_DRAW graphs and PARALLEL_WORK of graphs x n (fastgraph: about 2.6 ns x n per graph, so 2e6 is about 5 s
# of drawing on one core: 2000 graphs at n = 1024, 490 at n = 4096).
PARALLEL_DRAW = 64
PARALLEL_WORK = 2_000_000
SAVE_EVERY = (
    60.0  # seconds of drawing between saves of the cache, so an interrupted draw keeps what it drew
)
BLOCK_WORK = (
    64 * PARALLEL_WORK
)  # graphs x n drawn per block (one process pool each; about 5 min on one core)


def _draw(job) -> list:
    """Graphs g0..g1-1 of a stratum: (edges, attempted m, seed) each (a process-pool task)."""
    from sparsegf2.study import fastgraph

    point, n, g0, g1, seed = job
    return [fastgraph.draw(point, n, g, seed) for g in range(g0, g1)]


def draw_graphs(point, n: int, g0: int, g1: int, seed, on_drawn=None) -> list:
    """Graphs g0..g1-1 (fastgraph.draw: the bank's law, bit for bit), in worker processes when that pays (above);
    the same graphs either way, in order. A daemon process (the simulation process of `run`) may not start
    processes: there they are drawn one by one (`run` draws them first, in its own process: survey.draw_graphs_first).
    on_drawn(k): called as each batch of k graphs is drawn."""
    import multiprocessing

    todo = g1 - g0
    on_drawn = on_drawn or (lambda k: None)
    if todo < PARALLEL_DRAW or todo * n < PARALLEL_WORK or multiprocessing.current_process().daemon:
        out = []
        for a in range(g0, g1, 16):
            out += _draw((point, n, a, min(a + 16, g1), seed))
            on_drawn(min(a + 16, g1) - a)
        return out
    import os
    from concurrent.futures import ProcessPoolExecutor, as_completed

    workers = min(os.cpu_count() or 1, 32)
    bounds = np.linspace(g0, g1, min(8 * workers, todo) + 1).round().astype(int)
    jobs = [
        (point, n, int(a), int(b), seed) for a, b in zip(bounds, bounds[1:], strict=False) if b > a
    ]
    parts = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(_draw, job): job[2] for job in jobs}
        for f in as_completed(futures):
            parts[futures[f]] = f.result()
            on_drawn(len(parts[futures[f]]))
    return [x for a in sorted(parts) for x in parts[a]]


def cached_graph_count(cfg: dict, point, n: int) -> int:
    """How many graphs of the stratum at size n the cache holds."""
    path = _cache_path(cfg, point, n)
    if not path.exists():
        return 0
    with np.load(path) as z:
        return len(z["ptr"]) - 1


def _cache_path(cfg: dict, point, n: int) -> Path:
    return config_mod.path(cfg, cfg["location"]["data"]) / "graphs" / f"n{n:04d}_{point.tag}.npz"


def _graph_cache(cfg: dict, point, n: int, count: int, on_drawn=None):
    path = _cache_path(cfg, point, n)
    have = []
    if path.exists():
        with np.load(path) as z:
            # each z[...] decompresses the whole array again: read it once (once per graph took 30 s at n = 1024)
            ptr, edges = z["ptr"], z["edges"]
            have = [edges[ptr[i] : ptr[i + 1]] for i in range(len(ptr) - 1)]
            ms, seeds = list(z["attempted_m"]), [tuple(s) for s in z["seeds"]]
    else:
        ms, seeds = [], []
    if len(have) < count:
        import time

        # in blocks, saving the cache after any block when SAVE_EVERY seconds have passed since the last save
        block = max(PARALLEL_DRAW, BLOCK_WORK // n)
        saved = time.monotonic()
        while len(have) < count:
            for e, m, sd in draw_graphs(
                point, n, len(have), min(count, len(have) + block), cfg["seeds"]["graph"], on_drawn
            ):
                have.append(e)
                ms.append(m)
                seeds.append(sd)
            if len(have) >= count or time.monotonic() - saved >= SAVE_EVERY:
                _save_cache(path, have, ms, seeds)
                saved = time.monotonic()
    return have[:count], [int(m) for m in ms[:count]]


def _save_cache(path: Path, have: list, ms: list, seeds: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ptr = np.concatenate([[0], np.cumsum([len(e) for e in have])])
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(
        tmp,
        edges=np.concatenate(have),
        ptr=ptr,
        attempted_m=np.array(ms),
        seeds=np.array(seeds, dtype=np.int64),
    )
    tmp.replace(path)


def chunks(cfg: dict, point, n: int, p: str, rows: list, T: int, threads=None, record=None):
    """Simulate the rows (g, c) over layers 0..T, a chunk at a time, under the config's stop rule at (n, beta) if it
    has one; yields dicts with rows (the chunk's (g, c)), first_passage (int32, rows x (n + 1)), final_layer (int64),
    d0 (uint16, rows x (T + 1), 0 where k = 0; None when d_cont is not recorded; a row the stop rule ended holds its
    stop layer's value after it), dcont_cap (d0 holds min(d_cont, cap); None: the full distance), stop (the rule,
    or None) and stopped (with a rule: the rows it ended, at final_layer, including a row whose rule held first at T
    itself; None without one). With the other observables of the record: nlog (uint16, rows x (T + 1): N_log, 0
    where k = 0, held after a rule stop as d0 is; None when not recorded), site_layers (the layers of `sites`: the
    record's site layers up to T) and sites (uint8, rows x layers x n: I(i:R) in {0, 1, 2}, UNKNOWN_SITE after a
    rule stop; None when not recorded), first_touch (int32, rows x n: the first layer qubit i took part in a gate or
    a measurement, -1 if not by final_layer; None when not recorded), extras (the extra records at the layers <= T,
    extras.collect's kind -> {"layers", "params", "arrays"}; None when none). record: a Record (or the 2-tuple (d_cont at
    all, cap)), as record_of() gives it; default: the config's."""
    from sparsegf2.study import engine as engine_mod  # engine imports this module at import time

    rec = Record(*record) if record is not None else config_record(cfg, n)
    record_dcont, cap = rec.dcont, rec.cap
    layers = tuple(sorted(int(t) for t in rec.sites if int(t) <= T))
    ex = extras_mod.upto(rec.extras, T)
    stop = config_mod.stop_rule(cfg, n, point)
    if ex and stop is not None:
        raise ValueError(
            "the extra records (at_depths, erasure, prefix_information) need no stop rule"
        )
    rows = sorted(rows)
    if not rows:
        return
    edges = graphs(cfg, point, n, max(g for g, _ in rows) + 1)
    mc = build_circuit(
        cfg,
        n,
        T,
        p,
        edges,
        record_dcont,
        cap,
        stop,
        rec.nlog,
        layers,
        rec.touch,
        extras_mod.probes(ex),
    )
    mc_rev = None
    if "prefix_information" in ex:
        mc_rev = build_circuit(
            cfg,
            n,
            T,
            p,
            edges,
            False,
            None,
            None,
            extra_probes=extras_mod.probes({"prefix_information": ex["prefix_information"]}),
            reverse=True,
        )
    seed = list(point.run_seed(n, cfg["seeds"]["circuit"], cfg["seeds"]["measurement"]))
    chunk = cfg["run"]["chunk"]
    per_row = (
        8 * (T + 1) * (int(record_dcont) + int(rec.nlog))
        + 8 * len(layers) * n
        + extras_mod.per_row_bytes(ex, n, T)
    )
    if per_row:
        chunk = int(min(chunk, max(1, MEMORY_BUDGET // per_row)))
    extra_names = {pr.name for pr in extras_mod.probes(ex)}
    names = {pr.kind: pr.name for pr in mc.probes if pr.name not in extra_names}
    for a in range(0, len(rows), chunk):
        part = rows[a : a + chunk]
        res = mc.run(
            indices=[g * store.STRIDE + c for g, c in part], seed=seed, num_threads=threads
        )
        fp = np.asarray(res.first_passage, dtype=np.int32)
        final = np.asarray(res.final_layer, dtype=np.int64)
        k = store.k_of(fp, T)
        d0, stopped, nl0, sites, touch = None, None, None, None, None
        if record_dcont:
            d = np.asarray(res.values[names["contiguous_distance"]])
            if stop is not None:
                d, stopped = _hold_after_stop(d, fp, final, T, stop, part)
            d0 = engine_mod.to_d0(d, k, n)
        if rec.nlog:
            nl = np.array(res.values[names["logical_sites"]], dtype=float)
            if stopped is not None:
                for i in np.flatnonzero(stopped & (final < T)):
                    nl[i, final[i] + 1 :] = nl[i, final[i]]
            nl0 = to_nlog(nl, k, n)
        if layers:
            sites = to_sites(np.asarray(res.values[names["site_information"]]), n)
        if rec.touch:
            touch = np.asarray(res.first_touch, dtype=np.int32)
        got = None
        if ex:
            indices = [g * store.STRIDE + c for g, c in part]
            rev = (
                mc_rev.run(indices=indices, seed=seed, num_threads=threads)
                if mc_rev is not None
                else None
            )
            got = extras_mod.collect(res, rev, ex, n, T, fp, store.k_of(fp, T), threads)
        _audit(part, T, n, k, final, d0, nl0, layers, sites, touch)
        yield {
            "rows": part,
            "first_passage": fp,
            "final_layer": final,
            "d0": d0,
            "dcont_cap": cap if record_dcont else None,
            "stop": stop,
            "stopped": stopped,
            "nlog": nl0,
            "site_layers": layers,
            "sites": sites,
            "first_touch": touch,
            "extras": got,
        }


def to_nlog(v: np.ndarray, k: np.ndarray, n: int) -> np.ndarray:
    """N_log as uint16, audited: an integer in 0..n at every layer (NaN nowhere: a rule stop is held before), 0 where
    k = 0 (no code)."""
    if np.isnan(v).any():
        raise ValueError("N_log: NaN where a value was expected (a layer before the row's stop)")
    if np.any(v != np.round(v)) or v.min(initial=0) < 0 or v.max(initial=0) > n:
        raise ValueError("N_log: expected integers in 0..n")
    if np.any(v[k == 0] != 0):
        raise ValueError("N_log: must be 0 wherever k = 0")
    return v.astype(np.uint16)


def to_sites(v: np.ndarray, n: int) -> np.ndarray:
    """I(i:R) at the site layers (rows x layers x n) as uint8, audited: 0, 1 or 2, UNKNOWN_SITE for NaN (after a
    rule stop)."""
    v = np.asarray(v, dtype=float).reshape(v.shape[0], -1, n)
    known = ~np.isnan(v)
    if np.any(~np.isin(v[known], (0.0, 1.0, 2.0))):
        raise ValueError("site_information: expected 0, 1 or 2 bits at every qubit")
    return np.where(known, np.nan_to_num(v, nan=0.0), UNKNOWN_SITE).astype(np.uint8)


def _audit(rows, T: int, n: int, k, final, d0, nl0, layers, sites, touch) -> None:
    """The identities the recorded observables obey on every row (exact theorems; a failure is an engine or framework
    bug): d_cont >= 2 exactly where k > 0 and N_log = 0; at each site layer up to the row's last layer, the count of
    qubits with I(i:R) > 0 is N_log, every entry 0 where k = 0, nothing unknown; unknown entries only after a stop;
    first touches in -1..final_layer; in the purification picture an untouched qubit is still paired with its
    reference, so it carries I(i:R) = 2 and N_bare(t) <= N_log(t) up to the row's last layer."""

    def fail(i, what):
        raise RuntimeError(f"row (g, c) = {rows[i]}: {what}")

    t = np.arange(T + 1)
    upto = t[None, :] <= np.minimum(final, T)[:, None]  # the layers each row was simulated to
    if d0 is not None and nl0 is not None:
        bad = np.flatnonzero((((k > 0) & (nl0 == 0)) != (d0 >= 2)).any(axis=1))
        if len(bad):
            fail(bad[0], "d_cont >= 2 differs from (k > 0 and N_log = 0)")
    if sites is not None:
        for j, L in enumerate(layers):
            s = sites[:, j]
            ran = final >= L
            if np.any((s[ran] == UNKNOWN_SITE).any(axis=1)):
                fail(
                    np.flatnonzero(ran & (s == UNKNOWN_SITE).any(axis=1))[0],
                    f"I(i:R) unknown at layer {L}",
                )
            if np.any(
                (s[~ran] != UNKNOWN_SITE) & (s[~ran] != 0)
            ):  # after the row's end: unknown, or 0 (purified)
                fail(
                    np.flatnonzero(~ran & ((s != UNKNOWN_SITE) & (s != 0)).any(axis=1))[0],
                    f"I(i:R) known at layer {L} after the row ended",
                )
            if np.any(s[ran & (k[:, L] == 0)] != 0):
                fail(
                    np.flatnonzero(ran & (k[:, L] == 0) & (s != 0).any(axis=1))[0],
                    f"I(i:R) > 0 at layer {L}, k = 0",
                )
            if nl0 is not None:
                cnt = (s > 0).sum(axis=1)
                bad = np.flatnonzero(ran & (cnt != nl0[:, L]))
                if len(bad):
                    fail(bad[0], f"the qubits with I(i:R) > 0 at layer {L} are not N_log")
    if touch is not None:
        if np.any((touch < -1) | (touch > final[:, None])):
            fail(
                np.flatnonzero(((touch < -1) | (touch > final[:, None])).any(axis=1))[0],
                "a first touch outside -1..final_layer",
            )
        if nl0 is not None:
            bare = store.bare_counts(touch, T)
            bad = np.flatnonzero((upto & (bare > nl0)).any(axis=1))
            if len(bad):
                fail(bad[0], "N_bare(t) > N_log(t)")
        if sites is not None:
            for j, L in enumerate(layers):
                untouched = (touch < 0) | (touch > L)
                ran = (final >= L)[:, None]
                if np.any(ran & untouched & (sites[:, j] != 2)):
                    fail(
                        np.flatnonzero((ran & untouched & (sites[:, j] != 2)).any(axis=1))[0],
                        f"an untouched qubit with I(i:R) != 2 at layer {L}",
                    )


def _hold_after_stop(
    d: np.ndarray, fp: np.ndarray, final: np.ndarray, T: int, stop: dict, rows: list
):
    """(the probe's values with each rule-stopped row's stop-layer value held after its stop, the rows the rule ended).
    The engine leaves NaN after a stop while k_of holds k(stop) > 0. A row the engine ended before T must have met the
    rule there (a layer >= H1, d_cont >= c seen by it, a code); a row that reached T unpurified with the rule met at T
    is marked stopped too (the engine does not count a stop at its last layer), so it is never extended."""
    d = d.copy()
    live = fp[:, 0] < 0
    with np.errstate(invalid="ignore"):
        seen = np.fmax.accumulate(
            np.nan_to_num(d, nan=0.0), axis=1
        )  # the largest d_cont seen by each layer
    met = seen[np.arange(len(d)), np.minimum(final, T)] >= stop["at_least"]
    stopped = live & (final >= stop["not_before"]) & met & (final <= T)
    due = np.maximum(
        stop["not_before"], np.argmax(seen >= stop["at_least"], axis=1)
    )  # max(H1, T_ex) where met
    late = np.flatnonzero(stopped & (final != due))
    if len(late):  # the rule held before the row ended: the engine ran past its stop
        j = int(late[0])
        raise RuntimeError(
            f"row (g, c) = {rows[j]} ended at layer {int(final[j])}, but the rule ends it at "
            f"max(H1, T_ex) = {int(due[j])} (H1 = {stop['not_before']})"
        )
    for i in np.flatnonzero(live & (final < T)):
        L = int(final[i])
        if not stopped[i] or np.isnan(d[i, L]):
            raise RuntimeError(
                f"row (g, c) = {rows[i]} stopped at layer {L} without the rule's reason (H1 = "
                f"{stop['not_before']}, d_cont >= {stop['at_least']} seen by then: {bool(met[i])})"
            )
        d[i, L + 1 :] = d[i, L]
    return d, stopped


def _segment(folder, ident, t_from, t_to, engine, ch, d0_from=None):
    g = np.array([r[0] for r in ch["rows"]], np.int64)
    c = np.array([r[1] for r in ch["rows"]], np.int64)
    dcont, nlog, sites = None, None, None
    if ch["d0"] is not None:
        dcont = store.encode_runs(ch["d0"][:, t_from:], t_from)
    if ch.get("nlog") is not None:
        nlog = store.encode_runs(ch["nlog"][:, t_from:], t_from)
    if ch.get("sites") is not None:  # the site layers this segment covers
        keep = [j for j, L in enumerate(ch["site_layers"]) if t_from <= L <= t_to]
        if keep:
            sites = ([ch["site_layers"][j] for j in keep], ch["sites"][:, keep])
    held = {}
    for kind, e in (ch.get("extras") or {}).items():  # the layers this segment covers
        keep = [j for j, L in enumerate(e["layers"]) if t_from <= L <= t_to]
        if keep:
            held[kind] = {
                "layers": [e["layers"][j] for j in keep],
                "params": e["params"],
                "arrays": {name: a[:, keep] for name, a in e["arrays"].items()},
            }
    return store.write_segment(
        folder,
        ident,
        t_from,
        t_to,
        engine,
        g,
        c,
        ch["first_passage"],
        ch["final_layer"],
        dcont,
        ch.get("dcont_cap"),
        ch.get("stop"),
        ch.get("stopped"),
        nlog=nlog,
        sites=sites,
        first_touch=ch.get("first_touch"),
        extras=held or None,
    )


def _truncate(fp: np.ndarray, t: int) -> np.ndarray:
    """First passages as stored by a segment ending at layer t."""
    return np.where(fp > t, -1, fp).astype(np.int32)


def common_cap(a: int | None, b: int | None) -> int | None:
    """The cap two records of d_cont share (None: both full): min(d_cont, it) is what both determine."""
    caps = [c for c in (a, b) if c is not None]
    return min(caps) if caps else None


class Mismatch(RuntimeError):
    """A rerun disagrees with the stored trajectories."""


def _check(folder, stored: dict, ch: dict, upto: dict) -> None:
    """The chunk's rows agree with the stored rows over each row's stored layers 0..upto[row]."""
    index = {
        (int(g), int(c)): i for i, (g, c) in enumerate(zip(stored["g"], stored["c"], strict=False))
    }
    for j, r in enumerate(ch["rows"]):
        i = index.get(r)
        if i is None:
            continue
        t = upto[r]
        if not np.array_equal(_truncate(ch["first_passage"][j], t), stored["first_passage"][i]):
            raise Mismatch(
                f"{folder}: row (g, c) = {r}: rerun first passages differ from the stored ones over 0..{t}"
            )
    if ch["d0"] is not None and "dcont_row" in stored:
        want = [index[r] for r in ch["rows"] if r in index]
        if want:
            sel = np.isin(stored["dcont_row"], want)
            remap = {i: j for j, i in enumerate(want)}
            rr = np.array([remap[i] for i in stored["dcont_row"][sel]], np.int64)
            T = max(upto[r] for r in ch["rows"] if r in index)
            dense = store.dcont_dense(
                rr, stored["dcont_start"][sel], stored["dcont_value"][sel], len(want), T
            )
            rerun = ch["d0"]
            cap = common_cap(stored.get("dcont_cap"), ch.get("dcont_cap"))
            if cap is not None:  # compare what both hold: min(d_cont, the smaller cap)
                dense, rerun = np.minimum(dense, cap), np.minimum(rerun, cap)
            for j, r in enumerate([r for r in ch["rows"] if r in index]):
                k = ch["rows"].index(r)
                t = upto[r]
                if not np.array_equal(rerun[k, : t + 1], dense[j, : t + 1]):
                    raise Mismatch(
                        f"{folder}: row (g, c) = {r}: rerun contiguous distance differs over 0..{t}"
                    )
    why = compare_records(stored, ch, upto)
    if why:
        r, what = why
        raise Mismatch(
            f"{folder}: row (g, c) = {r}: the rerun and the stored {what} differ over 0..{upto[r]}"
        )


def compare_records(stored: dict, ch: dict, upto: dict):
    """The first row of the chunk whose N_log, first touches or I(i:R) differ from the stored ones over its layers
    0..upto[row] (each compared where both hold it: stored by read() with want_nlog / want_touch / want_sites, and
    recorded by the chunk), as ((g, c), what); None when every one agrees. I(i:R) is compared at the stored site
    layers <= upto[row] that the row's segment stored (read()'s site_held), entry by entry, survey_store.UNKNOWN_SITE
    included (it marks the layers after a rule stop, where the rerun stops too), so a recorded value overwritten with
    UNKNOWN_SITE is caught; a layer the row's segment did not store is skipped (without site_held: the known entries
    are compared)."""
    index = {
        (int(g), int(c)): i for i, (g, c) in enumerate(zip(stored["g"], stored["c"], strict=False))
    }
    mine = [(j, r, index[r]) for j, r in enumerate(ch["rows"]) if r in index]
    if not mine:
        return None
    if ch.get("extras") and stored.get("extras"):
        why = extras_mod.compare(stored, ch, mine, upto)
        if why:
            return why
    if ch.get("nlog") is not None and "nlog_row" in stored:
        want = [i for _, _, i in mine]
        sel = np.isin(stored["nlog_row"], want)
        remap = np.full(len(stored["g"]), -1, np.int64)
        remap[want] = np.arange(len(want))
        T = max(upto[r] for _, r, _ in mine)
        dense = store.runs_dense(
            remap[stored["nlog_row"][sel]],
            stored["nlog_start"][sel],
            stored["nlog_value"][sel],
            len(want),
            T,
        )
        for a, (j, r, _) in enumerate(mine):
            if not np.array_equal(ch["nlog"][j, : upto[r] + 1], dense[a, : upto[r] + 1]):
                return r, "N_log"
    if ch.get("first_touch") is not None and stored.get("first_touch") is not None:
        for j, r, i in mine:
            if not np.array_equal(
                store.truncate_touch(ch["first_touch"][j], upto[r]), stored["first_touch"][i]
            ):
                return r, "first touches"
    if ch.get("sites") is not None and stored.get("site_information") is not None:
        mine_layers = {L: a for a, L in enumerate(ch["site_layers"])}
        held = stored.get("site_held")
        for b, L in enumerate(stored["site_layers"]):
            at = mine_layers.get(L)
            if at is None:
                continue
            for j, r, i in mine:
                if upto[r] < L or (held is not None and not held[i, b]):
                    continue
                s = stored["site_information"][i, b]
                known = np.ones(len(s), bool) if held is not None else s != store.UNKNOWN_SITE
                if not np.array_equal(ch["sites"][j, at][known], s[known]):
                    return r, f"I(i:R) at layer {L}"
    return None


def execute(cfg: dict, cond, engine: dict, threads=None, on_chunk=None) -> dict:
    """Do a planned condition's work (planner.Condition); returns {"rows": trajectories simulated, "layers": layers
    applied} (a trajectory run to layer T applies T layers; one that purifies at t applies t). on_chunk(rows, layers)
    is called after each chunk is stored."""
    ident = identity(cfg, cond.stratum, cond.n, cond.p)
    stats = {"rows": 0, "layers": 0}

    def count(ch):
        rows, layers = len(ch["rows"]), int(ch["final_layer"].sum())
        stats["rows"] += rows
        stats["layers"] += layers
        if on_chunk is not None:
            on_chunk(rows, layers)

    if cond.rerecord:  # the stored N_log, first touches and I(i:R) are checked too (where stored)
        stored = store.read(
            cond.folder, want_nlog=True, want_touch=True, want_sites=True, want_extras=True
        )
        rows = sorted(
            {(int(g), int(c)) for g, c in zip(stored["g"], stored["c"], strict=False)}
            | set(cond.target)
        )
        upto = {
            (int(g), int(c)): int(t)
            for g, c, t in zip(stored["g"], stored["c"], stored["to"], strict=False)
        }
        T = max(
            [cond.T]
            + [t for (r, t), pur in zip(upto.items(), stored["purified"], strict=False) if not pur]
        )
        fresh = cond.folder.with_name(cond.folder.name + ".new")
        if fresh.exists():
            import shutil

            shutil.rmtree(fresh)
        for ch in chunks(cfg, cond.stratum, cond.n, cond.p, rows, T, threads, record_of(cfg, cond)):
            _check(cond.folder, stored, ch | {"d0": None}, upto)
            _segment(fresh, ident, 0, T, engine, ch)
            count(ch)
        store.replace_condition(cond.folder, fresh)
        return stats
    for ch in chunks(
        cfg, cond.stratum, cond.n, cond.p, cond.new_rows, cond.T, threads, record_of(cfg, cond)
    ):
        _segment(cond.folder, ident, 0, cond.T, engine, ch)
        count(ch)
    if cond.extend:
        stored = store.read(
            cond.folder,
            want_dcont="d_cont" in cfg["record"],
            want_nlog=True,
            want_touch=True,
            want_sites=True,
            want_extras=True,
        )
        for t_old, rows in sorted(cond.extend.items()):
            for ch in chunks(
                cfg, cond.stratum, cond.n, cond.p, rows, cond.T, threads, record_of(cfg, cond)
            ):
                early = [
                    r for r, f in zip(ch["rows"], ch["final_layer"], strict=False) if f <= t_old
                ]
                if early:  # a stored row continued only if it ran to t_old: its rerun must too
                    raise Mismatch(
                        f"{cond.folder}: row (g, c) = {early[0]}: the rerun stopped by layer {t_old}, where "
                        "the stored row ran on"
                    )
                _check(cond.folder, stored, ch, {r: t_old for r in ch["rows"]})
                _segment(cond.folder, ident, t_old + 1, cond.T, engine, ch)
                count(ch)
    return stats


def rerun(cfg: dict, point, n: int, p: str, rows: list, T: int, threads=None) -> list:
    """The rows simulated from scratch over 0..T (for verify): the chunks of chunks()."""
    return list(chunks(cfg, point, n, p, rows, T, threads))
