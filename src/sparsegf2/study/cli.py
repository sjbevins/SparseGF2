"""The ``sparsegf2 study`` commands: the survey framework's command line.

    sparsegf2 study new NAME [--like CONFIG] [--data PATH] [--out FILE] [--force] [--json]
    sparsegf2 study check [config.json] [--json]       validate a config (nothing is read or written)
    sparsegf2 study schema [--out FILE]                a JSON Schema of the config
    sparsegf2 study options [KIND]                     every plot and analysis option, its default and meaning
    sparsegf2 study config [config.json]               the config with every default filled in
    sparsegf2 study plan [config.json] [--estimate] [--threads N] [--json]
    sparsegf2 study run [config.json] [--threads N] [--sizes N ...]
    sparsegf2 study status [config.json] [--json]      what is stored, running, drawn and analyzed
    sparsegf2 study verify [config.json] [--samples N] [--seed S] [--adopt] [--threads N]
    sparsegf2 study digest DIR [--sample K] [--json]   canonical digests of a data folder

plan     checks the config, lists what will be simulated (per condition: new, more rows, an extension to a larger
         depth, a new observable) and stores the resolved values under <data>/resolved/. Simulates nothing;
         --estimate times a few trajectories per (n, beta) and projects the run time.
run      does what plan lists. Every chunk of trajectories is written as soon as it is done, so an interrupted run
         resumes where it stopped. --sizes: only these sizes (of those switched on).
verify   reruns randomly chosen stored trajectories from scratch and compares them bit for bit (first passages,
         final layers, stops, contiguous distances, N_log, first touches, I(i:R) at the stored site layers, graphs).
         --adopt: if every rerun is identical, record this SparseGF2 as an engine the data folder takes
         (resolved/engines.json); trajectory files are never rewritten.

digest   the canonical digests (sparsegf2.study.digest) of every stored condition, K sampled trajectories of each
         and the whole folder: equal digests mean bit-for-bit equal trajectories, however they were stored.

``plot``, ``analyze`` and ``all`` belong to the optional plotting and analysis layer, which this SparseGF2 does not
have yet: they are registered and say so (exit status 2).

The config path defaults to config.json in the current folder. Exit status: 0 done, 2 a config or data problem (the
message says what to change), 1 a mismatch or an internal error, 130 stopped (Ctrl+C).
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import importlib.util
import io
import json
import os
import sys
import time
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from sparsegf2.study import config as config_mod
from sparsegf2.study import digest as digest_mod
from sparsegf2.study import engine as engine_mod
from sparsegf2.study import extras as extras_mod
from sparsegf2.study import (
    graph_measures,
    planner,
    progress,
    run,
    samecircuits,
    simulate,
    store,
    tune,
)

ENGINES_FILE = run.ENGINES_FILE  # <data>/resolved/: the engines adopted after `verify --adopt`
ADOPT_MIN = 20  # trajectories that must be reproduced before an engine is adopted
POOL_SECONDS = (
    3.5  # starting the processes of a parallel graph draw (32 on Windows, measured 2026-10-24)
)
STOP_PILOT_WAVES = (
    2  # under a stop rule a pilot is this many waves of trajectories, one chunk (estimate)
)
LAYER_MISSING = (
    "the optional plotting and analysis layer is not installed in this SparseGF2 "
    "(it comes after the study core)"
)
OPTIONS_KINDS = [
    "heatmap",
    "condition",
    "curves",
    "depth",
    "onset",
    "T_half",
    "G_long",
    "laplacian_spectrum",
    "graph_measures",
]

hms = run.hms
accepted_engines = run.accepted_engines


def _layer(name: str):
    """A module of the optional plotting and analysis layer (plots, onset_fss, graph_spectra), or None while this
    SparseGF2 does not have it."""
    if importlib.util.find_spec(f"sparsegf2.study.{name}") is None:
        return None
    return importlib.import_module(f"sparsegf2.study.{name}")


def _graph_module(spec: dict, spectra):
    """The module that runs a graph analysis of this kind: graph_measures belongs to the core, the Laplacian
    spectrum to the optional layer (graph_spectra, or None while it is not installed)."""
    return graph_measures if spec["kind"] == "graph_measures" else spectra


class _Silent:
    """A progress object that shows nothing (estimate with --json)."""

    def __getattr__(self, name):
        return lambda *a, **k: None

    def fmt_where(self, *parts) -> str:
        return ""


def _threads(cfg: dict, override) -> int | None:
    """A fixed thread count for commands that do not tune (verify): None (every thread) for "all" and "auto"."""
    t = override if override is not None else cfg["run"]["threads"]
    return None if t in ("all", "auto") else int(t)


# ---------------------------------------------------------------------------
# plan
# ---------------------------------------------------------------------------


def _work(conds) -> str:
    work: dict = {}
    for c in conds:
        for a in c.actions or ["done"]:
            work[a] = work.get(a, 0) + 1
    return ", ".join(f"{v} {k}" for k, v in sorted(work.items()))


def _record_label(cfg: dict) -> str:
    cap = cfg.get("dcont_cap")
    return ", ".join(
        f"{r} (capped at {cap}: min(d_cont, {cap}))"
        if r == "d_cont" and cap is not None
        else f"site_information at T = {_site_label(cfg['site_depths'])}"
        if r == "site_information"
        else f"{r} at T = {_site_label(cfg['extras'][r]['depths'])}"
        if r in extras_mod.KINDS
        else r
        for r in cfg["record"]
    )


def _site_label(d) -> str:
    """Site layers in words: "4, 8, 16", or per size "n=64: 4, 8; default: 8"."""
    if isinstance(d, list):
        return ", ".join(map(str, sorted(d)))
    return "; ".join(
        f"{k if k == 'default' else f'n={k}'}: " + ", ".join(map(str, sorted(v)))
        for k, v in sorted(
            d.items(),
            key=lambda kv: (kv[0] == "default", int(kv[0]) if kv[0].isdigit() else 0),
        )
    )


def _depth_label(spec) -> str:
    """A depth spec in words: "32 x n", "1024 layers", "table, default 32 x n"."""
    if isinstance(spec, int):
        return f"{spec} layers"
    if "table" in spec:
        return "table" + (f", default {_depth_label(spec['default'])}" if "default" in spec else "")
    return f"{spec['coefficient']} x {spec['scaling']}"


def _per_beta(plan, values: dict) -> str:
    """{(n, stratum key): layers} in size order: "128, 256" where every beta shares each size's value, else one list
    per beta, "beta=0: 4096, 4096; beta=1: 1024, 1024"."""
    sizes = sorted({n for n, _ in values})
    keys = list(dict.fromkeys(k for _, k in values))
    if all(len({values[(n, k)] for k in keys if (n, k) in values}) == 1 for n in sizes):
        return ", ".join(str(next(values[(n, k)] for k in keys if (n, k) in values)) for n in sizes)
    labels = {pt.key: pt.key_label for pt in plan.points}
    return "; ".join(
        f"{labels.get(k, k)}: " + ", ".join(str(values.get((n, k), "-")) for n in sizes)
        for k in keys
    )


def _engine_line(plan) -> str | None:
    """A plan line when this SparseGF2 is not the data folder's engine (None otherwise, and for a new folder)."""
    if not plan.stored_study:
        return None
    eng = engine_mod.record()
    stored = plan.stored_study.get("engine", {}).get("id")
    if eng["id"] == stored:
        return None
    if eng["id"] in accepted_engines(plan):
        return f"engine   {eng['id']}, adopted for this data folder (made with {stored})"
    name = Path(plan.cfg.get("_source") or "config.json").name
    return (
        f"engine   {eng['id']} is not this data folder's ({stored}): `run` refuses it until "
        f"`sparsegf2 study verify {name} --adopt` reproduces stored trajectories with it"
    )


def describe(plan, sizes=None) -> list[str]:
    """What plan and run print; sizes: list only these sizes' conditions (run --sizes)."""
    cfg = plan.cfg
    shown = sorted(cfg["sizes"] if sizes is None else sizes)
    s = planner.summary(plan)
    C = cfg["circuit"]["circuits_per_graph"]
    lines = [
        f"study    {cfg['study']}",
        f"config   {cfg.get('_source') or Path(cfg['_dir']) / 'config.json'}",
        f"data     {plan.data}" + ("" if plan.stored_study else "  (new)"),
        f"betas    {', '.join(p.key_label for p in plan.points)}"
        if len(plan.points) <= 8
        else f"betas    {len(plan.points)}: {plan.points[0].key_label} ... {plan.points[-1].key_label}",
        f"sizes    {', '.join(map(str, sorted(cfg['sizes'])))};  depth T = "
        + _per_beta(plan, plan.depth.by_stratum)
        + f"  ({_depth_label(cfg['depth'])})"
        + (f";  off: {', '.join(map(str, cfg['sizes_off']))}" if cfg.get("sizes_off") else ""),
    ]
    if plan.stops:
        rule = cfg["circuit"]["stop_at_distance"]
        stopped = sum(c.stopped for c in plan.conditions)
        lines.append(
            f"stop     each trajectory at the first layer t >= H1 by which d_cont >= {rule['at_least']} was "
            f"seen; H1 = {_per_beta(plan, {k: v['not_before'] for k, v in plan.stops.items()})}  "
            f"({_depth_label(rule['not_before'])})"
            + (f";  {stopped:,} stored rows stopped so" if stopped else "")
        )
    if cfg.get("record_off"):
        lines.append(f"record   off: {', '.join(cfg['record_off'])}")
    if plan.mixture:
        smp = cfg["sampling"]
        lines.append(
            f"sampling mixture: allocation {next(iter(smp['allocation']))}, anchor graphs "
            f"{next(iter(smp['anchor_graphs']))}, coverage tolerance {smp['coverage_tolerance']}; {C} "
            f"circuit(s) per graph;  record {_record_label(cfg)}"
        )
        for n in shown:
            d = plan.designs[n]
            conds = [c for c in plan.conditions if c.n == n]
            strata = sum(1 for f in d["fixed_m_graphs"] if f)
            lines.append(
                f"  n={n:<5d} {sum(d['anchor_graphs']):,} anchor graphs + {sum(d['fixed_m_graphs']):,} in "
                f"{strata} fixed-m strata = {d['graphs']:,} (quotas {sum(d['quotas']):,}), min N_eff "
                f"{d['ess_min']:.1f};  {len(conds):,} conditions: {_work(conds)};  "
                f"{sum(c.rows_to_simulate for c in conds):,} trajectories to simulate"
            )
    else:
        G = sorted({planner.graphs_for(cfg, n) for n in cfg["sizes"]})
        lines.append(
            f"graphs   {'/'.join(map(str, G))} per (n, beta), {C} circuit(s) each;  record "
            f"{_record_label(cfg)}"
        )
        for n in shown:
            for pt in plan.points:
                r = plan.rates[(n, pt.key)]
                conds = [c for c in plan.conditions if c.n == n and c.stratum.key == pt.key]
                lines.append(
                    f"  n={n:<5d} {pt.key_label:<24s} {len(r):3d} rates {r[0]}..{r[-1]}   {_work(conds)}   "
                    f"{sum(c.rows_to_simulate for c in conds):,} trajectories to simulate"
                )
    want = cfg.get("dcont_cap")
    if "d_cont" in cfg["record"] and want is not None:
        kept: dict = {}  # what stored conditions hold beyond the config's cap, and keep
        for c in plan.conditions:
            if c.stored and not c.rerecord and c.dcont_cap != want:
                kept.setdefault(c.dcont_cap, set()).add(c.n)
        for cap, ns in sorted(kept.items(), key=lambda kv: (kv[0] is not None, kv[0] or 0)):
            what = "the full distance" if cap is None else f"min(d_cont, {cap})"
            lines.append(
                f"d_cont   n = {', '.join(map(str, sorted(ns)))}: stored with {what}, kept for their new "
                "rows (never downgraded)"
            )
    why: dict = {}  # the new observables some stored condition lacks: it is recorded again
    for c in plan.conditions:
        for r in c.rerecord:
            if r != "d_cont":
                why[r] = why.get(r, 0) + 1
    if why:
        lines.append(
            "rerecord "
            + ", ".join(f"{r} missing in {k:,} stored condition(s)" for r, k in why.items())
            + ": recorded again with everything they store"
        )
    eng_line = _engine_line(plan)
    if eng_line:
        lines.append(eng_line)
    b = s["by_work"]
    lines.append(
        f"conditions {s['conditions']}: {b['done']} done, {b['new']} new, {b['rows']} with more rows, "
        f"{b['extend']} to extend, {b['rerecord']} to rerecord;  {s['trajectories_to_simulate']:,} "
        "trajectories to simulate"
    )
    if sizes is not None:
        conds = [c for c in plan.conditions if c.n in shown]
        lines.append(
            f"this run n = {', '.join(map(str, shown))} only (--sizes): {len(conds):,} conditions "
            f"({_work(conds)});  {sum(c.rows_to_simulate for c in conds):,} trajectories to simulate"
        )
    lines += _layer_lines(plan)
    for p in plan.problems:
        lines.append(f"PROBLEM: {p}")
    return lines


def _layer_lines(plan) -> list[str]:
    """The plan's lines about the config's plots and analyses: what is drawn and what waits for data, by the optional
    plotting and analysis layer; without it, a line saying it is not there."""
    cfg = plan.cfg
    plots = _layer("plots")
    onset_fss = _layer("onset_fss")
    graph_spectra = _layer("graph_spectra")
    lines = []
    for spec in cfg["plots"]:
        if not spec.get("enabled", True):
            lines.append(f"plot {spec['name']}: off")
        elif plots is None:
            lines.append(f"plot {spec['name']}: {spec['kind']}, not drawn ({LAYER_MISSING})")
        else:
            st = plots.status(plan, spec)
            what = spec["quantity"] if spec["kind"] == "heatmap" else f"{spec['kind']} figures"
            lines.append(
                f"plot {spec['name']}: {what}, {st['figures']} figure(s), "
                + (f"{len(st['blocked'])} waiting for data" if st["blocked"] else "data ready")
            )
    for spec in cfg["analyses"]:
        if not spec.get("enabled", True):
            lines.append(f"analysis {spec['name']}: off")
        elif onset_fss is None:
            lines.append(f"analysis {spec['name']}: {spec['kind']}, not run ({LAYER_MISSING})")
        else:
            try:
                _, sizes, rates, lacking = onset_fss.selection(plan, spec)
                state = (
                    f"{len(lacking)} of {len(sizes) * len(rates)} conditions waiting for data"
                    if lacking
                    else "data ready"
                )
                lines.append(
                    f"analysis {spec['name']}: {spec['kind']}, n = {', '.join(map(str, sizes))}, "
                    f"{len(rates)} rates, {state}"
                )
            except ValueError as e:
                lines.append(f"analysis {spec['name']}: {e}")
    for spec in cfg["graph_analyses"]:
        if not spec.get("enabled", True):
            lines.append(f"graph analysis {spec['name']}: off")
        elif _graph_module(spec, graph_spectra) is None:
            lines.append(
                f"graph analysis {spec['name']}: {spec['kind']}, not run ({LAYER_MISSING})"
            )
        else:
            st = _graph_module(spec, graph_spectra).status(plan, spec)
            lines.append(
                f"graph analysis {spec['name']}: {spec['kind']}, n = {', '.join(map(str, st['sizes']))}, "
                f"{len(st['betas'])} beta(s); {st['stored']} of {st['strata']} graph ensembles stored"
            )
    return lines


def estimate(plan, setting, prog=None, pilot_rates=5, ratio=2.0, max_pilots=16) -> dict:
    """Time a few trajectories at some rates per (n, beta) and project the run time of the planned work.

    Pilot: as many trajectories as there are threads, run together over 0..T at one rate (nothing written). A wave of
    that many trajectories takes about the pilot's wall time W(p); a condition with R new trajectories takes
    (R / threads) W(p), an extension of R trajectories (R / threads) (W / L) T, with L the pilot's longest trajectory
    in layers. Under a stop rule the trajectories end at very different layers (each at max(H1, T_ex), or at its
    purification), so a pilot is STOP_PILOT_WAVES waves of real trajectories run with the rule as one chunk, W is its
    wall time per wave (the stops and the threads left idle by uneven trajectories included), and the time per layer
    of an extension is W / (the pilot's mean layers per trajectory): extensions are priced to T (pessimistic).
    Pilots start at `pilot_rates` evenly spaced rates of each (n, beta); wherever W changes by more than `ratio` between
    neighboring pilots, the rate halfway between them is piloted too (at most `max_pilots` per (n, beta)), so the drop
    of W at the transition is resolved. W and the time per layer are interpolated log-linearly in p.
    setting: the run's threads ("auto", "all" or a number); with "auto" each size n >= tune.TUNE_MIN_N is tuned
    first (tune.best_threads) and piloted at its fastest count, as `run` will run it."""
    all_threads = run.thread_count(None)
    work = [c for c in plan.conditions if not c.done]
    if not work:  # the same keys as a full estimate: nothing to simulate takes no time
        return {
            "threads": setting,
            "threads_by_size": {},
            "pilot_seconds": 0.0,
            "pilots": [],
            "conditions": {},
            "total_seconds": 0.0,
            "by_size": {str(n): 0.0 for n in plan.cfg["sizes"]},
            "made": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
    prog = prog or _Silent()
    prog.set_now("compiling the kernels (once)")
    c0 = work[0]
    list(
        simulate.chunks(
            plan.cfg, c0.stratum, c0.n, c0.p, c0.target[:1], 4, 1, simulate.record_of(plan.cfg, c0)
        )
    )
    by_size: dict = {}  # n -> threads
    tuning: dict = {}  # n -> {threads: layers per second}

    def threads_at(c) -> int:
        if c.n not in by_size:
            t = tune.fixed(setting, all_threads, c.n)
            if t is None:
                prog.set_now(f"tuning the threads at n={c.n}")
                simulate.graphs(
                    plan.cfg,
                    c.stratum,
                    c.n,
                    min(len(c.target), tune.ROWS_PER_THREAD * all_threads),
                )
                t, tuning[c.n] = tune.best_threads(plan.cfg, c, all_threads)
                prog.set_last(
                    f"n={c.n}: {t} threads ("
                    + ", ".join(f"{k}: {v:,.0f}" for k, v in tuning[c.n].items())
                    + " layers/s)"
                )
            by_size[c.n] = t
        return by_size[c.n]

    groups: dict = {}  # pilots per (n, beta), or in a mixture per (n, ninth of beta or m / 2n)
    for c in work:
        st = c.stratum
        key = (
            st.key
            if not plan.mixture
            else round(8 * (st.m / (2 * c.n) if st.kind == "fixed_m" else st.float))
        )
        groups.setdefault((c.n, key), []).append(c)
    pilots: list = []
    seconds: dict = {}
    drawing: dict = {}  # seconds to draw the graphs not cached yet
    t_start = time.perf_counter()

    places = max(len(c.p.split(".")[1]) if "." in c.p else 0 for c in work)
    w_label = max(len(c.stratum.key_label) for c in work)
    w_n = len(str(max(c.n for c in work)))
    budget = [1.0]  # the part of the current group's unit still to advance

    def where(c):
        return (
            f"n={c.n:>{w_n}d} {c.stratum.key_label:<{w_label}s} p={float(Fraction(c.p)):.{places}f}"
        )

    def pilot(c):
        nthreads = threads_at(c)
        prog.set_now(f"pilot {where(c)}")
        rows = c.target[: min(nthreads * (STOP_PILOT_WAVES if c.stop else 1), len(c.target))]
        # before the clock: a cost per condition, not per wave
        simulate.graphs(plan.cfg, c.stratum, c.n, len(rows))
        t0 = time.perf_counter()
        longest, layers, stopped = 0, 0, 0
        for ch in simulate.chunks(
            plan.cfg, c.stratum, c.n, c.p, rows, c.T, nthreads, simulate.record_of(plan.cfg, c)
        ):
            longest = max(longest, int(ch["final_layer"].max()) + 1)
            layers += int((ch["final_layer"] + 1).sum())
            stopped += 0 if ch.get("stopped") is None else int(ch["stopped"].sum())
        w = (time.perf_counter() - t0) * nthreads / len(rows)  # a full wave's time
        # one trajectory's seconds per layer
        per_layer = w * len(rows) / layers if c.stop else w / longest
        pilots.append(
            {
                "n": c.n,
                "stratum": c.stratum.key,
                "p": c.p,
                "rows": len(rows),
                "wave_seconds": w,
                "longest": longest,
                "mean_layers": layers / len(rows),
            }
            | ({"stopped": stopped} if c.stop else {})
        )
        prog.count("pilots")
        prog.advance(min(1 / max_pilots, max(0.0, budget[0])))
        budget[0] -= 1 / max_pilots
        prog.set_last(
            f"{where(c)}  {len(rows):>3d} trajectories  {w:8.2f} s per wave  longest {longest:>7,d} layers"
            + (f"  mean {layers / len(rows):>9,.1f}  stopped {stopped}" if c.stop else "")
        )
        return w, per_layer

    for (n, _key), every in sorted(groups.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        count: dict = {}
        for c in every:
            count[c.stratum.key] = count.get(c.stratum.key, 0) + 1
        # piloted: the group's stratum with the most conditions
        rep = max(count, key=lambda k: (count[k], k))
        budget[0] = 1.0
        conds = sorted((c for c in every if c.stratum.key == rep), key=lambda c: store.p_float(c.p))
        measured = {
            int(i): pilot(conds[int(i)])
            for i in sorted(
                set(
                    np.linspace(0, len(conds) - 1, min(pilot_rates, len(conds))).round().astype(int)
                )
            )
        }
        while len(measured) < max_pilots:
            idx = sorted(measured)
            gaps = [
                (a, b)
                for a, b in zip(idx, idx[1:], strict=False)
                if b - a > 1
                and max(measured[a][0], measured[b][0])
                > ratio * min(measured[a][0], measured[b][0])
            ]
            if not gaps:
                break
            a, b = max(gaps, key=lambda ab: abs(np.log(measured[ab[0]][0] / measured[ab[1]][0])))
            measured[(a + b) // 2] = pilot(conds[(a + b) // 2])
        idx = sorted(measured)
        ps = [store.p_float(conds[i].p) for i in idx]
        logW = np.log([measured[i][0] for i in idx])
        logPL = np.log([measured[i][1] for i in idx])
        prog.advance(max(0.0, budget[0]))
        for c in every:
            x = store.p_float(c.p)
            w, pl = float(np.exp(np.interp(x, ps, logW))), float(np.exp(np.interp(x, ps, logPL)))
            fresh = max(c.stored, len(c.target)) if c.rerecord else len(c.new_rows)
            ext = 0 if c.rerecord else sum(len(r) for r in c.extend.values())
            nt = by_size[n]
            seconds[f"n{n}_{c.stratum.tag}_p{c.p}"] = fresh / nt * w + ext / nt * pl * c.T
        for st in {c.stratum.key: c.stratum for c in every}.values():  # graphs not cached yet
            need = max(
                (
                    max(g for g, _ in c.target) + 1
                    for c in every
                    if c.stratum.key == st.key and c.target
                ),
                default=0,
            )
            missing = need - simulate.cached_graph_count(plan.cfg, st, n)
            if missing > 0:
                from sparsegf2.study import fastgraph

                t0 = time.perf_counter()
                # one draw as `run` draws, not stored
                fastgraph.draw(st, n, need + 1000, plan.cfg["seeds"]["graph"])
                one = time.perf_counter() - t0
                parallel = (
                    missing >= simulate.PARALLEL_DRAW and missing * n >= simulate.PARALLEL_WORK
                )
                par = min(os.cpu_count() or 1, 32) if parallel else 1
                drawing[f"n{n}_{st.tag}"] = missing * one / par + (
                    POOL_SECONDS if parallel else 0.0
                )
    out = {
        "threads": setting,
        "threads_by_size": {str(n): t for n, t in sorted(by_size.items())},
        "tuning": {str(n): {str(t): r for t, r in v.items()} for n, v in tuning.items()},
        "pilot_seconds": time.perf_counter() - t_start,
        "pilots": pilots,
        "conditions": seconds,
        "graphs": drawing,
        "total_seconds": sum(seconds.values()) + sum(drawing.values()),
        "by_size": {
            str(n): sum(v for k, v in (seconds | drawing).items() if k.startswith(f"n{n}_"))
            for n in plan.cfg["sizes"]
        },
        "made": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    planner._atomic_json(plan.data / "resolved" / "estimate.json", out)
    prog.set_now("done")
    return out


def cmd_plan(args) -> int:
    cfg = config_mod.load(args.config)
    plan = planner.make(cfg)
    planner.write(plan)
    lines = describe(plan)
    est = None
    if args.estimate:
        work = [c for c in plan.conditions if not c.done]
        groups = len(
            {
                (
                    c.n,
                    c.stratum.key
                    if not plan.mixture
                    else round(
                        8
                        * (
                            c.stratum.m / (2 * c.n)
                            if c.stratum.kind == "fixed_m"
                            else c.stratum.float
                        )
                    ),
                )
                for c in work
            }
        )
        setting = tune.policy(cfg, args.threads)
        prog = progress.StepProgress(
            f"estimate {cfg['study']} | {run.threads_label(setting)}", max(groups, 1)
        )
        prog.count("pilots", 0, width_of=16 * max(groups, 1))
        if args.json:
            est = estimate(plan, setting)
        else:
            with progress.Ticker(progress.Display(), prog):
                est = estimate(plan, setting, prog)
    if args.json:
        print(
            json.dumps(
                {
                    "ok": not plan.problems,
                    "status": 2 if plan.problems else 0,
                    "summary": planner.summary(plan),
                    "problems": plan.problems,
                    "data": str(plan.data),
                    "estimate": est
                    and {
                        k: est[k]
                        for k in ("threads", "threads_by_size", "total_seconds", "by_size")
                    },
                },
                indent=1,
            )
        )
    else:
        print("\n".join(lines))
        if est is not None:
            print(
                f"estimate ({run.threads_label(est['threads'], est.get('threads_by_size'))}, "
                f"pilots took {hms(est.get('pilot_seconds', 0))}): "
                + ", ".join(f"n={n} {hms(v)}" for n, v in est["by_size"].items())
                + f";  total {hms(est['total_seconds'])}"
            )
    return 2 if plan.problems else 0


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------


def cmd_run(args) -> int:
    cfg = config_mod.load(args.config)
    sizes = getattr(args, "sizes", None) or None
    if not getattr(args, "json", False):
        return run.run(
            cfg, threads=args.threads, sizes=sizes, describe=describe, config_path=args.config
        )
    # --json: stdout carries one JSON object; the progress display goes to stderr, the messages into the object
    plan = planner.make(cfg)
    work = [c for c in plan.conditions if not c.done and (not sizes or c.n in sizes)]
    messages: list[str] = []
    t0 = time.perf_counter()
    try:
        with contextlib.redirect_stdout(sys.stderr):
            code = run.run(
                cfg,
                threads=args.threads,
                sizes=sizes,
                describe=describe,
                display=progress.Display(stream=sys.stderr),
                out=messages.append,
                config_path=args.config,
            )
    except BaseException:  # main_args prints the error's object; the messages so far go to stderr
        print("\n".join(messages), file=sys.stderr)
        raise
    seconds = time.perf_counter() - t0
    done = code == 0
    print(
        json.dumps(
            {
                "ok": done,
                "status": code,
                "study": cfg["study"],
                "data": str(plan.data),
                "engine": engine_mod.record()["id"],
                "conditions": len(work) if done else 0,
                "trajectories": sum(c.rows_to_simulate for c in work) if done else 0,
                "seconds": seconds,
                "messages": messages,
            },
            indent=1,
        )
    )
    return code


# ---------------------------------------------------------------------------
# verify
# ---------------------------------------------------------------------------


def _stored_dcont(c) -> bool:
    return all(
        store.read_segment(p, want_dcont=False)[1]["has_dcont"] for p in store.segments(c.folder)
    )


def cmd_verify(args) -> int:
    """Rerun stored trajectories and compare. With --json one object: seed, trajectories and conditions compared,
    the records compared, identical, the mismatches, and with --adopt whether the engine was adopted."""
    if not getattr(args, "json", False):
        return _verify(args, {})
    report: dict = {}
    text = io.StringIO()
    try:
        with contextlib.redirect_stdout(text):
            code = _verify(args, report)
    except BaseException:  # main_args prints the error's object; the text so far goes to stderr
        print(text.getvalue(), end="", file=sys.stderr)
        raise
    out: dict[str, Any] = {
        "ok": code == 0,
        "status": code,
        "seed": None,
        "trajectories": 0,
        "conditions": [],
        "records_compared": [],
        "identical": None,
        "mismatches": [],
        "adopt": None,
    } | report
    out["messages"] = text.getvalue().splitlines()
    print(json.dumps(out, indent=1))
    return code


def _verify(args, report: dict) -> int:
    cfg = config_mod.load(args.config)
    threads = _threads(cfg, args.threads)
    plan = planner.make(cfg)
    stored = [c for c in plan.conditions if c.stored]
    if not stored:
        print("nothing stored yet")
        report["identical"] = True
        return 0
    seed = (
        args.seed if args.seed is not None else int(np.random.SeedSequence().entropy % 2**32)  # type: ignore[operator]
    )
    rng = np.random.default_rng(seed)
    pool = [(ci, i) for ci, c in enumerate(stored) for i in range(c.stored)]
    pick = rng.choice(len(pool), size=min(args.samples, len(pool)), replace=False)
    chosen: dict = {}
    for j in sorted(pick):
        ci, i = pool[j]
        chosen.setdefault(ci, []).append(i)
    report["seed"] = seed
    report["trajectories"] = len(pick)
    print(
        f"verify: {len(pick)} trajectories from {len(chosen)} conditions "
        f"(seed {seed}; repeat with --seed {seed})"
    )
    bad: list = []
    compared_dcont = 0
    report["conditions"] = []
    mismatches: list = report.setdefault("mismatches", [])
    kinds: list = []
    for ci, idx in sorted(chosen.items()):
        c = stored[ci]
        s = store.read(
            c.folder,
            want_dcont=_stored_dcont(c),
            want_nlog=True,
            want_touch=True,
            want_sites=True,
            want_extras=True,
        )
        compared_dcont += len(idx) if s["dcont"] else 0
        rows = [(int(s["g"][i]), int(s["c"][i])) for i in idx]
        T = int(max(s["to"][i] for i in idx))
        dense = None
        if s["dcont"]:
            sel = np.isin(s["dcont_row"], idx)
            remap = {i: j for j, i in enumerate(idx)}
            dense = store.dcont_dense(
                np.array([remap[i] for i in s["dcont_row"][sel]], np.int64),
                s["dcont_start"][sel],
                s["dcont_value"][sel],
                len(idx),
                T,
            )
        got = {}
        # rerun exactly what is stored: the full distance where it is stored full (the strongest comparison), and
        # N_log, the first touches and I(i:R) at every stored site layer where they are stored
        stored_extras = extras_mod.upto(
            {
                k: {"layers": e["layers"], "params": e["params"]}
                for k, e in s.get("extras", {}).items()
            },
            T,
        )
        record = simulate.Record(
            s["dcont"],
            s["dcont_cap"],
            s["nlog"],
            tuple(s["site_layers"]),
            s["touch"],
            stored_extras or None,
        )
        others = [
            w
            for w, on in (
                ("N_log", s["nlog"]),
                ("first touches", s["touch"]),
                (
                    "I(i:R) at T = " + ", ".join(str(L) for L in s["site_layers"] if L <= T),
                    any(L <= T for L in s["site_layers"]),
                ),
                *(
                    (f"{k} at T = " + ", ".join(map(str, e["layers"])), True)
                    for k, e in stored_extras.items()
                ),
            )
            if on
        ]
        for name in (["d_cont"] if s["dcont"] else []) + others:
            if name not in kinds:
                kinds.append(name)
        for ch in simulate.chunks(cfg, c.stratum, c.n, c.p, rows, T, threads, record):
            for j, r in enumerate(ch["rows"]):
                one = {"rows": [r], "site_layers": ch["site_layers"]} | {
                    k: None if ch.get(k) is None else ch[k][j : j + 1]
                    for k in ("nlog", "first_touch", "sites")
                }
                one["extras"] = extras_mod.slice_rows(ch.get("extras"), j)
                got[r] = (
                    ch["first_passage"][j],
                    int(ch["final_layer"][j]),
                    None if ch["d0"] is None else ch["d0"][j],
                    ch.get("stopped") is not None and bool(ch["stopped"][j]),
                    one,
                )
        edges = simulate.graphs(cfg, c.stratum, c.n, max(g for g, _ in rows) + 1)
        for j, (i, r) in enumerate(zip(idx, rows, strict=True)):
            to = int(s["to"][i])
            fp, final, d0, stopped, one = got[r]
            why = []
            other = simulate.compare_records(s, one, {r: to})
            if other:
                why.append(other[1])
            if not np.array_equal(simulate._truncate(fp, to), s["first_passage"][i]):
                why.append("first passages")
            if min(final, to) != int(s["final_layer"][i]):
                why.append("final layer")
            if bool(s["stopped"][i]) != (
                stopped and final <= to
            ):  # stored stopped: the rerun does too
                why.append("stop")
            if (
                dense is not None
                and d0 is not None
                and not np.array_equal(d0[: to + 1], dense[j, : to + 1])
            ):
                why.append("contiguous distance")
            if not np.array_equal(
                np.asarray(c.stratum.graph(c.n, r[0], cfg["seeds"]["graph"]).edges), edges[r[0]]
            ):
                why.append("graph")
            if why:
                bad.append(f"{c.describe()} (g, c) = {r}: {', '.join(why)} differ")
                mismatches.append(
                    {
                        "condition": c.describe(),
                        "n": c.n,
                        "p": c.p,
                        "g": r[0],
                        "c": r[1],
                        "fields": why,
                    }
                )
        report["conditions"].append(
            {
                "condition": c.describe(),
                "trajectories": len(idx),
                "layers": T,
                "records": (["d_cont"] if s["dcont"] else []) + others,
                "identical": not any(b.startswith(c.describe()) for b in bad),
            }
        )
        print(
            f"  {c.describe()}: {len(idx)} trajectories over 0..{T}"
            + (f" (with {', '.join(others)})" if others else "")
            + ": "
            + ("identical" if not any(b.startswith(c.describe()) for b in bad) else "MISMATCH"),
            flush=True,
        )
    report["records_compared"] = ["k", *kinds]
    if cfg.get(
        "same_circuits_as"
    ):  # the circuits are another study's: identity, graphs and first passages
        same = samecircuits.check(plan)
        report["same_circuits"] = same
        print(
            f"same circuits as {same['other']}: {same['conditions_shared']} conditions shared, "
            f"{same['graphs_compared']} graphs and {same['rows_compared']} rows compared: "
            + ("identical" if same["ok"] else "MISMATCH")
        )
        bad += same["mismatches"]
    report["identical"] = not bad
    if bad:
        print("\n".join(bad))
        if getattr(args, "adopt", False):
            print("not adopted: stored trajectories differ with this engine")
            report["adopt"] = {"adopted": False, "reason": "stored trajectories differ"}
        return 1
    print(f"all {len(pick)} identical")
    if getattr(args, "adopt", False):
        return _adopt(plan, args, seed, len(pick), len(chosen), compared_dcont, report)
    return 0


def _adopt(
    plan, args, seed: int, checked: int, conditions: int, compared_dcont: int, report=None
) -> int:
    """Record this SparseGF2's engine as one the data folder takes (resolved/engines.json), after verify reproduced
    `checked` stored trajectories with it, bit for bit. Only that file is written: trajectory files never change."""
    report = {} if report is None else report
    eng = engine_mod.record()
    report["adopt"] = {"adopted": False, "engine": eng["id"]}
    stored = (plan.stored_study or {}).get("engine", {}).get("id")
    if not stored:
        print("nothing to adopt: the data folder records no engine yet")
        return 2
    if eng["id"] in accepted_engines(plan):
        print(
            f"engine {eng['id']} is already this data folder's"
            + ("" if eng["id"] == stored else " (adopted)")
        )
        report["adopt"]["already"] = True
        return 0
    if checked < ADOPT_MIN:
        print(
            f"not adopted: {checked} trajectories compared; adopting needs at least {ADOPT_MIN} (--samples)"
        )
        return 2
    if "d_cont" in plan.cfg["record"] and not compared_dcont:
        print(
            "not adopted: no compared trajectory had d_cont stored; choose another --seed or more --samples"
        )
        return 2
    path = plan.data / "resolved" / ENGINES_FILE
    with store.lock(
        plan.data,
        {
            "command": "verify --adopt",
            "config": str(Path(args.config).resolve()),
            "engine": eng["id"],
        },
    ):
        rec = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"adopted": []}
        rec["adopted"].append(
            {
                "id": eng["id"],
                "accepted_with": stored,
                "engine": eng,
                "verified": {
                    "trajectories": checked,
                    "with_d_cont": compared_dcont,
                    "conditions": conditions,
                    "seed": seed,
                    "config": str(Path(args.config).resolve()),
                    "when": time.strftime("%Y-%m-%d %H:%M:%S"),
                },
            }
        )
        planner._atomic_json(path, rec)
    report["adopt"]["adopted"] = True
    print(
        f"adopted engine {eng['id']} (sparsegf2 {eng['sparsegf2']}, commit "
        f"{eng['provenance']['git_commit'][:10]}) for {plan.data}: `run` now continues its stored "
        "trajectories with it"
    )
    return 0


# ---------------------------------------------------------------------------
# new, check, status, schema
# ---------------------------------------------------------------------------

# A new study's config: every science key explicit, values that run in minutes, d_cont capped at 2 (enough for
# d_cont >= 2 and cheap at any size), no plots or analyses (add them once the data are in).
STARTER: dict[str, Any] = {
    "betas": {"list": ["1"]},
    "sampling": {"mode": "direct", "graphs_per_beta": 1000},
    "sizes": [64, 128, 256],
    "rates": {"list": ["0.05", "0.1", "0.2"]},
    "depth": {"scaling": "const", "coefficient": 128},
    "record": ["k", {"name": "d_cont", "cap": 2}],
    "run": {"threads": "auto", "chunk": 512},
    "plots": [],
    "analyses": [],
}
SCIENCE_KEYS = (
    "graphs",
    "betas",
    "sampling",
    "sizes",
    "rates",
    "depth",
    "circuit",
    "record",
    "seeds",
    "run",
)


def cmd_new(args) -> int:
    """Write NAME.json for a new study (the starter, or the science keys of --like CONFIG), checked, and say what
    next."""
    name = args.name[:-5] if args.name.endswith(".json") else args.name
    if not config_mod.NAME.match(name):  # a ValueError: "error: ..." and status 2 (main_args)
        raise ValueError(
            f'"{name}" is not a study name: letters, digits, "_", "-", "." (it names the data folder)'
        )
    path = Path(args.out) if args.out else Path(f"{name}.json")
    if path.exists() and not args.force:
        raise ValueError(f"{path} exists; give another name, --out FILE, or --force to replace it")
    if args.like:
        base = json.loads(Path(args.like).read_text(encoding="utf-8-sig"))
        raw = {
            "study": name,
            **{k: base[k] for k in SCIENCE_KEYS if k in base},
            "plots": [],
            "analyses": [],
        }
    else:
        raw = {"study": name, **json.loads(json.dumps(STARTER))}
    if args.data:
        raw["location"] = {"data": args.data}
    cfg = config_mod.check(raw, source=str(path), base=path.resolve().parent)
    data = config_mod.path(cfg, cfg["location"]["data"])
    if (data / "conditions").exists() and any((data / "conditions").iterdir()):
        raise ValueError(
            f"a study named {name} already has data in {data}; choose another name, or use its own config"
        )
    path.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
    shown = path.name if path.resolve().parent == Path.cwd().resolve() else str(path.resolve())
    nxt = [
        f"sparsegf2 study plan {shown}",
        f"sparsegf2 study plan {shown} --estimate",
        f"sparsegf2 study run {shown}",
    ]
    if args.json:
        print(
            json.dumps(
                {"config": str(path.resolve()), "study": name, "data": str(data), "next": nxt},
                indent=1,
            )
        )
        return 0
    print(f"wrote {path.resolve()}" + (f" (the science keys of {args.like})" if args.like else ""))
    print(f"study {name}: data in {data}")
    print(
        f"  sizes {cfg['sizes']}, betas {list(cfg['betas'].get('list', ['theta grid']))}, depth "
        f"{_depth_label(cfg['depth'])}, record {_record_label(cfg)}"
    )
    print(
        "edit it (`sparsegf2 study schema` and `sparsegf2 study options` list every key; "
        "`sparsegf2 study check` after each edit), then:"
    )
    for line in nxt:
        print(f"  {line}")
    return 0


def cmd_check(args) -> int:
    """Validate a config without reading or writing any data: ok and what it asks for, or every problem."""
    here = str(Path(args.config).resolve())
    try:
        cfg = config_mod.load(args.config)
    except config_mod.ConfigError as e:
        if args.json:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "status": 2,
                        "config": here,
                        "problems": e.problems,
                        "messages": str(e).splitlines(),
                    },
                    indent=1,
                )
            )
        else:
            print(e)
        return 2
    plan = planner.make(cfg, scan=False)
    why = [
        w
        for w in (
            simulate.stop_rule_missing() if plan.stops else None,
            simulate.records_missing(cfg),
        )
        if w
    ]
    why += planner.records_problems(plan)  # site layers beyond a depth
    if why:  # the config is well formed, but this SparseGF2 cannot run it, or it asks what no run can record
        text = f"{here}: {len(why)} problem(s):\n" + "\n".join(f"  - {w}" for w in why)
        if args.json:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "status": 2,
                        "config": here,
                        "problems": why,
                        "messages": text.splitlines(),
                    },
                    indent=1,
                )
            )
        else:
            print(text)
        return 2
    rule = cfg["circuit"]["stop_at_distance"]
    out = {
        "ok": True,
        "config": here,
        "study": cfg["study"],
        "data": str(plan.data),
        "betas": [p.key for p in plan.points],
        "sizes": sorted(cfg["sizes"]),
        "depth": planner.by_size(plan, plan.depth.by_stratum),
        "stop_at_distance": rule
        and {
            "at_least": rule["at_least"],
            "not_before": planner.by_size(
                plan, {k: v["not_before"] for k, v in plan.stops.items()}
            ),
        },
        "rates": {f"n{n}_{k}": v for (n, k), v in plan.rates.items()},
        "conditions": len(plan.conditions),
        "trajectories": sum(len(c.target) for c in plan.conditions),
        "record": cfg["record"],
        "dcont_cap": cfg["dcont_cap"],
        "plots": [p["name"] for p in config_mod.active(cfg["plots"])],
        "analyses": [a["name"] for a in config_mod.active(cfg["analyses"])],
    }
    if "site_information" in cfg["record"]:  # the site layers resolved per size
        out["site_depths"] = {
            str(n): list(config_mod.site_depths(cfg, n)) for n in sorted(cfg["sizes"])
        }
    if cfg.get("extras"):  # the extra records: settings and layers resolved per size
        out["extras"] = {
            kind: {
                "settings": {k: v for k, v in spec.items() if k != "depths"},
                "depths": {
                    str(n): list(config_mod.extras_at(cfg, n).get(kind, {}).get("layers", ()))
                    for n in sorted(cfg["sizes"])
                },
            }
            for kind, spec in cfg["extras"].items()
        }
    if args.json:
        print(json.dumps(out, indent=1))
    else:
        print(
            f"ok: {out['config']}\nstudy {out['study']}, data {out['data']}\n{out['conditions']} "
            f"conditions, {out['trajectories']:,} trajectories asked (nothing read: "
            "`sparsegf2 study plan` compares with the data)"
        )
    return 0


def cmd_status(args) -> int:
    """What the data folder holds for the config: conditions done or not, a run writing now, the engine, the plots and
    the analyses (and every analysis folder there)."""
    cfg = config_mod.load(args.config)
    plan = planner.make(cfg)
    s = planner.summary(plan)
    running, writer, stale = False, None, None
    if (
        plan.data.exists()
    ):  # a run holds the data folder's lock while it writes; its marker shows it elsewhere
        try:
            with store.lock(plan.data):
                pass
        except store.Busy:
            running = True
        mark = store.marker(plan.data)
        if mark and running:
            writer = mark
        elif (
            mark
        ):  # left by a command that ended without removing it, or not renewed for STALE_SECONDS
            stale = mark
    eng = engine_mod.record()
    by_size: dict = {}
    for c in plan.conditions:
        b = by_size.setdefault(
            str(c.n),
            {
                "conditions": 0,
                "done": 0,
                "rows_asked": 0,
                "rows_stored": 0,
                "rows_stopped_on_rule": 0,
            },
        )
        b["conditions"] += 1
        b["done"] += int(c.done)
        b["rows_asked"] += len(c.target)
        b["rows_stored"] += c.stored
        b["rows_stopped_on_rule"] += c.stopped
    plots_mod = _layer("plots")
    onset_fss = _layer("onset_fss")
    graph_spectra = _layer("graph_spectra")
    pl = []
    for spec in cfg["plots"]:
        if not spec.get("enabled", True):
            pl.append({"name": spec["name"], "enabled": False})
        elif plots_mod is None:
            pl.append({"name": spec["name"], "enabled": True, "figures": None, "waiting": None})
        else:
            st = plots_mod.status(plan, spec)
            pl.append(
                {
                    "name": spec["name"],
                    "enabled": True,
                    "figures": st["figures"],
                    "waiting": len(st["blocked"]),
                }
            )
    an = []
    for spec in cfg["analyses"]:
        entry = {
            "name": spec["name"],
            "kind": spec["kind"],
            "enabled": spec.get("enabled", True),
            "output": str(plan.data / "analysis" / spec["name"]),
        }
        made = (plan.data / "analysis" / spec["name"] / "README.md").exists()
        if onset_fss is None:
            entry |= {"conditions_waiting": None, "made": made}
        else:
            try:
                _, _sizes, _rates, lacking = onset_fss.selection(plan, spec)
                entry |= {"conditions_waiting": len(lacking), "made": made}
            except ValueError as e:
                entry["problem"] = str(e)
        an.append(entry)
    gan = []
    for spec in cfg["graph_analyses"]:
        base = {
            "name": spec["name"],
            "kind": spec["kind"],
            "enabled": spec.get("enabled", True),
        }
        if _graph_module(spec, graph_spectra) is None:
            folder = plan.data / "analysis" / spec["name"]
            gan.append(
                base
                | {
                    "output": str(folder),
                    "strata": None,
                    "stored": None,
                    "made": (folder / "README.md").exists(),
                }
            )
            continue
        st = _graph_module(spec, graph_spectra).status(plan, spec)
        gan.append(
            base
            | {
                "output": str(st["out"]),
                "strata": st["strata"],
                "stored": st["stored"],
                "made": st["made"],
            }
        )
    folders = []
    adir = plan.data / "analysis"
    for f in sorted(adir.iterdir()) if adir.exists() else []:
        if f.is_dir():
            readme = f / "README.md"
            title = (
                readme.read_text(encoding="utf-8").splitlines()[0].lstrip("# ")
                if readme.exists()
                else ""
            )
            folders.append({"name": f.name, "title": title})
    out = {
        "study": cfg["study"],
        "config": str(Path(args.config).resolve()),
        "data": str(plan.data),
        "running": running,
        "writer": writer,
        "stale_marker": stale,
        "engine": eng["id"],
        "engine_accepted": eng["id"] in (accepted_engines(plan) or {eng["id"]}),
        "conditions": s["conditions"],
        "done": s["by_work"]["done"],
        "work": s["by_work"],
        "trajectories_to_simulate": s["trajectories_to_simulate"],
        "stop_at_distance": cfg["circuit"]["stop_at_distance"],
        "rows_stopped_on_rule": s["rows_stopped_on_rule"],
        "record": _record_label(cfg),
        "rerecord": {
            r: sum(r in c.rerecord for c in plan.conditions)
            for r in dict.fromkeys(r for c in plan.conditions for r in c.rerecord)
        },
        "problems": plan.problems,
        "by_size": by_size,
        "plots": pl,
        "analyses": an,
        "graph_analyses": gan,
        "analysis_folders": folders,
    }
    if args.json:
        print(json.dumps(out, indent=1))
        return 0
    writing = (
        f", a run is writing now ({store.describe_writer(writer)})"
        if writer
        else ", a run is writing now"
        if running
        else ""
    )
    print(
        f"study {out['study']}: {out['done']}/{out['conditions']} conditions done{writing};  "
        f"{out['trajectories_to_simulate']:,} trajectories to simulate"
    )
    if stale:
        print(
            f"  ignored: a marker ({store.MARKER}) of {store.describe_writer(stale)}; that command "
            "ended without removing it"
        )
    for n, b in by_size.items():
        print(
            f"  n={n:<5s} {b['done']}/{b['conditions']} done, {b['rows_stored']:,}/"
            f"{b['rows_asked']:,} rows stored"
            + (
                f", {b['rows_stopped_on_rule']:,} stopped on the rule (complete)"
                if b["rows_stopped_on_rule"]
                else ""
            )
        )
    for problem in plan.problems:
        print(f"  PROBLEM: {problem}")
    if not out["engine_accepted"]:
        print(
            f"  engine {eng['id']} is not this data folder's: `sparsegf2 study verify CONFIG --adopt` "
            "before `run`"
        )
    for p in pl:
        what = (
            "off"
            if not p["enabled"]
            else "not drawn (optional layer not installed)"
            if p["figures"] is None
            else f"{p['figures']} figure(s), {p['waiting']} waiting for data"
        )
        print(f"  plot {p['name']}: {what}")
    for a in an:
        if not a["enabled"]:
            what = "off"
        elif a.get("problem"):
            what = a["problem"]
        else:
            what = ("made" if a["made"] else "not made yet") + (
                f", {a['conditions_waiting']} conditions waiting" if a["conditions_waiting"] else ""
            )
        print(f"  analysis {a['name']}: {what}")
    for a in gan:
        if not a["enabled"]:
            what = "off"
        else:
            what = ("made" if a["made"] else "not made yet") + (
                ""
                if a["strata"] is None
                else f", {a['stored']} of {a['strata']} graph ensembles stored"
            )
        print(f"  graph analysis {a['name']}: {what}")
    if folders:
        print(f"  analysis folders in {adir}: " + ", ".join(f["name"] for f in folders))
    return 0


def cmd_schema(args) -> int:
    from sparsegf2.study import schema

    text = json.dumps(schema.json_schema(), indent=1) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"wrote {Path(args.out).resolve()}")
    else:
        print(text, end="")
    return 0


# ---------------------------------------------------------------------------
# config, options
# ---------------------------------------------------------------------------


def _dumps(v, indent: int = 0, width: int = 118) -> str:
    """JSON with an object or list on one line when it fits in `width`, one entry per line otherwise."""
    one = json.dumps(v, ensure_ascii=False)
    if len(one) + indent <= width or not isinstance(v, (dict, list)) or not v:
        return one
    pad = " " * (indent + 2)
    if isinstance(v, dict):
        body = [
            f"{pad}{json.dumps(k)}: {_dumps(x, indent + 2 + len(json.dumps(k)) + 2, width)}"
            for k, x in v.items()
        ]
        return "{\n" + ",\n".join(body) + "\n" + " " * indent + "}"
    return (
        "[\n"
        + ",\n".join(pad + _dumps(x, indent + 2, width) for x in v)
        + "\n"
        + " " * indent
        + "]"
    )


def cmd_config(args) -> int:
    """The config as the commands see it: every key, the defaults filled in."""
    cfg = config_mod.load(args.config)
    print(_dumps({k: v for k, v in cfg.items() if not k.startswith("_")}))
    return 0


def cmd_options(args) -> int:
    from sparsegf2.study import analysis_options, plot_options

    if args.kind in analysis_options.KINDS or args.kind in analysis_options.GRAPH_KINDS:
        print(analysis_options.text(args.kind))
    elif args.kind is not None:
        print(plot_options.text(args.kind))
    else:
        print(plot_options.text(None))
        print(analysis_options.text(None))
    return 0


def cmd_optional(args) -> int:
    """plot, analyze and all: the optional plotting and analysis layer, which this SparseGF2 does not have yet."""
    print(f"sparsegf2 study {args.study_command}: {LAYER_MISSING}")
    return 2


# ---------------------------------------------------------------------------
# the parser and the dispatch
# ---------------------------------------------------------------------------


def cmd_digest(args) -> int:
    data = Path(args.dir)
    if not (data / "conditions").is_dir():
        raise ValueError(f"{data}: no conditions folder (not a study data folder)")
    result = digest_mod.digest_folder(data, args.sample)
    if args.json:
        print(json.dumps(result, indent=1))
        return 0
    for name, c in result["conditions"].items():
        print(f"{name}  {c['digest']}  ({c['trajectories']} trajectories)")
        for t in c["sample"]:
            print(f"    g={t['g']} c={t['c']}  {t['digest']}")
    print(f"dataset  {result['digest']}  ({len(result['conditions'])} conditions)")
    for name, gr in result["graphs"].items():
        print(f"graphs {name}  {gr['digest']}  ({gr['graphs']} graphs)")
        for t in gr["sample"]:
            print(f"    g={t['g']}  {t['digest']}")
    return 0


_COMMANDS = {
    "digest": cmd_digest,
    "plan": cmd_plan,
    "run": cmd_run,
    "verify": cmd_verify,
    "config": cmd_config,
    "options": cmd_options,
    "new": cmd_new,
    "check": cmd_check,
    "status": cmd_status,
    "schema": cmd_schema,
    "plot": cmd_optional,
    "analyze": cmd_optional,
    "all": cmd_optional,
}


def _config_arg(p) -> None:
    p.add_argument(
        "config", nargs="?", default="config.json", help="the study config (default: config.json)"
    )


def configure(parser, parser_class=None) -> None:
    """Add the study commands as sub-commands (dest "study_command") of `parser`."""
    kw = {"parser_class": parser_class} if parser_class is not None else {}
    sub = parser.add_subparsers(dest="study_command", metavar="COMMAND", **kw)
    sub.required = True
    for name, helptext in (
        ("plan", "what will be simulated and drawn"),
        ("run", "simulate what plan lists"),
        ("verify", "rerun stored trajectories and compare"),
        ("plot", "draw the figures (optional layer, not installed)"),
        ("analyze", "run the analyses (optional layer, not installed)"),
        ("all", "run, plot and analyze (optional layer, not installed)"),
    ):
        p = sub.add_parser(name, help=helptext)
        _config_arg(p)
        if name in ("plan", "run", "verify"):
            p.add_argument(
                "--threads",
                type=int,
                default=None,
                help='simulation threads (default: the config\'s "run")',
            )
        if name == "run":
            p.add_argument(
                "--sizes",
                type=int,
                nargs="+",
                metavar="N",
                help="simulate only these sizes (switched on in the config); the plan lists only them",
            )
        if name == "plan":
            p.add_argument(
                "--estimate",
                action="store_true",
                help="time pilot trajectories and project the run time",
            )
        if name == "verify":
            p.add_argument(
                "--samples", type=int, default=20, help="trajectories to rerun (default 20)"
            )
            p.add_argument(
                "--seed",
                type=int,
                default=None,
                help="which trajectories (default: a fresh seed)",
            )
            p.add_argument(
                "--adopt",
                action="store_true",
                help="if every rerun is identical, let `run` continue the data with this SparseGF2 "
                f"(an engine other than the one that made the data; at least {ADOPT_MIN} samples)",
            )
        if name in ("plan", "run", "verify"):
            p.add_argument("--json", action="store_true", help="print one JSON object on stdout")
    p = sub.add_parser("digest", help="canonical digests of a data folder")
    p.add_argument("dir", help="a study's data folder (the one holding conditions/)")
    p.add_argument(
        "--sample",
        type=int,
        default=0,
        metavar="K",
        help="also list K trajectory digests per condition",
    )
    p.add_argument("--json", action="store_true", help="print one JSON object on stdout")
    p = sub.add_parser("new", help="start a study: write NAME.json, checked, and print what to run")
    p.add_argument("name", help="the study's name (its data folder): letters, digits, _, -, .")
    p.add_argument(
        "--like",
        metavar="CONFIG",
        help="copy the science keys (sizes, betas, rates, depth, record, ...) of this config "
        "instead of the starter; not its plots or analyses",
    )
    p.add_argument("--data", metavar="PATH", help="the data folder (default: runs/NAME)")
    p.add_argument(
        "--out", metavar="FILE", help="the config file to write (default: NAME.json here)"
    )
    p.add_argument("--force", action="store_true", help="replace the config file if it exists")
    p.add_argument("--json", action="store_true", help="print one JSON object on stdout")
    p = sub.add_parser("check", help="validate a config (nothing read or written)")
    _config_arg(p)
    p.add_argument(
        "--json",
        action="store_true",
        help="print {ok, problems} or what the config asks for, as JSON",
    )
    p = sub.add_parser("status", help="what is stored, running, drawn and analyzed")
    _config_arg(p)
    p.add_argument("--json", action="store_true", help="print one JSON object on stdout")
    p = sub.add_parser("schema", help="a JSON Schema of the config")
    p.add_argument("--out", metavar="FILE", help="write it to FILE (default: print it)")
    p = sub.add_parser("config", help="print the config with every default filled in")
    _config_arg(p)
    p = sub.add_parser(
        "options", help="list every plot and analysis option, its default and meaning"
    )
    p.add_argument(
        "kind",
        nargs="?",
        choices=OPTIONS_KINDS,
        help="only this kind of plot, analysis or graph analysis",
    )


def _failure(args, code: int, kind: str, message: str, text: str, extra: dict | None = None) -> int:
    """How a command that failed ends, returning its exit status: its text on stdout; with --json instead one object on
    stdout, {"ok": false, "status": code, "error": {"type": kind, "message": message}, "messages": the text's lines}
    (and `extra`, such as a config error's "problems"), and the text on stderr."""
    if not getattr(args, "json", False):
        print(text)
        return code
    print(text, file=sys.stderr)
    out = {
        "ok": False,
        "status": code,
        "error": {"type": kind, "message": message},
        "messages": text.splitlines(),
    }
    print(json.dumps(out | (extra or {}), indent=1))
    return code


def main_args(args: argparse.Namespace) -> int:
    """Run the parsed study command; returns the exit status. With --json an error is one JSON object on stdout too
    (_failure), whatever the command."""
    try:
        return _COMMANDS[args.study_command](args)
    except config_mod.ConfigError as e:
        return _failure(args, 2, "ConfigError", str(e), str(e), {"problems": e.problems})
    except (FileNotFoundError, NotImplementedError, ValueError, store.Busy) as e:
        return _failure(args, 2, type(e).__name__, str(e), f"error: {e}")
    except simulate.Mismatch as e:
        return _failure(args, 1, "Mismatch", str(e), f"MISMATCH: {e}")
    except (
        KeyboardInterrupt
    ):  # the simulation has its own message (run.run_worker); this covers the rest
        text = (
            "stopped (Ctrl+C): everything already stored is kept; run the command again to continue"
        )
        if getattr(args, "json", False):
            return _failure(args, 130, "Interrupted", text, text)
        print()
        print(text)
        return 130
    except Exception as e:  # internal: the sparsegf2 command reports it on stderr, or here as JSON
        if not getattr(args, "json", False):
            raise
        return _failure(args, 1, type(e).__name__, f"internal error: {e}", f"internal error: {e}")


def main(argv: Sequence[str] | None = None) -> int:
    """The study commands on their own (argv without the leading "study"); `sparsegf2 study ...` goes through
    sparsegf2.cli, which calls main_args."""
    parser = argparse.ArgumentParser(
        prog="sparsegf2 study", description=(__doc__ or "").split("\n\n")[0]
    )
    configure(parser)
    return main_args(parser.parse_args(argv))
