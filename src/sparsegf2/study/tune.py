"""How many simulation threads to use at each size ("run": {"threads": "auto"}, the default).

At large n more threads than the memory system can feed make a run slower: one trajectory's tableau is about
2N x N/64 words (17 MB at n = 4096 in the purification picture), and many of them no longer fit the caches. Measured
2026-10-24 on the 16-core, 32-thread Ryzen 9 9950X3D at p = 0.01, layers per second:

    n = 1024:  13k on 1 thread, 84k on 8, 131k on 16, 161k on 32 (every thread pays)
    n = 2048:  30k on 12, 28k on 16, 27k on 32 (flat above 12)
    n = 4096:  0.7k on 1, 2.5-2.9k on 12-20, 2.0k on 24, 1.4k on 32 (32 threads take twice as long as 16)

So for each size n >= TUNE_MIN_N, best_threads times a short wave of the condition's own trajectories (TUNE_LAYERS
layers, ROWS_PER_THREAD trajectories per thread, nothing stored) at a few thread counts and keeps the fastest;
smaller sizes use every thread. An integer "threads" (or --threads) fixes the count, "all" uses every thread.
"""

from __future__ import annotations

import time

from sparsegf2.study import simulate

TUNE_MIN_N = 2048
TUNE_LAYERS = 48
ROWS_PER_THREAD = 2


def candidates(every: int) -> list[int]:
    """The thread counts tried: every thread, 3/4, 1/2, 3/8 and 1/4 of them (32, 24, 16, 12, 8 on 32)."""
    return sorted({max(1, every * k // 8) for k in (8, 6, 4, 3, 2)}, reverse=True)


def best_threads(cfg: dict, cond, every: int, on_try=None) -> tuple[int, dict]:
    """The fastest thread count for the condition's size (cond: a planner.Condition with graphs drawn for its target
    rows), and the layers per second measured at each count tried. on_try(threads, layers_per_second) after each."""
    T = min(cond.T, TUNE_LAYERS)
    rate = {}
    for t in candidates(every):
        rows = cond.target[: ROWS_PER_THREAD * t]
        t0 = time.perf_counter()
        layers = sum(
            int(ch["final_layer"].sum())
            for ch in simulate.chunks(
                cfg, cond.stratum, cond.n, cond.p, rows, T, t, simulate.record_of(cfg, cond)
            )
        )
        rate[t] = layers / max(time.perf_counter() - t0, 1e-9)
        if on_try is not None:
            on_try(t, rate[t])
    return max(rate, key=lambda t: rate[t]), rate


def policy(cfg: dict, override) -> int | str:
    """The run's thread setting: an integer (--threads, or "threads" in the config), "all" or "auto"."""
    t = override if override is not None else cfg["run"]["threads"]
    return t if t in ("all", "auto") else int(t)


def fixed(setting: int | str, every: int, n: int) -> int | None:
    """The thread count a setting gives at size n without measuring (None: it must be tuned)."""
    if setting == "all":
        return every
    if setting == "auto":
        return every if n < TUNE_MIN_N else None
    return int(setting)
