"""Per-layer sums over trajectories, from the change points, cached under <data>/derived/.

Over a set of trajectories with weights w_r (1 for the plain sums of a condition), at every layer t = 0..t_max:
    weight      sum_r w_r (the number of rows R for plain sums, 1 for a mixture)
    alive[t]    sum_r w_r [k_r(t) > 0] (the trajectories still holding a code)
    k_sum[t], k_sq[t]    sum_r w_r k_r(t) and sum_r w_r k_r(t)^2
    d_sum[t], d_sq[t]    the same for d_cont(t), d_cont = 0 where k = 0 (when d_cont is recorded)
    l_sum[t], l_sq[t]    the same for ell(t) = N_log(t), the qubits that expose logical information, 0 where k = 0
                         (when N_log is recorded in every segment)
Means follow: <k>/n = k_sum / (weight n); <d_cont | k > 0> = d_sum / alive; <ell | k > 0> = l_sum / alive (ell is
undefined at k = 0; stored as 0 there, so l_sum is the sum over the trajectories still holding a code).

Every sum is built from the change points: a row adds its value's change, times its weight, at the layer it changes,
and a cumulative sum gives every layer. The work grows with the number of changes, never with rows x layers. t_max is
the deepest layer at which every row is known; when every row is purified the sums are constant after t_max
(constant_after = True).

Plain sums (load): a condition's rows (g, c) with g < G and c < C (the rows the config asks for; more may be stored),
cached per condition, keyed by its segment files (names and sizes) and (G, C).

Mixture sums (mixture_load; protocol v3, Section 5): at a target beta and rate p, every graph g whose attempt count m
lies in the coverage set A = A_n(beta) gets w_g = pi_{n,beta}(m) / (c_m sum_{m' in A} pi_{n,beta}(m')), c_m the
graphs of the design with count m, shared equally by its circuits; the sums run over every stratum holding such a
graph. Cached per (n, beta, p), keyed by the segment files of every condition used and the weights.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, cast

import numpy as np

from sparsegf2.study import store

FORMAT = "survey-derived/2"


def _segments_key(h, folder: Path) -> None:
    for path in store.segments(folder):
        h.update(f"{folder.name}/{path.name} {path.stat().st_size}\n".encode())


def key_of(folder: Path, G: int, C: int) -> str:
    """What a condition's plain sums depend on: its segment files and the rows kept."""
    h = hashlib.sha256(f"{FORMAT} G={G} C={C};".encode())
    _segments_key(h, folder)
    return h.hexdigest()[:16]


def _bincount(at, weights, length: int) -> np.ndarray:
    """Weighted bincount, float64 even when empty (numpy gives int64 then)."""
    return np.bincount(at, weights=weights, minlength=length).astype(np.float64)


def weighted(data: dict, n: int, w: np.ndarray) -> dict:
    """The sums over the rows of store.read() output `data` with weights w (one per stored row; 0 leaves a row out)."""
    keep = w > 0
    live = keep & ~data["purified"]
    # every kept row is known to t_max: a row ended by a stop rule only to its final layer (survey_store.read)
    t_max = int(data["final_layer"][live].min()) if live.any() else int(data["to"][keep].max())
    L = t_max + 1
    fp = data["first_passage"][keep]
    wk = w[keep]

    # k: k(t) = (n + 1) - #{l : fp[l] <= t}; each crossing lowers k by one, from k = n + 1 before layer 0
    srt = np.sort(
        np.where(fp < 0, np.iinfo(np.int32).max, fp), axis=1
    )  # each row's crossings in layer order
    after = (n - np.arange(n + 1)).astype(np.float64)  # k just after a row's (col + 1)-th crossing
    hit = srt <= t_max
    rw = np.broadcast_to(wk[:, None], srt.shape)
    k_d = -_bincount(srt[hit], rw[hit], L)
    k2_d = _bincount(srt[hit], (rw * (after**2 - (after + 1) ** 2))[hit], L)
    k_d[0] += wk.sum() * (n + 1)
    k2_d[0] += wk.sum() * (n + 1) ** 2
    t0 = fp[:, 0]
    ok0 = (t0 >= 0) & (t0 <= t_max)
    alive_d = -_bincount(t0[ok0], wk[ok0], L)
    alive_d[0] += wk.sum()
    out = {
        "format": FORMAT,
        "n": n,
        "weight": float(wk.sum()),
        "rows": int(keep.sum()),
        "t_max": t_max,
        "constant_after": not live.any(),
        "alive": np.cumsum(alive_d),
        "k_sum": np.cumsum(k_d),
        "k_sq": np.cumsum(k2_d),
    }

    if data.get("dcont_cap") is not None:
        out["dcont_cap"] = int(
            data["dcont_cap"]
        )  # no d_sum, d_sq: means of min(d_cont, c) are not of d_cont
    elif data["dcont"] and "dcont_row" in data:
        # d_cont: each run adds its value's change from the row's previous run (0 before the first) at its start
        sel = keep[data["dcont_row"]]
        row, st = data["dcont_row"][sel], data["dcont_start"][sel]
        v = data["dcont_value"][sel].astype(np.float64)
        prev = np.concatenate([[0.0], v[:-1]])
        prev[np.concatenate([[True], row[1:] != row[:-1]])] = 0.0
        ok = st <= t_max
        wr = w[row][ok]
        out["d_sum"] = np.cumsum(_bincount(st[ok], wr * (v - prev)[ok], L))
        out["d_sq"] = np.cumsum(_bincount(st[ok], wr * (v * v - prev * prev)[ok], L))
    if data.get("nlog") and "nlog_row" in data:
        out["l_sum"], out["l_sq"] = _run_sums(
            data["nlog_row"], data["nlog_start"], data["nlog_value"], keep, w, t_max
        )
    return out


def _run_sums(row, start, value, keep, w, t_max: int) -> tuple[np.ndarray, np.ndarray]:
    """sum_r w_r x_r(t) and sum_r w_r x_r(t)^2 at t = 0..t_max from flat runs (row, start, value), sorted by row and
    start: each run adds its value's change from the row's previous run (0 before the first) at its start."""
    L = t_max + 1
    sel = keep[row]
    row, st, v = row[sel], start[sel], value[sel].astype(np.float64)
    prev = np.concatenate([[0.0], v[:-1]])
    prev[np.concatenate([[True], row[1:] != row[:-1]])] = 0.0
    ok = st <= t_max
    wr = w[row][ok]
    return (
        np.cumsum(_bincount(st[ok], wr * (v - prev)[ok], L)),
        np.cumsum(_bincount(st[ok], wr * (v * v - prev * prev)[ok], L)),
    )


def compute(folder: Path, n: int, G: int, C: int) -> dict:
    """The condition's plain sums over its rows g < G, c < C."""
    data = store.read(folder, want_dcont=_has_dcont(folder), want_nlog=True)
    keep = (data["g"] < G) & (data["c"] < C)
    if int(keep.sum()) != G * C:
        raise ValueError(
            f"{folder}: {int(keep.sum())} of the {G * C} rows g < {G}, c < {C} are stored"
        )
    return weighted(data, n, keep.astype(np.float64))


def _has_dcont(folder: Path) -> bool:
    return all(
        store.read_segment(p, want_dcont=False)[1]["has_dcont"] for p in store.segments(folder)
    )


def _cached(cache: Path, key: str, make, need: tuple = ()) -> dict:
    """The cached sums when their key matches and they hold every array in need (a cache written before a sum
    existed, such as l_sum, is made again: make() writes every sum its data allow); else make() them and cache them."""
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            meta = json.loads(bytes(z["meta"]).decode("utf-8"))
            if meta.get("key") == key and all(k in z.files for k in need):
                return {**meta, **{k: z[k] for k in z.files if k != "meta"}, "cached": True}
    out = make()
    meta = {k: v for k, v in out.items() if not isinstance(v, np.ndarray)} | {"key": key}
    arrays = {k: v for k, v in out.items() if isinstance(v, np.ndarray)}
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(cache.name + ".tmp.npz")
    np.savez_compressed(
        tmp, meta=np.frombuffer(json.dumps(meta).encode("utf-8"), np.uint8), **cast(Any, arrays)
    )
    tmp.replace(cache)
    return {**meta, **arrays, "cached": False}


def load(data_dir: Path, folder: Path, n: int, G: int, C: int, need: tuple = ()) -> dict:
    """The condition's plain sums over its rows g < G, c < C, from the cache when unchanged and holding every sum in
    need (computed and cached otherwise)."""
    return _cached(
        Path(data_dir) / "derived" / (folder.name + ".npz"),
        key_of(folder, G, C),
        lambda: compute(folder, n, G, C),
        need,
    )


def at(sums: dict, name: str, T: int) -> np.ndarray:
    """sums[name] over layers 0..T (held constant after t_max when every row is purified)."""
    if name not in sums and name.startswith("d_") and sums.get("dcont_cap") is not None:
        cap = sums["dcont_cap"]
        raise store.Capped(
            f"d_cont is stored capped at {cap} (min(d_cont, {cap})): its mean needs the full "
            'distance; record "d_cont" without a cap and run `run` to rerecord it'
        )
    if name not in sums and name.startswith("l_"):
        raise ValueError(
            'ell (N_log) is not stored in every segment of these trajectories: add "N_log" to "record" '
            "and run `run` to record it"
        )
    a = sums[name]
    if sums["t_max"] >= T:
        return a[: T + 1]
    if not sums["constant_after"]:
        raise ValueError(f"the stored trajectories are known only to layer {sums['t_max']} < {T}")
    return np.concatenate([a, np.full(T - sums["t_max"], a[-1])])


# ---------------------------------------------------------------------------
# mixture sums
# ---------------------------------------------------------------------------


def mixture_parts(plan, n: int, point) -> tuple[list[int], dict, list]:
    """At target beta = point and size n: the coverage set A, the weight of each m in A (pi(m) / (c_m Z)), and the
    strata holding graphs with m in A, each as (stratum, {g: m} of those graphs)."""
    from sparsegf2.study import bankrules

    d = plan.designs[n]
    tau = float(plan.cfg["sampling"]["coverage_tolerance"])
    beta = point.value if point.kind == "rational" else point.float
    A = bankrules.coverage_set(n, beta, tau)
    pi = bankrules.binomial_pmf_rows(n, [float(beta)])[0]
    if point.kind == "rational":
        pi = bankrules.binomial_weights(n, point.value)
    c = np.array(d["anchor_records"]) + np.array(d["fixed_m_graphs"])
    Z = float(sum(pi[m] for m in A))
    wm = {m: float(pi[m]) / (int(c[m]) * Z) for m in A if c[m] > 0}
    strata = []
    from sparsegf2.study import points as points_mod

    for j, (pt, a) in enumerate(zip(plan.points, d["anchor_graphs"], strict=False)):
        gm = {g: m for g, m in enumerate(d["anchor_ms"][j][:a]) if m in wm}
        if gm:
            strata.append((pt, gm))
    for m in A:
        f = d["fixed_m_graphs"][m]
        if f and m in wm:
            strata.append((points_mod.FixedM(m), {g: m for g in range(f)}))
    return A, wm, strata


def mixture_key(plan, n: int, point, p: str, parts=None) -> str:
    A, wm, strata = parts or mixture_parts(plan, n, point)
    h = hashlib.sha256(
        f"{FORMAT} mixture n={n} beta={point.key} p={p} C={plan.cfg['circuit']['circuits_per_graph']}"
        f" w={json.dumps(sorted(wm.items()))};".encode()
    )
    for st, gm in strata:
        h.update(f"{st.key} {sorted(gm.items())};".encode())
        _segments_key(h, plan.condition(n, st.key, p).folder)
    return h.hexdigest()[:16]


def mixture_load(
    plan, n: int, point, p: str, T: int, cache_reads: dict | None = None, need: tuple = ()
) -> dict:
    """The mixture sums at (n, beta = point, p) over layers 0..T (weights sum to 1), cached. cache_reads: an optional
    dict of store.read() results by folder, shared by the targets of one (n, p). Only the sums every stratum holds
    are kept (l_sum: N_log stored in every stratum)."""
    parts = mixture_parts(plan, n, point)
    A, wm, strata = parts
    key = mixture_key(plan, n, point, p, parts)
    C = plan.cfg["circuit"]["circuits_per_graph"]
    tag = point.tag

    def make():
        pieces = []
        for st, gm in strata:
            folder = plan.condition(n, st.key, p).folder
            data = cache_reads.get(folder) if cache_reads is not None else None
            if data is None:
                data = store.read(folder, want_dcont=_has_dcont(folder), want_nlog=True)
                if cache_reads is not None:
                    cache_reads[folder] = data
            w = np.array(
                [
                    wm[gm[int(g)]] / C if int(g) in gm and int(cc) < C else 0.0
                    for g, cc in zip(data["g"], data["c"], strict=False)
                ]
            )
            pieces.append(weighted(data, n, w))
        common = set.intersection(
            *({k for k, v in part.items() if isinstance(v, np.ndarray)} for part in pieces)
        )
        total = {k: v for k, v in pieces[0].items() if not isinstance(v, np.ndarray)}
        for k in common:
            total[k] = sum(at(part, k, T) for part in pieces)
        total["weight"] = sum(part["weight"] for part in pieces)
        total["rows"] = sum(part["rows"] for part in pieces)
        total["t_max"] = T
        total["constant_after"] = False
        return total

    return _cached(
        Path(plan.data) / "derived" / "mixture" / f"n{n:04d}_{tag}_p{p}_T{T}.npz", key, make, need
    )
