"""Fig. S4's plotted numbers: every CSV of figures/figS4, written to analysis/figS4/out/.

    python make_figS4_data.py [--data DIR] [--dataset theta50=DIR] [--out DIR] [--panels a b c]

Reads the dataset theta50 (n = 96-256 at the seven angles of Fig. 2, every layer). Definitions: README.md. 2.5-6
minutes on one core.
"""
from __future__ import annotations

import math
import sys
import time
from math import pi
from pathlib import Path

import numpy as np
from sparsegf2.study import derive, store

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common  # noqa: E402
from common import num, write  # noqa: E402

ANGLES = [0, 10, 13, 18, 23, 30, 49]  # theta_j of Fig. 2
FIT = [96, 128, 160, 192, 224, 256]  # the sizes of (c)'s fits
SHOWN = [96, 256]  # the sizes of (a) and (b)
R0 = 0.25  # the code rate
T_RANGE = (16, 1536)  # the depths drawn
FLOOR = 1.02  # (b), (c): only where <d_cont | k > 0> exceeds it (at early depths every code has d_cont = 1)


def layer_sums(st, n: int, tag: str, p: str) -> dict:
    """One condition's sums over its circuits at every layer 0..T (SparseGF2's derive.compute, from the stored change
    points): alive (circuits holding a code), k_sum, d_sum, d_sq (d_cont, 0 where k = 0)."""
    folder = store.condition_dir(st.data, n, tag, p)
    G, C = int(st.cfg["sampling"]["graphs_per_beta"]), int(st.cfg["circuit"]["circuits_per_graph"])
    s = derive.compute(folder, n, G, C)
    return {q: derive.at(s, q, st.depth(n)) for q in ("alive", "k_sum", "d_sum", "d_sq")}


def curves(sums: list, n: int) -> tuple:
    """Per layer, over the rates sorted: <k | k > 0>/n, <d_cont | k > 0>, and its standard error over the codes."""
    ps, K, Dm, Ds = [], [], [], []
    for p, s in sums:
        al, ks, ds, dq = (s[q].astype(float) for q in ("alive", "k_sum", "d_sum", "d_sq"))
        with np.errstate(invalid="ignore", divide="ignore"):
            km, dm = ks / al, ds / al
            dse = np.sqrt(np.maximum(dq / al - dm ** 2, 0) / (al - 1))
        ps.append(p)
        K.append(km / n)
        Dm.append(dm)
        Ds.append(dse)
    L = min(len(k) for k in K)
    o = np.argsort(ps)
    return (np.array(ps)[o], np.array([K[i][:L] for i in o]), np.array([Dm[i][:L] for i in o]),
            np.array([Ds[i][:L] for i in o]))


def at_rate(p, k, d, s):
    """<d_cont | k > 0> and its standard error where <k | k > 0>/n (over increasing p) first falls through R0, linear
    between the two rates; None if it does not."""
    for i in range(len(p) - 1):
        if np.isfinite(k[i]) and np.isfinite(k[i + 1]) and k[i] >= R0 > k[i + 1]:
            f = (k[i] - R0) / (k[i] - k[i + 1])
            return d[i] + f * (d[i + 1] - d[i]), s[i] + f * (s[i + 1] - s[i])
    return None


def wfit(x, y, s):
    """The slope of y against x and its standard error: least squares weighted by 1/s^2."""
    w = 1 / s ** 2
    X = np.c_[np.ones_like(x), x]
    C = np.linalg.inv(X.T @ (X * w[:, None]))
    c = C @ (X.T @ (w * y))
    return float(c[1]), float(math.sqrt(C[1, 1]))


def angle_numbers(st, j: int) -> dict:
    """theta_j's <d_cont | k > 0> at r = 0.25 at every layer of each size (rounded to 4 decimals), and alpha_T, the fit
    at one depth for every size (rounded to 4 decimals)."""
    key, tag = [(p.key, p.tag) for p in st.plan.points][j]
    dT = {}
    for n in FIT:
        p, K, Dm, Ds = curves([(float(p), layer_sums(st, n, tag, p)) for p in st.rates(n, key)], n)
        dT[n] = [at_rate(p, K[:, t], Dm[:, t], Ds[:, t]) if t > 0 else None for t in range(K.shape[1])]
    fixed = {}
    for T in range(1, min(len(v) for v in dT.values())):
        pts = [dT[n][T] for n in FIT]
        if all(v is not None and v[0] > 0 and v[1] > 0 for v in pts):
            a, ae = wfit(np.log(FIT), np.log([v[0] for v in pts]), np.array([v[1] / v[0] for v in pts]))
            fixed[T] = (round(a, 4), round(ae, 4))
    # the means as kept: rounded to 4 decimals (numpy's rounding: the values are numpy floats)
    d = {n: [None if v is None else float(round(v[0], 4)) for v in dT[n]] for n in FIT}
    return {"d": d, "alpha_T": fixed}


def gamma_curve(d: list) -> tuple[list, list]:
    """gamma = d ln<d_cont>/d ln T at T = 16..1536: the difference between layers round(T/1.25) and round(1.25 T) of the
    rounded means, where the upper layer exists and its mean exceeds FLOOR."""
    Tg, gg = [], []
    for t in range(T_RANGE[0], T_RANGE[1] + 1):
        lo, hi = int(round(t / 1.25)), int(round(t * 1.25))
        if hi < len(d) and d[lo] and d[hi] and d[hi] > FLOOR:
            Tg.append(t)
            gg.append(math.log(d[hi] / d[lo]) / math.log(hi / lo))
    return Tg, gg


def main() -> int:
    ap = common.parser("Fig. S4's plotted numbers from the simulation data.", HERE)
    ap.add_argument("--panels", nargs="+", default=list("abc"), choices=list("abc"))
    args = common.parse(ap)
    t0 = time.time()
    st = common.open_study("theta50", args.data)
    rows = {"a": [], "b": [], "c": []}
    for j in ANGLES:
        r = angle_numbers(st, j)
        th = j * pi / 98
        lead = [j, num(th), num(math.sin(th) ** 2)]
        for n in SHOWN:
            d = r["d"][n]
            T = [t for t in range(T_RANGE[0], min(len(d), T_RANGE[1] + 1)) if d[t] is not None]
            y = np.array([d[t] for t in T]) / n
            rows["a"] += [lead + [n, t, num(v)] for t, v in zip(T, y)]
            rows["b"] += [lead + [n, t, num(v)] for t, v in zip(*gamma_curve(d))]
        Tf = sorted(T for T in r["alpha_T"] if all(r["d"][n][T] is not None and r["d"][n][T] > FLOOR for n in FIT))
        rows["c"] += [lead + [T, num(r["alpha_T"][T][0]), num(r["alpha_T"][T][1])] for T in Tf]
        print(f"  j = {j}: {time.time() - t0:.0f} s", flush=True)
    head = {"a": ["n", "T", "dcont_over_n"], "b": ["n", "T", "gamma"], "c": ["T", "alpha_T", "se"]}
    for p in args.panels:
        write(args.out / p / f"figS4{p}.csv", ["j", "theta", "beta"] + head[p], rows[p])
    print(f"wrote {args.out} in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
