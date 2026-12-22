"""The cells of the fit: tau_1 of every graph (step "read"), and at each angle the cells (n, p) with y = ln med tau_1,
its sigma, and its graph resamples (step "cells"). Definitions: README.md.
"""
from __future__ import annotations

import csv
import functools
import math
import sys
import warnings
from fractions import Fraction
from pathlib import Path

import numpy as np

from km import km_median, km_median_sorted, pooled_medians

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common  # noqa: E402
from common import num, write  # noqa: E402

J, G = 50, 1000  # the angles theta_j = j pi/98, and the graphs (one circuit each) of every (n, theta_j, p)
POOLED = (64, 96, 128, 160, 192, 224, 256)  # theta50's sizes: the pooled cells
OWN = {512: "theta50-n512", 1024: "n1024"}  # each angle's own graphs
FLOOR = 4.0  # a median below 4 layers is not fitted
SHARE_MIN = 1e-3  # a grid point joins the pool of (n, theta_j) when its weight share is at least this
MISSING_MAX = 0.01  # a pooled cell is kept when the binomial mass of the strata without a graph is at most this
TOPUP = {0: ("0.1425", "0.1435")}  # the ring's rates added after the protocol (n = 512 and 1024)
SEEDS = {2000: (20261116, 2000), 200: (20261114, 16)}  # the resamples of size n: default_rng([*SEEDS[B], n])


def theta(j: int) -> float:
    return math.pi * j / 98


def beta(j: int) -> float:
    return math.sin(theta(j)) ** 2


def read_csv(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fl(s: str) -> float:
    """A CSV cell as a float (empty: NaN)."""
    return float(s) if s != "" else math.nan


def read_tau1(data: dict, out: Path) -> None:
    """For every size and angle: the rates (ascending), tau_1 of graphs 0..999 at each (graphs x rates; inf where
    censored), and each graph's attempted rewirings m (row g of the dataset's graph cache is graph g)
    -> out/tau1/n<NNNN>_j<JJ>.npz"""
    (out / "tau1").mkdir(parents=True, exist_ok=True)
    for name, sizes in (("theta50", POOLED), ("theta50-n512", [512]), ("n1024", [1024])):
        st = common.open_study(name, data)
        for n in sizes:
            for j, pt in enumerate(st.plan.points):
                rates = sorted(st.rates(n, pt.key), key=Fraction)
                cols = []
                for p in rates:
                    tau = st.k_passage(n, p, level=1, beta=pt.key, rows=G)  # graphs 0..G-1, in order
                    cols.append(np.where(tau.observed, tau.times, np.inf))
                with np.load(Path(data[name]) / "graphs" / f"n{n:04d}_{pt.tag}.npz") as z:
                    m = z["attempted_m"][:G].astype(np.int64)
                np.savez(out / "tau1" / f"n{n:04d}_j{j:02d}.npz", rates=np.array(rates), tau1=np.stack(cols, axis=1),
                         m=m, T=st.depth(n, pt.key), key=pt.key)
            print(f"  read {name}, n = {n}", flush=True)


@functools.cache
def tau1(out: Path, n: int, j: int) -> dict:
    """The read step's file of (n, theta_j): rates, {Fraction(rate): its column}, tau1, m, and the beta key."""
    with np.load(out / "tau1" / f"n{n:04d}_j{j:02d}.npz") as z:
        rates = [str(r) for r in z["rates"]]
        return {"rates": rates, "col": {Fraction(r): c for c, r in enumerate(rates)}, "tau1": z["tau1"], "m": z["m"],
                "key": str(z["key"])}


def window(cfg50: dict, n: int, j: int, out: Path) -> list[int]:
    """The columns of grid point j's rates inside its dense window at size n (the first range of its rates in theta50's
    config)."""
    r = cfg50["rates"]["table"][str(n)][tau1(out, n, j)["key"]]["ranges"][0]
    lo, hi = Fraction(r["from"]), Fraction(r["to"])
    return [c for c, p in enumerate(tau1(out, n, j)["rates"]) if lo <= Fraction(p) <= hi]


def resamples(B: int, n: int) -> np.ndarray:
    """B draws of the G graph indices at size n (B x G), the same at every angle."""
    return np.random.default_rng([*SEEDS[B], n]).integers(0, G, size=(B, G))


def multiplicities(d: np.ndarray) -> np.ndarray:
    """How often each graph is drawn in each resample (B x G)."""
    return np.stack([np.bincount(row, minlength=G) for row in d]).astype(float)


def pool(out: Path, n: int, j: int) -> list[int]:
    """The grid points pooled at (n, theta_j): those whose graphs carry a weight share >= SHARE_MIN when all 50 are
    pooled (graph g of grid point a weighs Bin(m_g; 2n, beta_j) / C_{m_g}, C_m the pooled graphs with m)."""
    from sparsegf2.study.bankrules import binomial_pmf_rows
    pi = binomial_pmf_rows(n, [beta(j)])[0]
    ms = [tau1(out, n, a)["m"] for a in range(J)]
    C = sum(np.bincount(m, minlength=2 * n + 1) for m in ms)
    return [a for a in range(J) if float((pi[ms[a]] / C[ms[a]]).sum()) >= SHARE_MIN]


def pooled_cells(out: Path, cfg50: dict, n: int, j: int, mult: np.ndarray, compiled: bool) -> list:
    """The pooled cells of (n, theta_j) at grid point j's rates inside its window: (n, p, med, the resampled medians,
    missing mass). At each rate, the graphs of the pooled grid points that ran it, graph g weighing Bin(m_g; 2n, beta_j)
    / C_{m_g}; in a resample, graph g of every pooled grid point counts mult[b, g] times and C_m is recounted."""
    from sparsegf2.study.bankrules import binomial_pmf_rows
    pi = binomial_pmf_rows(n, [beta(j)])[0]
    members = pool(out, n, j)
    rows = []
    for c in window(cfg50, n, j, out):
        p = Fraction(tau1(out, n, j)["rates"][c])
        have = [tau1(out, n, a) for a in members if p in tau1(out, n, a)["col"]]
        t = np.concatenate([a["tau1"][:, a["col"][p]] for a in have])
        m = np.concatenate([a["m"] for a in have])
        g = np.tile(np.arange(G), len(have))
        order = np.argsort(t, kind="stable")
        t, m, g = t[order], m[order], g[order]
        C0 = np.bincount(m, minlength=2 * n + 1)
        med = float(km_median_sorted(t, pi[m] / C0[m]))
        rows.append((n, float(p), med, pooled_medians(t, m, g, pi[m], mult, 2 * n + 1, compiled),
                     float(pi[C0 == 0].sum())))
    return rows


def own_cells(out: Path, n: int, j: int, d: np.ndarray, columns: list[int]) -> list:
    """The cells of theta_j's own 1000 graphs, equal weights, at the rates of these columns: (n, p, med, the resampled
    medians, 0); d: the resamples' graph indices."""
    a = tau1(out, n, j)
    rows = []
    for c in columns:
        t = a["tau1"][:, c]
        rows.append((n, float(Fraction(a["rates"][c])), float(km_median(t)), km_median(t[d]), 0.0))
    return rows


def angle_cells(out: Path, cfg50: dict, j: int, B: int, own: bool = False, compiled: bool = True) -> dict:
    """Every cell of theta_j kept for the fits, in the fits' order (n = 64-256 pooled, then 512, then 1024; rates
    ascending): n, p, y = ln med, s = sigma, boot (B x cells: ln med of each resample, NaN where censored or below
    FLOOR), is_topup. B = 200: without the ring's top-ups. own: n = 64-256 from theta_j's own graphs instead of the pool
    (the error budget's variant "own")."""
    rows = []
    for n in POOLED:
        if own:
            rows += own_cells(out, n, j, resamples(B, n), window(cfg50, n, j, out))
        else:
            rows += pooled_cells(out, cfg50, n, j, multiplicities(resamples(B, n)), compiled)
    for n in OWN:
        rates = tau1(out, n, j)["rates"]
        columns = [c for c, r in enumerate(rates) if B == 2000 or r not in TOPUP.get(j, ())]
        rows += own_cells(out, n, j, resamples(B, n), columns)
    n, p, med, miss = (np.array([r[k] for r in rows], float) for k in (0, 1, 2, 4))
    boot = np.stack([r[3] for r in rows], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        y = np.log(med)
        boot = np.where(boot >= FLOOR, np.log(boot), np.nan)
        s = np.array([np.nanstd(boot[:, i], ddof=1) if np.isfinite(boot[:, i]).sum() > 2 else np.nan
                      for i in range(len(y))])
    keep = (med >= FLOOR) & np.isfinite(s) & (s > 1e-6) & (miss <= MISSING_MAX)
    topup = np.array([j in TOPUP and n[i] >= 512 and any(abs(p[i] - float(q)) < 1e-9 for q in TOPUP[j])
                      for i in range(len(n))], bool)
    return {"n": n[keep], "p": p[keep], "y": y[keep], "s": s[keep], "boot": boot[:, keep], "is_topup": topup[keep]}


def write_cells(out: Path, B: int, j: int, c: dict) -> None:
    """out/cells_b<B>/theta_<JJ>.csv (n, p, y, s, is_topup, and the 16th and 84th percentiles of the resampled y) and
    theta_<JJ>_boot.npy (the resampled y, B x cells)."""
    d = out / f"cells_b{B}"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # an all-NaN column
        q16, q84 = np.nanpercentile(c["boot"], [16, 84], axis=0)
    write(d / f"theta_{j:02d}.csv", ["n", "p", "y", "s", "is_topup", "y_q16", "y_q84"],
          [[int(c["n"][i]), num(c["p"][i]), num(c["y"][i]), num(c["s"][i]), int(c["is_topup"][i]), num(q16[i]),
            num(q84[i])] for i in range(len(c["y"]))])
    np.save(d / f"theta_{j:02d}_boot.npy", c["boot"])


def load_cells(out: Path, B: int, j: int) -> dict:
    """The cells written by write_cells, as arrays."""
    rows = read_csv(out / f"cells_b{B}" / f"theta_{j:02d}.csv")
    c = {k: np.array([fl(r[k]) for r in rows]) for k in ("n", "p", "y", "s", "y_q16", "y_q84")}
    c["is_topup"] = np.array([r["is_topup"] == "1" for r in rows])
    c["boot"] = np.load(out / f"cells_b{B}" / f"theta_{j:02d}_boot.npy")
    return c
