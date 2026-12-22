"""Fig. S5's plotted numbers: every CSV of figures/figS5, written to analysis/figS5/out/.

    python make_figS5_data.py [--data DIR] [--dataset NAME=DIR ...] [--out DIR] [--panels a b]

Reads k and I(A:R) of every prefix A of the ring at p ~ p_c/2 and the layer T = 8 log2 n: n = 64-256 from the dataset
prefix-iar, n = 384-4096 from astar-large. Definitions and fits: README.md. A few seconds on one core.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common  # noqa: E402
from common import num, write  # noqa: E402

DATASETS = ("prefix-iar", "astar-large")
P_HALF = {"0": "0.0728", "1": "0.1779"}  # p ~ p_c/2 on the ring (beta = 0) and on fully rewired graphs (beta = 1)
GRAPHS = 1000  # graphs g = 0..999 per (n, beta), one circuit each


def layer_8log2n(n: int) -> int:
    """T = 8 log2 n, to the nearest layer (48 at n = 64, 96 at n = 4096)."""
    return int(round(8 * math.log2(n)))


def read(st, beta: str, n: int) -> tuple[np.ndarray, np.ndarray]:
    """k and I(A:R) of A = {0, ..., a-1}, a = 0..n (the record prefix_information), at T = 8 log2 n and p ~ p_c/2, for
    graphs 0..999 in graph order."""
    rec = st.records_at(n, P_HALF[beta], layer_8log2n(n), beta=beta, rows=GRAPHS)
    return rec["k"], rec["prefix_information"]["info"]


def astar(k: np.ndarray, info: np.ndarray) -> np.ndarray:
    """A* of the circuits holding a code (k > 0): the largest a with I(A:R) = 0, that is the number of leading zeros of
    I(A:R) over a = 0, 1, ..., less 1 (I = 0 at a = 0)."""
    return (info[k > 0] == 0).cumprod(axis=1).sum(axis=1) - 1


def wls(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """The coefficients of y ~ X c, weighted least squares with weights w (the normal equations)."""
    return np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (w * y))


def panel_a(A: dict, sizes: list[int], out: Path) -> None:
    """(a) <A*>/n and its standard error per end and size; the fits in <A*> weighted by 1/se(<A*>)^2 (beta = 1:
    c n^a + d, a on a grid; the ring: a + b ln n), drawn at 80 sizes; the residuals (<A*> - fit)/se(<A*>)."""
    pts, curves, fits = [], [], []
    for b in ("0", "1"):
        m = np.array([A[b][n].mean() / n for n in sizes])
        e = np.array([A[b][n].std(ddof=1) / n / math.sqrt(len(A[b][n])) for n in sizes])
        nn = np.array(sizes, float)
        y, s = m * nn, e * nn
        xs = np.geomspace(sizes[0], sizes[-1], 80)
        w = 1 / s ** 2
        if b == "1":  # <A*> = c n^a + d: c and d solved exactly at each a of the grid 0.5, 0.5005, ..., 1.2; least chi^2
            best = None
            for a in np.linspace(0.5, 1.2, 1401):
                X = np.c_[nn ** a, np.ones_like(nn)]
                coef = wls(X, y, w)
                chi = float((((y - X @ coef) / s) ** 2).sum())
                if best is None or chi < best[0]:
                    best = (chi, a, coef)
            chi, a, coef = best
            fit, fitxs, dof = coef[0] * nn ** a + coef[1], coef[0] * xs ** a + coef[1], len(nn) - 3
            fits += [(b, "c", coef[0]), (b, "a", a), (b, "d", coef[1])]
        else:  # <A*> = a + b ln n
            X = np.c_[np.ones_like(nn), np.log(nn)]
            coef = wls(X, y, w)
            chi = float((((y - X @ coef) / s) ** 2).sum())
            fit, fitxs, dof = X @ coef, coef[0] + coef[1] * np.log(xs), len(nn) - 2
            fits += [(b, "a", coef[0]), (b, "b", coef[1])]
        fits += [(b, "chi2", chi), (b, "dof", dof)]
        res = (y - fit) / s
        pts += [[b, P_HALF[b], n, layer_8log2n(n), len(A[b][n]), num(m[i]), num(e[i]), num(res[i])]
                for i, n in enumerate(sizes)]
        curves += [[b, num(xs[i]), num(fitxs[i] / xs[i])] for i in range(len(xs))]
        print(f"  (a) beta = {b}: " + ", ".join(f"{k} = {v:.4g}" for bb, k, v in fits if bb == b))
    write(out / "a" / "figS5a.csv", ["beta", "p", "n", "T", "circuits", "mean_astar_over_n", "se", "resid"], pts)
    write(out / "a" / "figS5a_curves.csv", ["beta", "n", "fit_over_n"], curves)
    write(out / "a" / "figS5a_fits.csv", ["beta", "param", "value"], [[b, k, num(v)] for b, k, v in fits])


def panel_b(A: dict, sizes: list[int], out: Path) -> None:
    """(b) at the largest size, the share of the circuits in each bin of A*/n: whole qubits, edges (m - 1/2)/n for the
    distinct m = round(n^(i/47)), i = 0..47, and one past the last; binomial standard error. A* = 0 is in no bin."""
    n = sizes[-1]
    T = layer_8log2n(n)
    ints = np.unique(np.round(np.geomspace(1, n, 48)).astype(int))
    edges = (np.r_[ints, ints[-1] + 1] - 0.5) / n
    rows = []
    for b in ("0", "1"):
        x = A[b][n] / n
        N = len(x)
        c, _ = np.histogram(x, bins=edges)
        share = c / N
        err = np.sqrt(share * (1 - share) / N)
        rows += [[b, P_HALF[b], n, T, num(edges[i]), num(edges[i + 1]), int(c[i]), N, num(share[i]), num(err[i])]
                 for i in range(len(c))]
        print(f"  (b) beta = {b}, n = {n}: {int((A[b][n] == 0).sum())} circuits with A* = 0 (in no bin)")
    write(out / "b" / "figS5b.csv", ["beta", "p", "n", "T", "bin_lo", "bin_hi", "count", "circuits", "share", "se"], rows)


def main() -> int:
    ap = common.parser("Fig. S5's plotted numbers from the simulation data.", HERE)
    ap.add_argument("--panels", nargs="+", default=list("ab"), choices=list("ab"))
    args = common.parse(ap)
    t = time.time()
    study = {name: common.open_study(name, args.data) for name in DATASETS}
    sizes = sorted(n for st in study.values() for n in st.sizes)
    A = {}  # beta -> n -> A* of the circuits holding a code
    for b in ("0", "1"):
        A[b] = {}
        for n in sizes:
            name = next(name for name in DATASETS if n in study[name].sizes)
            k, info = read(study[name], b, n)
            A[b][n] = astar(k, info)
            print(f"  beta = {b}, n = {n}, T = {layer_8log2n(n)} ({name}): {len(A[b][n])} of {len(k)} circuits hold a "
                  f"code, <A*>/n = {A[b][n].mean() / n:.5f}")
    for s in args.panels:
        {"a": panel_a, "b": panel_b}[s](A, sizes, args.out)
    print(f"written to {args.out} in {time.time() - t:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
