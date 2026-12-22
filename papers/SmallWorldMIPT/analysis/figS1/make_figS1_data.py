"""Fig. S1's plotted numbers: every CSV of figures/figS1, written to analysis/figS1/out/.

    python make_figS1_data.py [--workers K] [--sizes 64 96 ...] [--panels a b ...] [--out DIR]

Graph-only: no simulation data is read. Graph g of (n, theta_j) is redrawn from the seeds of the configs theta50
(n = 64-256), theta50-n512 (n = 512), and n1024 (n = 1024), g = 0..999, with SparseGF2's graph generator. Needs scipy
as well. Definitions: README.md. About 4 h on one core; by default it uses half the cores (1 h on 6).
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one BLAS thread, as the figure's numbers were computed
os.environ.setdefault("MKL_NUM_THREADS", "1")

import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular
from scipy.sparse import coo_matrix, csr_matrix, diags, identity
from scipy.sparse.csgraph import shortest_path
from scipy.sparse.linalg import eigsh
from sparsegf2.study import fastgraph
from sparsegf2.study import points as points_mod

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common  # noqa: E402
from common import num, write  # noqa: E402

DATASETS = ["theta50", "theta50-n512", "n1024"]  # the configs whose graphs are redrawn
SIZES = [64, 96, 128, 160, 192, 224, 256, 512, 1024]
SOURCES = 64  # (a): the source qubits of the mean path length per graph (all n at n <= 64)
PANELS = "abcdefgh"


def size_configs() -> dict:
    """n -> the config that simulated it."""
    out = {}
    for name in DATASETS:
        cfg = common.load_config(name)
        for s in cfg["sizes"]:
            out[s if isinstance(s, int) else s["n"]] = cfg
    return out


def graphs(cfg: dict, n: int, j: int) -> list[np.ndarray]:
    """Graphs g = 0..G-1 of (n, theta_j) of the config: their 2n bonds (a, b) each, as the study draws them."""
    point = points_mod.points_of(cfg)[j]  # the config's betas in increasing order: theta_j for the 50-angle grid
    G, seed = int(cfg["sampling"]["graphs_per_beta"]), int(cfg["seeds"]["graph"])
    return [fastgraph.draw(point, n, g, seed)[0] for g in range(G)]


def invariants_ad(n: int, j: int, g: int, edges: np.ndarray) -> tuple:
    """(a)-(d): L, the mean shortest-path distance from 64 random sources (all n at n <= 64; sources drawn without
    replacement by default_rng([n, j, g, 20261118])); C, the mean over qubits of (bonds among its neighbors) /
    (k(k-1)/2); lambda_2, the second-smallest Laplacian eigenvalue (ARPACK, shift-invert at -0.01, start vector
    default_rng([n, j, g, 20261119]).random(n)); sigma_k, the standard deviation of the degrees."""
    a, b = edges[:, 0], edges[:, 1]
    A = csr_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), shape=(n, n))
    k = np.asarray(A.sum(axis=1)).ravel()
    rng = np.random.default_rng([n, j, g, 20261118])
    src = np.arange(n) if n <= SOURCES else rng.choice(n, SOURCES, replace=False)
    L = shortest_path(A, unweighted=True, indices=src).sum() / (len(src) * (n - 1))
    tri = np.asarray((A @ A).multiply(A).sum(axis=1)).ravel() / 2
    C = float(np.mean(2 * tri / (k * (k - 1))))
    lap = (diags(k) - A).tocsc()
    v0 = np.random.default_rng([n, j, g, 20261119]).random(n)
    lam2 = float(np.sort(eigsh(lap + 0 * identity(n), k=2, sigma=-0.01, which="LM", v0=v0,
                               return_eigenvectors=False))[1])
    return L, C, lam2, float(k.std())


def laplacian(edges: np.ndarray, n: int) -> np.ndarray:
    """The dense Laplacian: the degrees on the diagonal, -1 for each bond."""
    L = np.zeros((n, n))
    a, b = edges[:, 0], edges[:, 1]
    np.add.at(L, (a, b), -1.0)
    np.add.at(L, (b, a), -1.0)
    np.add.at(L, (a, a), 1.0)
    np.add.at(L, (b, b), 1.0)
    return L


def trees_resistance(edges: np.ndarray, n: int) -> tuple[float, float]:
    """(e) ln N = 2 sum_i ln C_ii - ln n and (f) R_bar = 2 (||C^-1||_F^2 - 1)/(n - 1), C the Cholesky factor of
    Laplacian + J/n (J all ones), whose eigenvalues are 1 and the nonzero Laplacian eigenvalues."""
    C = np.linalg.cholesky(laplacian(edges, n) + 1.0 / n)
    ln_trees = 2 * np.log(np.diag(C)).sum() - math.log(n)
    Ci = solve_triangular(C, np.eye(n), lower=True, check_finite=False)
    return ln_trees, 2 * (float((Ci * Ci).sum()) - 1.0) / (n - 1)


def diameter(edges: np.ndarray, n: int) -> int:
    """(g) the largest number of bonds between two qubits (breadth-first search from every qubit)."""
    A = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n)).tocsr()
    return int(shortest_path(A, directed=False, unweighted=True).max())


def arc_expansion(edges: np.ndarray, n: int) -> float:
    """(h) min over arcs A of 1 <= |A| <= n/2 consecutive qubits of |dA|/|A|. Bonds inside every arc from a 2-D prefix
    count over the ring unrolled twice: bond {u < v} as the points (u, v), (v, u + n), (u + n, v + n); the arc of
    length a from s holds the points with s <= x and y <= s + a - 1."""
    u, v = np.minimum(edges[:, 0], edges[:, 1]), np.maximum(edges[:, 0], edges[:, 1])
    P = np.zeros((2 * n, 2 * n), dtype=np.int32)
    for x, y in ((u, v), (v, u + n), (u + n, v + n)):
        np.add.at(P, (x, y), 1)
    R = np.cumsum(np.cumsum(P[::-1], axis=0)[::-1], axis=1)  # R[s, y]: points with x >= s and y' <= y
    deg = np.bincount(np.r_[u, v], minlength=n)
    cs = np.r_[0, np.cumsum(np.r_[deg, deg])]
    s = np.arange(n)[:, None]
    a = np.arange(1, n // 2 + 1)[None, :]
    ratio = (cs[s + a] - cs[s] - 2 * R[s, s + a - 1]) / a  # |dA| = (degrees in A) - 2 (bonds inside A)
    return float(ratio.min())


def invariants_eh(n: int, edges: np.ndarray) -> tuple:
    """(e)-(h): ln N, R_bar, diam, and h_arc."""
    lt, rb = trees_resistance(edges, n)
    return lt, rb, float(diameter(edges, n)), arc_expansion(edges, n)


def one_angle(task) -> tuple[int, np.ndarray | None, np.ndarray | None]:
    """Every graph of (n, theta_j): rows of (a)-(d)'s and (e)-(h)'s invariants (None where not asked)."""
    n, j, cfg, ad, eh = task
    E = graphs(cfg, n, j)
    r1 = np.array([invariants_ad(n, j, g, e) for g, e in enumerate(E)]) if ad else None
    r2 = np.array([invariants_eh(n, e) for e in E]) if eh else None
    return j, r1, r2


def lead(n: int, j: int) -> list:
    """The first columns of a row: n, j, theta = pi j/98, and beta = sin^2 theta."""
    th = math.pi * j / 98
    return [n, j, num(th), num(math.sin(th) ** 2)]


def main() -> int:
    ap = common.parser("Fig. S1's plotted numbers from the graphs.", HERE, data=False)
    ap.add_argument("--panels", nargs="+", default=list(PANELS), choices=list(PANELS))
    ap.add_argument("--sizes", nargs="+", type=int, default=SIZES, choices=SIZES)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                    help="worker processes, one angle each (default: half the cores; the same numbers for any K)")
    args = common.parse(ap)
    cfgs = size_configs()
    ad = any(p in "abcd" for p in args.panels)
    eh = any(p in "efgh" for p in args.panels)
    rows = {p: [] for p in args.panels}
    t0 = time.time()
    pool = Pool(args.workers) if args.workers > 1 else None
    for n in sorted(args.sizes):
        t = time.time()
        tasks = [(n, j, cfgs[n], ad, eh) for j in range(50)]
        res = sorted(pool.map(one_angle, tasks) if pool else map(one_angle, tasks), key=lambda r: r[0])
        G = (res[0][1] if ad else res[0][2]).shape[0]
        if ad:
            # per angle: the mean over graphs and its standard error sd/sqrt(G) (graphs x invariants, axis 0)
            m = [r[1].mean(axis=0) for r in res]
            s = [r[1].std(axis=0, ddof=1) / np.sqrt(G) for r in res]
            for i, p in enumerate("abcd"):
                if p in rows:
                    ref = 4.0 if p == "d" else float(m[0][i])  # sigma_k relative to the mean degree, the rest to the ring
                    rows[p] += [lead(n, j) + [num(float(m[j][i]) / ref), num(float(s[j][i]) / ref)] for j in range(50)]
        if eh:
            arr = np.stack([r[2] for r in res])  # angles x graphs x invariants
            for i, p in enumerate("efgh"):
                if p not in rows:
                    continue
                x = np.ascontiguousarray(arr[:, :, i])  # angles x graphs
                mean, se = x.mean(axis=1), x.std(axis=1, ddof=1) / math.sqrt(G)
                if p == "e":  # spanning trees per qubit: exp([<ln N>(beta) - <ln N>(0)]/n)
                    y = np.exp((mean - mean[0]) / n)
                    e = y * se / n
                else:
                    y, e = mean / mean[0], se / mean[0]
                rows[p] += [lead(n, j) + [num(y[j]), num(e[j])] for j in range(50)]
        print(f"n = {n}: 50 angles x {G} graphs, {time.time() - t:.0f} s", flush=True)
    if pool:
        pool.close()
    for p, rs in rows.items():
        write(args.out / p / f"figS1{p}.csv", ["n", "j", "theta", "beta", "value", "se"], rs)
    print(f"wrote {args.out} in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
