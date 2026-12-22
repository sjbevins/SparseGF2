"""Fig. 2's plotted numbers: every data CSV of figures/fig2, written to analysis/fig2/out/.

    python make_fig2_data.py [--data DIR] [--dataset NAME=DIR ...] [--out DIR] [--panels a b c d] [--sizes-c N ...]

(a) reads the datasets theta50 and rate-distance, (b) prefix-iar, and (d) iid-erasure; (c) uses no simulation: it
redraws the Watts-Strogatz graphs from the graph seed. (a), (b), and (d) take about a minute; (c) about 20 h on one
core, and `--sizes-c` makes it at some sizes only. (c) also needs SciPy. Definitions, data, and seeds: README.md.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
from sparsegf2.study import fastgraph, points

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common  # noqa: E402
from common import g6, num, write  # noqa: E402

GRAPHS = 1000  # every dataset here: one circuit on each of graphs 0..999 per (n, beta, p)
ANGLES = [0, 10, 13, 18, 23, 30, 49]  # the angles j of Fig. 2: beta_j = sin^2(j pi / 98)
BETA = points.points_of({"betas": {"theta_grid": {"count": 50}}})  # SparseGF2's beta points, indexed by j
# p ~ p_c/2: p = p_c(theta_j)/2 to 4 decimals; (b) and (d) use the two ends
P_HALF = {0: "0.0728", 10: "0.1225", 13: "0.1396", 18: "0.1535", 23: "0.1681", 30: "0.1705", 49: "0.1779"}
P_END = {"0": P_HALF[0], "1": P_HALF[49]}
RATE_DISTANCE = ["supporting/rate-distance_lowp.json", "supporting/rate-distance_n256.json"]  # the configs (a) reads
SIZES_AB = [96, 128, 160, 192, 224, 256]  # the inset of (a), and (b)
SIZES_C = [64, 96, 128, 160, 192, 224, 256, 384, 512, 768, 1024, 1536, 2048, 4096, 8192, 16384, 32768]
E = 10.0 ** (-5 + np.arange(49) / 10)  # (d): erasure probabilities 1e-5 to 10^-0.2, 10 per decade
E_DRAWN = np.arange(10, 45, 2)  # (d) draws every other one from 1e-4 to 10^-0.6


def beta_of(j: int) -> float:
    return math.sin(math.pi * j / 98) ** 2


def depth(n: int) -> int:
    """T = 8 log2 n, to the nearest layer (64 at n = 256)."""
    return int(round(8 * math.log2(n)))


def k_and_d(st, n: int, beta: str, p: str, T: int, every_layer: bool) -> tuple[np.ndarray, np.ndarray]:
    """k and d_cont (0 where k = 0) at layer T, graphs 0..999 in graph order: from theta50, which records d_cont at
    every layer (every_layer), or from rate-distance, which records it at given layers."""
    if every_layer:
        tr = st.trajectories(n, p, beta=beta, depth=T)
        order = np.argsort(tr.graph, kind="stable")
        return tr.k[order, T].astype(np.int64), tr.d[order, T].astype(np.int64)
    c = st.records_at(n, p, T, beta=beta, rows=GRAPHS)
    return c["k"], c["at_depths"]["dcont"].astype(np.int64)


def drawn(p: float) -> bool:
    """The rates (a) draws: p <= 0.05, the 0.01 grid above, and 0.075, 0.125, 0.175."""
    return p <= 0.05 + 1e-9 or abs(p * 100 - round(p * 100)) < 1e-6 or round(p * 1000) in (75, 125, 175)


def point(k: np.ndarray, d: np.ndarray, n: int):
    """(rate, distance, its standard error, alive) of one rate, each to 6 significant digits, from integer sums over
    the circuits: rate = <k | k > 0>/n, distance = <d_cont | k > 0>/n, its error sd/sqrt(C) over the C codes, alive =
    C/circuits; None when no circuit holds a code."""
    C = int((k > 0).sum())
    if C < 1:
        return None
    km, dm = int(k.sum()) / C, int(d.sum()) / C
    dse = math.sqrt(max(int((d * d).sum()) / C - dm * dm, 0.0) / (C - 1)) if C > 1 else 0.0
    return g6(km / n), g6(dm / n), g6(dse / n), g6(C / len(k))


def point_half(k: np.ndarray, d: np.ndarray, n: int):
    """The same at p ~ p_c/2, unrounded: means over the codes, the error std(ddof = 1)/sqrt(C)."""
    k, d = k.astype(float), d.astype(float)
    m = k > 0
    C = int(m.sum())
    return k[m].mean() / n, d[m].mean() / n, d[m].std(ddof=1) / n / math.sqrt(C), C / len(k)


def rates(st, n: int, beta: str) -> list[str]:
    return st.rates(n, beta) if n in st.sizes and beta in st.betas else []


def curve(theta50, rd: list, n: int, j: int) -> list:
    """[(p, rate, distance, distance_se, alive)] of (n, beta_j) at T = 8 log2 n, at every drawn rate but p_c/2, by p.
    A rate comes from theta50 where it runs it, otherwise from rate-distance (graph g is the same circuit in both)."""
    beta, T = BETA[j].key, depth(n)
    own = set(rates(theta50, n, beta))
    rows = []
    for p in sorted(own | {p for st in rd for p in rates(st, n, beta)}, key=float):
        if p == P_HALF[j] or not drawn(float(p)):
            continue
        st = theta50 if p in own else next(s for s in rd if p in rates(s, n, beta))
        r = point(*k_and_d(st, n, beta, p, T, every_layer=p in own), n)
        if r is not None:
            rows.append((float(p), *r))
    return rows


def panel_a(data: dict, out: Path) -> None:
    """(a) <d_cont | k > 0>/n against <k | k > 0>/n at T = 8 log2 n: n = 256 at the seven angles (main) with the point
    at p_c/2 on each; n = 96-256 at beta = 0 and 1 (inset). Points with rate < 0.02 are not drawn."""
    theta50 = common.open_study("theta50", data)
    rd = [common.open_study("rate-distance", data, c) for c in RATE_DISTANCE]
    needed = [(256, j) for j in ANGLES] + [(n, j) for n in SIZES_AB for j in (0, 49)]
    curves = {(n, j): curve(theta50, rd, n, j) for n, j in needed}
    rows, half_pc = [], []
    for j in ANGLES:
        beta, p = BETA[j].key, P_HALF[j]
        st = next(s for s in rd if p in rates(s, 256, beta))
        h = (float(p), *point_half(*k_and_d(st, 256, beta, p, depth(256), every_layer=False), 256))
        for q in sorted(curves[(256, j)] + [h], key=lambda q: q[0]):
            if q[1] >= 0.02 - 1e-12:
                rows.append(["main", 256, j, num(beta_of(j)), num(q[0])] + [num(v) for v in q[1:]] + [int(q is h)])
        half_pc.append([j, num(beta_of(j)), num(h[0]), num(h[1]), num(h[2])])
        print(f"  (a) n = 256, j = {j}: p_c/2 = {p}: rate {h[1]:.4f}, distance {h[2]:.5f}")
    for n in SIZES_AB:
        for j in (0, 49):
            rows += [["inset", n, j, num(beta_of(j)), num(q[0])] + [num(v) for v in q[1:]] + [0]
                     for q in curves[(n, j)] if q[1] >= 0.02 - 1e-12]
    write(out / "a" / "fig2a_curves.csv", ["panel", "n", "j", "beta", "p", "rate", "distance", "distance_se", "alive",
                                           "half_pc"], rows)
    write(out / "a" / "fig2a_half_pc.csv", ["j", "beta", "p", "rate", "distance"], half_pc)


def panel_b(data: dict, out: Path) -> None:
    """(b) <I(A:R)/2k | k > 0> at |A| = 0..n/2 and the mean decoupling size <A*>/n, n = 96-256, p ~ p_c/2,
    T = 8 log2 n."""
    st = common.open_study("prefix-iar", data)
    curves, onsets = [], []
    for b in ("0", "1"):
        p = P_END[b]
        for n in SIZES_AB:
            T = depth(n)
            c = st.records_at(n, p, T, beta=b, rows=GRAPHS)
            k, info = c["k"], c["prefix_information"]["info"]  # I(A:R) of A = the first a qubits, a = 0..n
            ok = k > 0
            I = info[ok].astype(float)
            I_2k = [round(float(v), 6) for v in (I / (2 * k[ok, None])).mean(axis=0)]
            astar = round(float(np.mean([np.flatnonzero(r > 0)[0] - 1 for r in I]) / n), 6)  # A*: largest a with I = 0
            curves += [[b, n, T, p, a, num(a / n), num(I_2k[a])] for a in range(n // 2 + 1)]
            onsets.append([b, n, T, p, num(astar), num(round(float(ok.mean()), 5))])
    write(out / "b" / "fig2b_curves.csv", ["beta", "n", "T", "p", "A", "A_over_n", "I_over_2k"], curves)
    write(out / "b" / "fig2b_onsets.csv", ["beta", "n", "T", "p", "Astar_over_n", "alive"], onsets)


def graphs_c(n: int, j: int) -> int:
    """(c) averages over graphs 0..G-1 of (n, beta_j), G the most graphs a simulation of the paper drew there (1000
    where none did); beta = 0: the ring, the same graph for every g."""
    if j == 0:
        return 1
    if j == 49:
        return {384: 10_000, 768: 10_000, 1536: 10_000, 8192: 1000, 16384: 1000, 32768: 1000}.get(n, 100_000)
    return 1000


def tension_difference(n: int, edges: np.ndarray, a: float = 0.1) -> float:
    """D = ln det L_{A^c A^c}/(n - m) - ln det' L/n of one graph, L its Laplacian in ring labels, A = {0, ..., m - 1},
    m = round(a n); ln det' L = ln n + ln det L^(0) (row and column 0 deleted). Each ln det is the sum of ln U_ii of a
    sparse LU without pivoting (SuperLU, symmetric mode), which the positive-definite matrices allow."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import splu

    i, j = edges[:, 0], edges[:, 1]
    assert len(i) == 2 * n and (i != j).all(), "2n bonds, no self-loop"
    assert len(np.unique(np.minimum(i, j) * n + np.maximum(i, j))) == 2 * n, "no repeated bond"
    Adj = coo_matrix((np.ones(4 * n), (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
    assert connected_components(Adj, directed=False)[0] == 1, "connected"
    L = (coo_matrix((np.asarray(Adj.sum(axis=1)).ravel(), (np.arange(n), np.arange(n))), shape=(n, n)) - Adj).tocsc()

    def logdet(M):
        lu = splu(M, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True})
        u = lu.U.diagonal()
        assert (u > 0).all(), "positive definite"
        return float(np.log(u).sum())

    m = round(a * n)
    rest, unpinned = np.arange(1, n), np.arange(m, n)
    full = math.log(n) + logdet(L[rest][:, rest])
    return logdet(L[unpinned][:, unpinned]) / (n - m) - full / n


def D_per_graph(n: int, j: int) -> np.ndarray:
    """D of graphs 0..G-1 of (n, beta_j), in graph order, each drawn from the graph seed by SparseGF2's sampler (the
    graphs the simulations ran on)."""
    seed = common.load_config("theta50")["seeds"]["graph"]
    return np.array([tension_difference(n, np.asarray(fastgraph.draw(BETA[j], n, g, seed)[0]))
                     for g in range(graphs_c(n, j))])


def panel_c(sizes: list[int], out: Path) -> None:
    """(c) D(beta, 0.1, n): its mean over the graphs of each (n, beta_j), and its standard error std(ddof = 1)/sqrt(G).
    D_per_graph does the work; this step only makes the table."""
    rows = []
    for n in sizes:
        for j in ANGLES:
            t = time.time()
            D = D_per_graph(n, j)
            G = len(D)
            se = float(D.std(ddof=1) / math.sqrt(G)) if G > 1 else 0.0
            new_graphs = 0 < j < 49 and (n == 768 or n >= 1536)  # no simulation drew graphs there
            rows.append([j, num(beta_of(j)), n, round(0.1 * n), G, new_graphs, num(D.mean()), num(se)])
            print(f"  (c) n = {n}, j = {j}: {G} graphs, D = {D.mean():.6f} +- {se:.1e}, {time.time() - t:.0f} s",
                  flush=True)
    write(out / "c" / "fig2c_D.csv", ["j", "beta", "n", "m", "graphs", "new_graphs", "D_mean", "D_se"], rows)


def failure_by_size(counts: np.ndarray, hist: np.ndarray, n: int) -> np.ndarray:
    """f(m), m = 0..n, per circuit: the fraction of the m-qubit regions whose erasure loses logical information, exact
    for m = 1..w (counts: the failing regions of each size) and for m > w the fraction of the random orderings that
    fail by their m-th qubit (hist[:, D] = orderings first failing at size D, D = 0..n+1)."""
    w = counts.shape[1]
    f = np.cumsum(hist, axis=1)[:, : n + 1] / hist.sum(axis=1, keepdims=True)
    f[:, 1 : w + 1] = counts / np.array([math.comb(n, m) for m in range(1, w + 1)], dtype=float)
    f[:, 0] = 0.0
    return f


def binomial_weights(n: int, e: float) -> np.ndarray:
    """b_m(e) = C(n, m) e^m (1 - e)^(n - m), m = 0..n."""
    m = np.arange(n + 1)
    lb = np.array([math.lgamma(n + 1) - math.lgamma(q + 1) - math.lgamma(n - q + 1) for q in range(n + 1)])
    return np.exp(lb + m * math.log(e) + (n - m) * math.log1p(-e))


def panel_d(data: dict, out: Path) -> None:
    """(d) <P_f(e)> over all circuits and over the codes with d >= 2, +- one standard error, and the share of the codes
    with d >= 2; n = 256, T = 64, p ~ p_c/2."""
    st = common.open_study("iid-erasure", data)
    n, T = 256, 64
    Bm = np.stack([binomial_weights(n, float(e)) for e in E], axis=1)  # (n + 1) x e
    e6 = np.array([g6(e) for e in E])
    pts, shares = [], []
    for b in ("0", "1"):
        p = P_END[b]
        c = st.records_at(n, p, T, beta=b, rows=GRAPHS)
        k, counts, hist = c["k"], c["erasure"]["counts"].astype(np.int64), c["erasure"]["hist"].astype(np.int64)
        P = failure_by_size(counts, hist, n) @ Bm  # P_f(e) of every circuit
        d2 = (k > 0) & (counts[:, 0] == 0)  # d >= 2: a code with no single qubit whose erasure fails
        for name, idx in (("all", np.ones(len(k), bool)), ("d2", d2)):
            x = P[idx]
            mean = [g6(v) for v in x.mean(axis=0)]
            se = [g6(v) for v in x.std(axis=0, ddof=1) / math.sqrt(len(x))]
            pts += [[b, p, name, num(e6[i]), num(mean[i]), num(se[i])] for i in E_DRAWN]
        x = d2[k > 0].astype(float)
        shares.append([b, p, n, T, x.size, int(x.sum()), num(x.mean()), num(x.std(ddof=1) / math.sqrt(x.size))])
        print(f"  (d) beta = {b}, p = {p}: {x.size} codes, {int(x.sum())} with d >= 2")
    write(out / "d" / "fig2d_points.csv", ["beta", "p", "codes", "e", "P_f", "P_f_se"], pts)
    write(out / "d" / "fig2d_shares.csv", ["beta", "p", "n", "T", "codes", "codes_d2", "share", "share_se"], shares)


def main() -> int:
    ap = common.parser("Fig. 2's plotted numbers from the simulation data and the graphs.", HERE)
    ap.add_argument("--panels", nargs="+", default=list("abcd"), choices=list("abcd"))
    ap.add_argument("--sizes-c", nargs="+", type=int, default=SIZES_C, metavar="N", help="(c) at these sizes only")
    args = common.parse(ap)
    for s in sorted(set(args.panels), key=lambda s: (s == "c", s)):  # (c), the long one, last
        t = time.time()
        if s == "c":
            panel_c([n for n in SIZES_C if n in args.sizes_c], args.out)
        else:
            {"a": panel_a, "b": panel_b, "d": panel_d}[s](args.data, args.out)
        print(f"({s}) written to {args.out} in {time.time() - t:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
