"""Fig. 1's plotted numbers: every CSV of figures/fig1, written to analysis/fig1/out/.

    python make_fig1_data.py [--data DIR] [--dataset NAME=DIR ...] [--out DIR] [--panels a c]

(a) reads no dataset: its graphs are drawn by SparseGF2's graph sampler from the master graph seed. (c) reads the
dataset part1 (β = 1, p = 0.01-0.95) and copies Fig. 4's p_c at β = 1. (b) is a schematic with no data. Definitions
and data: README.md. About 1.5 minutes on one core.
"""
from __future__ import annotations

import csv
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
from sparsegf2.study import fastgraph, laws, points

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common  # noqa: E402
from common import num, write  # noqa: E402

N_GRAPH = 16  # (a): W(16, beta)
BETAS_A = ("0", "0.1", "0.4", "1")
PART1_BETA1 = "supporting/part1_beta1_to_p0.95.json"  # (c): the config of part1 holding beta = 1, p = 0.01-0.95
N, H = 256, 4096  # (c): n = 256, beta = 1, drawn to 16n layers (the circuits ran to 32n)
# (c)'s p_c: Fig. 4's at beta = 1, from Fig. 4's analysis if it has run, else from Fig. 4's figure folder
FIG4_PC = [common.ANALYSIS / "fig4/out/a/fig4a_pc.csv", common.ANALYSIS.parent / "figures/fig4/a/fig4a_pc.csv"]


def bond(u: int, v: int) -> tuple[int, int]:
    return min(u, v), max(u, v)


def graph_with_rewired(beta: str, n: int, master_graph_seed: int):
    """Graph g of W(n, beta) as the simulations draw it (fastgraph.draw), and the bonds rewiring created: g = 0 at
    beta = 0 and 1, otherwise the first g whose draw attempts the expected number of rewirings, round(2 n beta).
    Returns (g, attempts, edges (u < v, sorted), the set of rewired edges)."""
    point = points.Point("rational", Fraction(beta), beta)
    want = None if beta in ("0", "1") else round(2 * n * float(Fraction(beta)))
    g = 0
    while True:
        edges, m, seed = fastgraph.draw(point, n, g, master_graph_seed)
        if want is None or m == want:
            break
        g += 1
    edges = [(int(u), int(v)) for u, v in edges]

    # The sampler returns only the final graph, so its loop (fastgraph.build) is replayed here, with the same draws,
    # to record which bonds the rewiring created.
    attempts = fastgraph._beta_attempts(n, Fraction(beta), seed)
    adj = [{(u + 1) % n, (u + 2) % n, (u - 1) % n, (u - 2) % n} for u in range(n)]
    rng = laws.seed_state((fastgraph._ENDPOINT_TAG, *seed))
    rewired = set()
    for s, (u, v0) in enumerate(laws.slot_order(n, laws.GENERATOR_VERSION)):
        bound = n - 1 - len(adj[u])  # how many vertices u could be bonded to
        if s not in attempts or bound <= 0:
            continue
        w = int(laws.next_below(rng, bound))
        for e in sorted(adj[u] | {u}):  # the w-th vertex that is neither u nor a neighbor of u
            if e > w:
                break
            w += 1
        adj[u].discard(v0)  # the bond u-v0 moves to u-w
        adj[v0].discard(u)
        rewired.discard(bond(u, v0))
        adj[u].add(w)
        adj[w].add(u)
        rewired.add(bond(u, w))
    if sorted(bond(u, v) for u in range(n) for v in adj[u] if u < v) != edges:
        raise SystemExit(f"beta = {beta}, g = {g}: the replay differs from fastgraph.draw")
    return g, m, edges, rewired


def panel_a(out: Path) -> None:
    """(a) the edges of W(16, beta) at four betas, each marked rewired or ring."""
    seed = int(common.load_config("part1")["seeds"]["graph"])  # the master graph seed of every simulation
    rows = []
    for beta in BETAS_A:
        g, m, edges, rewired = graph_with_rewired(beta, N_GRAPH, seed)
        rows += [[beta, u, v, "rewired" if (u, v) in rewired else "ring"] for u, v in edges]
        print(f"  (a) beta = {beta}: graph g = {g}, {m} attempts, {len(rewired)} rewired bonds")
    write(out / "a" / "fig1a_edges.csv", ["beta", "u", "v", "bond"], rows)


def F_of(tau: np.ndarray, T: np.ndarray) -> np.ndarray:
    """F(T) = P(1 <= tau <= T) over all circuits (tau = -1: not by the last layer, or never)."""
    t = np.sort(tau[tau >= 1])
    return np.searchsorted(t, T, side="right") / len(tau)


def quantile_depths(tau: np.ndarray, T: np.ndarray, qs) -> list[float]:
    """T_q: the first depth where F reaches q, linear within the layer; NaN if F never reaches q by T[-1]."""
    F = F_of(tau, T)
    out = []
    for q in qs:
        hit = np.flatnonzero(F >= q)
        if not hit.size:
            out.append(np.nan)
            continue
        i = hit[0]
        out.append(float(T[i]) if i == 0 else float(T[i - 1] + (q - F[i - 1]) / (F[i] - F[i - 1])))
    return out


def read_rate(st, p: str) -> dict:
    """One rate at n = 256, beta = 1, layers 0..4096: the share of circuits holding a code (k > 0), <d_cont | k > 0>,
    and per circuit tau_0, tau_1 (the first layers with k = 0 and k <= 1) and tau_enc (the first layer T >= 1 with
    d_cont >= 2, d_cont being 0 once k = 0); -1: not by 4096."""
    tr = st.trajectories(N, p, beta="1", depth=H)
    if tr.rows != 1000:
        raise SystemExit(f"part1: p = {p}: {tr.rows} circuits, not 1000")
    k, d = tr.k, tr.require(None)
    alive = k > 0
    na = alive.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        dmean = np.where(na > 0, (d * alive).sum(axis=0) / np.maximum(na, 1), np.nan)
    hit = (d >= 2)[:, 1:]
    tau_enc = np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, -1)
    fp = tr.first_passages
    return {"alive": alive.mean(axis=0), "d_cont": dmean, "tau0": fp[:, 0], "tau1": fp[:, 1], "tau_enc": tau_enc}


def tau1_edge(p: np.ndarray, F: np.ndarray, depth: int) -> list[float]:
    """Where med tau_1 meets the frame's right edge T = depth: P(tau_1 <= depth) crosses 1/2 between two neighboring
    rates, linear in p. The rates and shares are rounded to 4 decimals, p to 5."""
    i = int(np.flatnonzero((F[:-1] < 0.5) & (F[1:] >= 0.5))[0])
    s = (0.5 - F[i]) / (F[i + 1] - F[i])
    return [float(depth), round(float(p[i] + s * (p[i + 1] - p[i])), 5), round(float(p[i]), 4),
            round(float(p[i + 1]), 4), round(float(F[i]), 4), round(float(F[i + 1]), 4)]


def panel_c(data: dict, out: Path) -> None:
    """(c) n = 256, beta = 1: the maps of the share with k > 0 and <d_cont | k > 0> over (p, T), the median curves,
    where med tau_1 meets T = 4096, and Fig. 4's p_c."""
    st = common.open_study("part1", data, PART1_BETA1)
    rates = st.rates(N, "1")  # p = 0.01-0.95
    T = np.arange(H + 1)
    map_rows, curves, F1 = [], [], []
    for p in rates:
        r = read_rate(st, p)
        map_rows += [[num(float(p)), t, num(r["alive"][t]), num(r["d_cont"][t])] for t in range(1, H + 1)]
        t25, tc, t75 = quantile_depths(r["tau_enc"], T, (0.25, 0.5, 0.75))
        curves.append([float(p), tc, t25, t75, quantile_depths(r["tau0"], T, (0.5,))[0],
                       quantile_depths(r["tau1"], T, (0.5,))[0]])
        F1.append(F_of(r["tau1"], T)[-1])
    write(out / "c" / "fig1c_map.csv", ["p", "T", "alive", "d_cont"], map_rows)

    # T_enc and its band end at the last rate where T_enc < med tau_0: cut from the first rate with T_enc >= med tau_0
    c = np.array(curves)
    over = np.flatnonzero(np.isfinite(c[:, 1]) & np.isfinite(c[:, 4]) & (c[:, 1] >= c[:, 4]))
    if over.size:
        c[over[0]:, 1:4] = np.nan
        print(f"  (c) T_enc and its band end at p = {c[over[0] - 1, 0]}")
    write(out / "c" / "fig1c_curves.csv", ["p", "T_c", "T_25", "T_75", "tau0", "tau1"],
          [[num(v) for v in row] for row in c])
    edge = tau1_edge(c[:, 0], np.array(F1), H)
    write(out / "c" / "fig1c_tau1_edge.csv", ["T", "p", "p_below", "p_above", "F_below", "F_above"],
          [[num(v) for v in edge]])
    print(f"  (c) med tau_1 meets T = {H} at p = {edge[1]}")

    # p_c: Fig. 4's value at beta = 1 (angle j = 49), with its 16-84% range; the line is drawn at p_c to 4 decimals
    path = next(f for f in FIG4_PC if f.exists())
    with path.open(encoding="utf-8") as f:
        row = next(r for r in csv.DictReader(f) if r["j"] == "49")
    fit = float(row["p_c"])
    write(out / "c" / "fig1c_pc.csv", ["p_c", "p_c_fit", "q16", "q84"],
          [[num(round(fit, 4)), num(fit), num(float(row["p_c_q16"])), num(float(row["p_c_q84"]))]])
    print(f"  (c) p_c = {fit} from {path}")


def main() -> int:
    ap = common.parser("Fig. 1's plotted numbers from the graph sampler and the simulation data.", HERE)
    ap.add_argument("--panels", nargs="+", default=list("ac"), choices=list("ac"))
    args = common.parse(ap)
    for s in args.panels:
        t = time.time()
        if s == "a":
            panel_a(args.out)
        else:
            panel_c(args.data, args.out)
        print(f"({s}) written to {args.out} in {time.time() - t:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
