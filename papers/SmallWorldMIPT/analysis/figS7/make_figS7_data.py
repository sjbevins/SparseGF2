"""Fig. S7's plotted numbers: every CSV of figures/figS7, written to analysis/figS7/out/.

    python make_figS7_data.py [--data DIR] [--dataset leaky-part2=DIR] [--out DIR] [--panels a b]

T_enc at every (n, theta_j, p) of the dataset leaky-part2 (n = 64-512, the 50 angles, p = 0.01-0.10), from the record
N_log. The gray span of (a) uses no simulation: it redraws the Watts-Strogatz graphs from the graph seed with
SparseGF2's sampler. Definitions: README.md. About 10 minutes on one core.
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one core, before numpy loads
os.environ.setdefault("MKL_NUM_THREADS", "1")

import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from sparsegf2.study import fastgraph, points, store  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "fig3"))
import common  # noqa: E402
from common import g6, num, write  # noqa: E402
from make_fig3_data import level  # noqa: E402

SIZES = [64, 96, 128, 160, 192, 224, 256, 384, 512]
RATES = [f"{0.005 * k:.3f}".rstrip("0").rstrip(".") for k in range(2, 21)]  # "0.01", "0.015", ..., "0.1"
JS = list(range(50))  # theta_j = j pi/98, beta_j = sin^2 theta_j
GRAPHS = 1000  # graphs g = 0..999 per (n, theta_j), one circuit each
SPAN_SIZES = [64, 96, 128, 160, 192, 224, 256, 512]  # the sizes of the gray span
SOURCES = 64  # the source qubits of L per graph (all n at n <= 64)
OBSERVED, PURIFIED, CENSORED = 1, 2, 0  # how a circuit's tau_enc ends


def theta_of(j: int) -> float:
    return math.pi * j / 98


def beta_of(j: int) -> float:
    return math.sin(theta_of(j)) ** 2


def g4(v: float) -> float:
    """To 4 significant digits."""
    return float(f"{v:.4g}")


def tau_enc(folder: Path) -> tuple[np.ndarray, np.ndarray, int]:
    """(time, status, H) of graphs 0..999 of one condition, H its deepest stored layer. tau_enc is a circuit's first
    layer with k > 0 and N_log = 0 (no qubit holds information about R on its own: d_cont >= 2), status OBSERVED; a
    circuit that purifies first is PURIFIED at its first layer with k = 0; one that does neither is CENSORED at the last
    layer it is known to."""
    s = store.read(folder, want_nlog=True)
    if not s["nlog"]:
        raise SystemExit(f"{folder}: N_log is not recorded in every segment")
    keep = np.flatnonzero((s["g"] < GRAPHS) & (s["c"] == 0))
    keep = keep[np.argsort(s["g"][keep], kind="stable")]
    if not np.array_equal(s["g"][keep], np.arange(GRAPHS)):
        raise SystemExit(f"{folder}: {len(keep)} of graphs 0..{GRAPHS - 1} stored")
    H = int(s["to"][keep].max())
    purified = s["first_passage"][keep, 0].astype(np.int64)  # the first layer with k = 0; -1: never
    purified = np.where((purified >= 0) & (purified <= H), purified, -1)
    known_to = np.where(purified >= 0, H, np.minimum(s["final_layer"][keep].astype(np.int64), H))

    # N_log is stored as runs (row, first layer, value), each value holding until the row's next run, 0 before the
    # row's first run. The first layer with N_log = 0 is 0 if the row's first run starts later (or it has none), else
    # the first layer of its first run of value 0.
    graph = np.full(len(s["g"]), -1, np.int64)
    graph[keep] = np.arange(GRAPHS)
    row = graph[s["nlog_row"]]
    sel = row >= 0
    row, start, value = row[sel], s["nlog_start"][sel].astype(np.int64), s["nlog_value"][sel]
    never = np.iinfo(np.int64).max
    first_run, first_zero = np.full(GRAPHS, never), np.full(GRAPHS, never)
    np.minimum.at(first_run, row, start)
    np.minimum.at(first_zero, row[value == 0], start[value == 0])
    zero = np.where(first_run > 0, 0, first_zero)

    # a code is held at T exactly while T < purified (k = 0 stays 0)
    hit = (zero <= known_to) & ((purified < 0) | (zero < purified))
    status = np.where(hit, OBSERVED, np.where(purified >= 0, PURIFIED, CENSORED))
    time_ = np.where(hit, zero, np.where(purified >= 0, purified, known_to))
    return time_, status, H


def incidence(time_: np.ndarray, status: np.ndarray, H: int) -> np.ndarray:
    """F(T) = P(tau_enc <= T) at T = 0..H, the Aalen-Johansen cumulative incidence with purification competing and
    censoring at the last known layer (with no censored circuit, the share of circuits with tau_enc <= T)."""
    E = np.zeros((3, H + 1))
    for code in (CENSORED, OBSERVED, PURIFIED):
        np.add.at(E[code], time_[status == code], 1.0)
    C, D1, D2 = E[CENSORED], E[OBSERVED], E[PURIFIED]
    D = D1 + D2
    N = float(len(time_))
    R = N - np.concatenate([[0.0], np.cumsum(C + D)[:-1]])
    with np.errstate(invalid="ignore", divide="ignore"):
        hc = np.where(R - D > 0, C / (R - D), 0.0)
        Gc = np.concatenate([[1.0], np.cumprod(1.0 - hc)[:-1]])
        return np.cumsum(np.where(Gc > 0, D1 / Gc, 0.0)) / N


def t_enc_table(data: Path) -> dict:
    """T_enc = med tau_enc, where F first reaches 1/2, at every (n, j, p), rounded to 4 decimals (as the table of
    encoding times stored it)."""
    pts = points.points_of(common.load_config("leaky-part2"))
    out, t0, counts = {}, time.time(), np.zeros(3, np.int64)
    for n in SIZES:
        for j in JS:
            for p in RATES:
                time_, status, H = tau_enc(store.condition_dir(data, n, pts[j].tag, p))
                out[(n, j, p)] = round(float(level(incidence(time_, status, H), 0.5)[0]), 4)
                counts += np.bincount(status, minlength=3)
        print(f"  T_enc: n = {n} done ({len(JS) * len(RATES)} conditions), {time.time() - t0:.0f} s")
    print(f"  T_enc: {len(out)} conditions; circuits encoded {counts[OBSERVED]}, purified first {counts[PURIFIED]}, "
          f"censored {counts[CENSORED]}")
    return out


def path_length(n: int, j: int, g: int, adj: np.ndarray) -> float:
    """L: the mean shortest-path distance (in bonds) from 64 source qubits drawn without replacement by
    default_rng([n, j, g, 20261118]) (all n at n <= 64) to the other n - 1, breadth-first."""
    rng = np.random.default_rng([n, j, g, 20261118])
    src = np.arange(n) if n <= SOURCES else rng.choice(n, SOURCES, replace=False)
    seen = np.zeros((len(src), n), bool)
    seen[np.arange(len(src)), src] = True
    front = seen.astype(np.float32)
    total, d = 0, 0
    while True:
        d += 1
        new = ((front @ adj) > 0) & ~seen
        c = int(new.sum())
        if c == 0:
            break
        total += d * c
        seen |= new
        front = new.astype(np.float32)
    if not seen.all():
        raise SystemExit(f"n = {n}, j = {j}, g = {g}: a disconnected graph")
    return total / (len(src) * (n - 1))


def invariants(n: int, j: int, point, seed: int) -> tuple[float, float]:
    """The means over graphs g = 0..999 of (n, theta_j) of L and of lambda_2, the Laplacian's second-smallest
    eigenvalue. Graph g is redrawn from the graph seed with SparseGF2's sampler, as the simulations drew it."""
    Ls, lams = [], []
    for g in range(GRAPHS):
        edges = fastgraph.draw(point, n, g, seed)[0]
        adj = np.zeros((n, n), np.float32)
        np.add.at(adj, (edges[:, 0], edges[:, 1]), 1.0)
        np.add.at(adj, (edges[:, 1], edges[:, 0]), 1.0)
        Ls.append(path_length(n, j, g, adj))
        lap = np.diag(adj.sum(axis=1).astype(np.float64)) - adj.astype(np.float64)
        lams.append(float(np.linalg.eigvalsh(lap)[1]))
    return float(np.mean(Ls)), float(np.mean(lams))


def onsets(n: int, cfg: dict) -> dict:
    """The 2 n beta at which L(beta)/L(0) first falls to 1/2 and lambda_2(beta)/lambda_2(0) first rises to 2 on the
    grid j = 1, 2, ...: ln(ratio) linear in theta between the grid angles around the crossing. The angles are computed
    in turn until both have crossed."""
    pts, seed = points.points_of(cfg), int(cfg["seeds"]["graph"])
    vals, out, j = [], {}, 0
    while len(out) < 2:
        vals.append(invariants(n, j, pts[j], seed))
        for key, i, target, falls in (("L", 0, 0.5, True), ("lambda2", 1, 2.0, False)):
            y = vals[j][i] / vals[0][i]
            if key not in out and j > 0 and (y <= target if falls else y >= target):
                y0 = vals[j - 1][i] / vals[0][i]
                t0, t1 = theta_of(j - 1), theta_of(j)
                th = t0 + (math.log(target) - math.log(y0)) * (t1 - t0) / (math.log(y) - math.log(y0))
                out[key] = 2 * n * math.sin(th) ** 2
        j += 1
    return out


def panel_a(Tc: dict, out: Path) -> None:
    """(a) at each size and angle j = 1-49, the median and quartiles over the 19 rates of T_enc(theta_j)/T_enc(0) (the
    ratio to 6 significant digits), against x = 2 n beta_j (6 significant digits); and the gray span's onsets per size,
    4 significant digits."""
    rows = []
    for n in SIZES:
        x = [g6(2 * n * beta_of(j)) for j in JS]
        Y = np.array([[g6(Tc[(n, j, p)] / Tc[(n, 0, p)]) for j in JS] for p in RATES])
        q25, med, q75 = np.percentile(Y, [25, 50, 75], axis=0)
        rows += [[n, j, num(x[j]), num(med[j]), num(q25[j]), num(q75[j])] for j in JS[1:]]
    write(out / "a" / "figS7a.csv", ["n", "j", "x_2nbeta", "median", "q25", "q75"], rows)
    cfg, rows, t0 = common.load_config("leaky-part2"), [], time.time()
    for n in SPAN_SIZES:
        o = onsets(n, cfg)
        rows.append([n, num(g4(o["lambda2"])), num(g4(o["L"]))])
        print(f"  (a) n = {n}: lambda_2 doubles at 2 n beta = {o['lambda2']:.4g}, L halves at {o['L']:.4g}, "
              f"{time.time() - t0:.0f} s")
    write(out / "a" / "figS7a_graphs.csv", ["n", "lambda2_doubles", "L_halves"], rows)


def panel_b(Tc: dict, out: Path) -> None:
    """(b) per pair (n, p), r_j = T_enc(theta_j)/T_enc(0) (T_enc to 6 significant digits) and the share of the drop
    (1 - r_j)/(1 - r_49); at each angle, the median, quartiles, minimum, and maximum over the 171 pairs, 4 significant
    digits."""
    frac = []
    for n in SIZES:
        for p in RATES:
            t = np.array([g6(Tc[(n, j, p)]) for j in JS])
            r = t / t[0]
            frac.append((1 - r) / (1 - r[-1]))
    qs = np.percentile(np.array(frac), [0, 25, 50, 75, 100], axis=0)
    theta = np.arange(len(JS)) * math.pi / 98
    rows = [[j, num(theta[j]), num(g6(beta_of(j)))] + [num(g4(qs[i, j])) for i in (2, 1, 3, 0, 4)] for j in JS]
    write(out / "b" / "figS7b.csv", ["j", "theta", "beta", "median", "q25", "q75", "min", "max"], rows)
    print(f"  (b) {len(frac)} pairs (n, p)")


def main() -> int:
    ap = common.parser("Fig. S7's plotted numbers from the simulation data and the graphs.", HERE)
    ap.add_argument("--panels", nargs="+", default=list("ab"), choices=list("ab"))
    args = common.parse(ap)
    data = args.data["leaky-part2"]
    if not data.is_dir():
        raise SystemExit(f"no data for leaky-part2 in {data}: run `sparsegf2 study run supporting/leaky-part2.json` "
                         "in simulations/, or give --data DIR or --dataset leaky-part2=DIR")
    t = time.time()
    Tc = t_enc_table(data)
    for s in args.panels:
        {"a": panel_a, "b": panel_b}[s](Tc, args.out)
    print(f"written to {args.out} in {time.time() - t:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
