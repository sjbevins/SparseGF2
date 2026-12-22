"""Fig. 3's plotted numbers: every CSV of figures/fig3, written to analysis/fig3/out/.

    python make_fig3_data.py [--data DIR] [--dataset NAME=DIR ...] [--out DIR] [--panels a b c d]

(a), (b), and (d) read the datasets fp-10k, fronts-100k, and fp-large-n; (c) reads leaky-n2048. The link between (a)
and (c) is written with (a). Definitions, data, and seeds: README.md. About 5 minutes on one core.
"""
from __future__ import annotations

import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
from sparsegf2.study.planner import graphs_for

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common  # noqa: E402
from common import num, write  # noqa: E402

FRONTS = ("fp-10k", "fronts-100k", "fp-large-n")  # the datasets of (a), (b), and (d)
P_HALF = {"0": "0.0728", "1": "0.1779"}  # p ~ p_c/2 on the ring (beta = 0) and on fully rewired graphs (beta = 1)
SIZES_AB = [256, 512, 1024, 2048, 4096]  # the curves of (a) and (b)
N_C = 2048  # (c): n = 2048, beta = 1


def tau_enc(st, beta: str, n: int, p: str) -> np.ndarray:
    """tau_enc of graphs 0..G-1 (one circuit each), in graph order; -1 if a circuit purifies first or reaches the depth
    without it. These datasets stop each circuit at its tau_enc, the first layer with d_cont >= 2."""
    fp = st.first_passage(n, p, q=2, beta=beta)
    return np.where(fp.observed, fp.times, -1).astype(np.int64)


class Fronts:
    """tau_enc at p ~ p_c/2 of each (beta, n), read from the dataset holding the most graphs of it (graph g of a
    condition is the same circuit in each of the three)."""

    def __init__(self, data: dict):
        self.study = {name: common.open_study(name, data) for name in FRONTS}
        self.read_ = {}

    def sizes(self) -> list[int]:
        return sorted({n for st in self.study.values() for n in st.sizes})

    def read(self, beta: str, n: int) -> dict:
        """tau_enc of (beta, n) at p ~ p_c/2, its G graphs and depth H, and the dataset it was read from."""
        if (beta, n) not in self.read_:
            have = [name for name, st in self.study.items() if n in st.sizes and beta in st.betas]
            name = max(have, key=lambda k: graphs_for(self.study[k].cfg, n))
            st, p = self.study[name], P_HALF[beta]
            tau = tau_enc(st, beta, n, p)
            self.read_[(beta, n)] = {"p": p, "G": len(tau), "H": st.depth(n, beta), "tau": tau, "dataset": name}
        return self.read_[(beta, n)]


def phi(tau: np.ndarray, T_max: int, weights: np.ndarray | None = None) -> np.ndarray:
    """Phi(T) = P(tau_enc <= T) at T = 0..T_max over all circuits (never, or later than T_max: not yet); weights: how
    often each circuit is drawn (a resample)."""
    ok = (tau >= 0) & (tau <= T_max)
    w = None if weights is None else weights[ok]
    counts = np.bincount(tau[ok], weights=w, minlength=T_max + 1)
    return np.cumsum(counts) / (len(tau) if weights is None else weights.sum())


def level(F: np.ndarray, q: float) -> np.ndarray:
    """The depth where each row of F (curves x layers, T = 0, 1, ...) first reaches q, linear between layers; NaN where
    it never does."""
    F = np.atleast_2d(F)
    hit = F >= q
    out = np.full(len(F), np.nan)
    rows = np.flatnonzero(hit.any(axis=1))
    t = hit[rows].argmax(axis=1)
    f1, f0 = F[rows, t], F[rows, np.maximum(t - 1, 0)]
    with np.errstate(invalid="ignore", divide="ignore"):
        out[rows] = np.where(t == 0, 0.0, t - 1 + (q - f0) / (f1 - f0))
    return out


def falls_below(Y: np.ndarray, y: float) -> np.ndarray:
    """The depth T >= 1 where each row of Y first falls below y, linear between layers; NaN where it never does."""
    Y = np.atleast_2d(Y)
    hit = Y < y
    hit[:, 0] = False
    out = np.full(len(Y), np.nan)
    rows = np.flatnonzero(hit.any(axis=1))
    t = hit[rows].argmax(axis=1)
    a, b = Y[rows, t - 1], Y[rows, t]
    same = a == b
    out[rows] = np.where(same, t, t - 1 + (a - y) / np.where(same, 1.0, a - b))
    return out


def exposed(st, p: str, T_max: int) -> tuple[np.ndarray, np.ndarray]:
    """(c): whether each circuit holds a code (k > 0), and its exposed qubits l (N_log), at T = 0..T_max."""
    tr = st.trajectories(N_C, p, beta="1", depth=T_max)
    return tr.alive, tr.require_nlog()


def t_enc_and_t_1n(alive: np.ndarray, ell: np.ndarray, draws: list) -> dict:
    """(c): T_enc = med tau_enc and T_1/n, the first layer where <l | k > 0> < 1, with their 16th and 84th percentiles
    over the resamples `draws` (row indices), each rounded to 3 decimals; None where not reached (a percentile: where
    fewer than 95% of the resamples reach it)."""
    G, L = alive.shape
    clean = alive & (ell == 0)
    tau = np.where(clean[:, 1:].any(axis=1), clean[:, 1:].argmax(axis=1) + 1, -1)
    W = np.array([np.bincount(d, minlength=G) for d in draws], dtype=np.float64)  # resamples x circuits
    W = np.vstack([np.ones(G), W])  # row 0: the data themselves
    codes, total = W @ alive.astype(np.float64), W @ np.where(alive, ell, 0).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_ell = np.where(codes > 0, total / np.maximum(codes, 1), np.inf)
    out = {}
    for name, v in (("T_enc", level(np.array([phi(tau, L - 1, w) for w in W]), 0.5)),
                    ("T_1n", falls_below(mean_ell, 1.0))):
        est, b = v[0], v[1:]
        ok = np.isfinite(b)
        lo, hi = np.percentile(b[ok], (16, 84)) if ok.mean() >= 0.95 else (np.nan, np.nan)
        out[name] = tuple(round(float(x), 3) if np.isfinite(x) else None for x in (est, lo, hi))
    return out


def graph_resamples(n: int, beta: str, G: int, B: int, chunk: int = 50):
    """(d): B resamples of the G graphs of (n, beta) as multiplicities, chunk x G at a time: one multinomial draw per
    resample from the generator seeded [n, beta's index in ("0", "1"), 5]."""
    rng = np.random.default_rng([n, ("0", "1").index(beta), 5])
    for start in range(0, B, chunk):
        yield rng.multinomial(G, np.full(G, 1 / G), size=min(chunk, B - start))


def wls(x: np.ndarray, y: np.ndarray, sig: np.ndarray) -> tuple[float, float, float]:
    """Slope, intercept, and chi^2 of the least-squares line y = intercept + slope x, weighted by 1/sig^2."""
    w = 1.0 / sig ** 2
    X = np.stack([np.ones_like(x), x], axis=1)
    c = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (w * y))
    return float(c[1]), float(c[0]), float((w * (y - X @ c) ** 2).sum())


def fit(sizes: list[int], T: np.ndarray, Tb: np.ndarray, law: str) -> dict:
    """(d): T_enc against n, "power" (ln T_enc = ln A + x ln n) or "log" (T_enc = a + b ln n), weighted by the variance
    of the resampled T_enc (sizes x resamples; a resample undefined at any size is left out); the slope's 95% interval
    from the same fit on each resample."""
    x = np.log(np.asarray(sizes, np.float64))
    Tb = Tb[:, np.isfinite(Tb).all(axis=0)]
    y, yb = (np.log(T), np.log(Tb)) if law == "power" else (T, Tb)
    sig = yb.std(axis=1, ddof=1)
    slope, intercept, chi2 = wls(x, y, sig)
    slopes = np.array([wls(x, yb[:, j], sig)[0] for j in range(yb.shape[1])])
    lo, hi = np.percentile(slopes, [2.5, 97.5])
    dof = len(sizes) - 2
    return {"slope": slope, "lo": float(lo), "hi": float(hi), "intercept": intercept, "chi2": chi2, "dof": dof,
            "chi2_dof": chi2 / dof}


def panel_a(fronts: Fronts, out: Path) -> None:
    """(a) Phi_n(T) at T = 4..1000 with its 16-84% band over 200 graph resamples; and the link's T_enc."""
    T_max, B = 1000, 200
    rng = np.random.default_rng(20261117)  # one generator, drawn curve after curve in the order below
    rows = []
    for beta in ("0", "1"):
        for n in SIZES_AB:
            c = fronts.read(beta, n)
            tau, G = c["tau"], c["G"]
            F = phi(tau, T_max)
            Fb = np.array([phi(tau[rng.integers(0, G, G)], T_max) for _ in range(B)])
            lo, hi = np.quantile(Fb, 0.16, axis=0), np.quantile(Fb, 0.84, axis=0)
            # the figure's curves were kept in single precision: the CSV holds Phi and its band as float32
            F, lo, hi = (np.float32(v).astype(float) for v in (F, lo, hi))
            rows += [[beta, n, num(c["p"]), G, T, num(F[T]), num(lo[T]), num(hi[T])] for T in range(4, T_max + 1)]
    write(out / "a" / "fig3a_fronts.csv", ["beta", "n", "p", "graphs", "T", "Phi", "Phi_lo", "Phi_hi"], rows)
    # the link: T_enc of (a)'s curve at n = 2048, beta = 1, down to (c)'s star at its rate (every 0.01) nearest p
    p = P_HALF["1"]
    link = float(level(phi(fronts.read("1", N_C)["tau"], T_max), 0.5)[0])
    write(out / "fig3_link.csv", ["n", "beta", "p", "T_enc", "p_star"],
          [[N_C, "1", num(p), num(link), num(round(float(p), 2))]])


def panel_b(fronts: Fronts, out: Path) -> None:
    """(b) Phi_n against u = (T - T_enc)/w, Phi_n linear between layers, at u = -4..6 every 0.01."""
    u = np.linspace(-4.0, 6.0, 1001)
    rows = []
    for beta in ("0", "1"):
        for n in SIZES_AB:
            c = fronts.read(beta, n)
            F = phi(c["tau"], c["H"])
            q25, t_enc, q75 = (float(level(F, q)[0]) for q in (0.25, 0.5, 0.75))
            w = q75 - q25
            Phi = np.interp(t_enc + u * w, np.arange(c["H"] + 1), F)
            rows += [[beta, n, c["p"], c["G"], num(t_enc), num(w), num(x), num(y)] for x, y in zip(u, Phi)]
    write(out / "b" / "fig3b_fronts.csv", ["beta", "n", "p", "graphs", "T_enc", "w", "u", "Phi"], rows)


def panel_c(data: dict, out: Path) -> None:
    """(c) n = 2048, beta = 1: the map <l | k > 0>/n over (p, T), and the fronts T_enc and T_1/n with their 16-84%
    ranges over 200 graph resamples."""
    st = common.open_study("leaky-n2048", data)
    T_max = st.depth(N_C, "1")  # 1000
    rates = st.rates(N_C, "1")

    # the map: every rate p >= 0.05 (every 0.005), layers 1..1000, empty where no circuit holds a code
    rows = []
    for p in rates:
        if Fraction(p) < Fraction("0.05"):
            continue
        alive, ell = exposed(st, p, T_max)
        codes = alive.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            m = np.where(codes > 0, np.where(alive, ell, 0).sum(axis=0) / (codes * N_C), np.nan)
        m = np.float32(m).astype(float)  # the map was kept in single precision
        rows += [[num(p), T, num(m[T])] for T in range(1, T_max + 1)]
    write(out / "c" / "fig3c_map.csv", ["p", "T", "ell"], rows)

    # the fronts, every 0.01 from p = 0.05. The resamples were drawn in two passes, each with its own generator
    # default_rng(20261110) and 200 draws rng.integers(0, G, G) per (beta, p) in turn: beta = 0 then beta = 1 at
    # p = 0.01..0.35, then the same at p = 0.36..0.95. The beta = 0 draws only keep the streams in step.
    G, B = 1000, 200
    hundredths = [p for p in rates if (Fraction(p) * 100).denominator == 1]
    passes = [[p for p in hundredths if Fraction(p) <= Fraction("0.35")],
              [p for p in hundredths if Fraction(p) > Fraction("0.35")]]
    fronts = {}
    for ps in passes:
        rng = np.random.default_rng(20261110)
        for beta in ("0", "1"):
            for p in ps:
                draws = [rng.integers(0, G, G) for _ in range(B)]
                if beta == "1" and Fraction(p) >= Fraction("0.05"):
                    fronts[p] = t_enc_and_t_1n(*exposed(st, p, T_max), draws)
    curves = {"T_enc": [], "T_1n": []}
    for p in sorted(fronts, key=Fraction):
        for name, (v, lo, hi) in fronts[p].items():
            if v is not None:
                curves[name].append([name, num(p), num(v), num(0.0 if lo is None else max(v - lo, 0.0)),
                                     num(0.0 if hi is None else max(hi - v, 0.0))])
    write(out / "c" / "fig3c_fronts.csv", ["curve", "p", "T", "err_lo", "err_hi"], curves["T_enc"] + curves["T_1n"])


def panel_d(fronts: Fronts, out: Path) -> None:
    """(d) T_enc against n with its 16-84% range over 1000 graph resamples, and the fits over n >= 512."""
    B, n_fit = 1000, 512
    laws = {"0": "power", "1": "log"}
    tc, fits = [], []
    for beta in ("0", "1"):
        sizes, T, Tb = [], [], []
        for n in fronts.sizes():
            c = fronts.read(beta, n)
            tau, G, H = c["tau"], c["G"], c["H"]
            t_enc = float(level(phi(tau, H), 0.5)[0])
            tb = np.concatenate([level(np.array([phi(tau, H, w) for w in W]), 0.5)
                                 for W in graph_resamples(n, beta, G, B)])
            ok = np.isfinite(tb)
            q16, q84 = np.percentile(tb[ok], [16, 84]) if ok.mean() >= 0.975 else (np.nan, np.nan)
            tc.append([beta, c["p"], n, num(round(t_enc, 3)), num(round(q16, 3)), num(round(q84, 3)), G])
            sizes.append(n), T.append(t_enc), Tb.append(tb)
            print(f"  (d) beta = {beta}, n = {n}: {G} graphs ({c['dataset']}), T_enc = {t_enc:.3f}")
        use = [i for i, n in enumerate(sizes) if n >= n_fit]
        f = fit([sizes[i] for i in use], np.array([T[i] for i in use]), np.array([Tb[i] for i in use]), laws[beta])
        fits.append([beta, P_HALF[beta], laws[beta], num(f["slope"]), num(f["lo"]), num(f["hi"]), num(f["intercept"]),
                     num(f["chi2_dof"]), sizes[use[0]], sizes[use[-1]], min(sizes), max(sizes)])
    write(out / "d" / "fig3d_tc.csv", ["beta", "p", "n", "T_enc", "T_enc_q16", "T_enc_q84", "graphs"], tc)
    write(out / "d" / "fig3d_fits.csv", ["beta", "p", "law", "slope", "slope_lo", "slope_hi", "intercept", "chi2_dof",
                                          "fit_n_min", "fit_n_max", "n_from", "n_to"], fits)


def main() -> int:
    ap = common.parser("Fig. 3's plotted numbers from the simulation data.", HERE)
    ap.add_argument("--panels", nargs="+", default=list("abcd"), choices=list("abcd"))
    args = common.parse(ap)
    fronts = Fronts(args.data)
    for s in args.panels:
        t = time.time()
        if s == "c":
            panel_c(args.data, args.out)
        else:
            {"a": panel_a, "b": panel_b, "d": panel_d}[s](fronts, args.out)
        print(f"({s}) written to {args.out} in {time.time() - t:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
