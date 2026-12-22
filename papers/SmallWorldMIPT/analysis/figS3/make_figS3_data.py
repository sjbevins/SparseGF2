"""Fig. S3's plotted numbers: every CSV of figures/figS3, written to analysis/figS3/out/.

    python make_figS3_data.py [--data DIR] [--dataset NAME=DIR ...] [--out DIR] [--panels a b c]

Every panel reads the dataset theta50 (n = 96-256, all 50 angles, every layer); (c) also reads rate-distance (the low
rates p = 0.001-0.045, 0.075, 0.125 at the five depths, and n = 256 at T = 64). Definitions: README.md. 12-30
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
from common import g6, num, write  # noqa: E402

FIT = [96, 128, 160, 192, 224, 256]  # the sizes of every fit
R0 = 0.25  # the code rate
FAM = {"4log2n": lambda n: round(4 * math.log2(n)), "8log2n": lambda n: round(8 * math.log2(n)),
       "16log2n": lambda n: round(16 * math.log2(n)), "n": lambda n: n, "4n": lambda n: 4 * n}
T256 = {m: f(256) for m, f in FAM.items()}  # (a): the fixed depths T = 32, 64, 128, 256, 1024
N256_ANGLES = [0, 13, 18, 23, 49]  # (c): where rate-distance's n = 256, T = 64 conditions are used (README.md)
SUMS = ("alive", "k_sum", "d_sum", "d_sq")


def tags(st) -> list[tuple[str, str]]:
    """(key, folder tag) of the study's betas in increasing order: index j is theta_j of the 50-angle grid."""
    return [(p.key, p.tag) for p in st.plan.points]


def layer_sums(st, n: int, tag: str, p: str) -> dict:
    """One condition's sums over its circuits at every layer 0..T (SparseGF2's derive.compute, from the stored change
    points): alive (circuits holding a code), k_sum, d_sum, d_sq (d_cont, 0 where k = 0)."""
    folder = store.condition_dir(st.data, n, tag, p)
    G, C = int(st.cfg["sampling"]["graphs_per_beta"]), int(st.cfg["circuit"]["circuits_per_graph"])
    s = derive.compute(folder, n, G, C)
    return {q: derive.at(s, q, st.depth(n)) for q in SUMS}


def at_depth_sums(st, n: int, tag: str, p: str) -> dict:
    """A condition recorded at given depths (record at_depths: d_cont): {T: the sums of layer_sums at T}, over graphs
    g < G (one circuit each); k at T from the first passages."""
    folder = store.condition_dir(st.data, n, tag, p)
    G = int(st.cfg["sampling"]["graphs_per_beta"])
    s = store.read(folder, want_extras=True)
    keep = (s["g"] < G) & (s["c"] == 0)
    if int(keep.sum()) != G:
        raise SystemExit(f"{folder}: {int(keep.sum())} of the {G} circuits are stored")
    e = s["extras"]["at_depths"]
    fp = s["first_passage"][keep]
    out = {}
    for i, T in enumerate(e["layers"]):
        k = store.k_of(fp, T)[:, T].astype(np.float64)
        d = e["arrays"]["dcont"][keep][:, i].astype(np.float64)  # 0 where k = 0
        ok = k > 0
        out[int(T)] = {"alive": float(ok.sum()), "k_sum": float(k[ok].sum()), "d_sum": float(d.sum()),
                       "d_sq": float((d ** 2).sum())}
    return out


class RateDistance:
    """(c)'s extra rates from the rate-distance dataset: its low-rate config (all angles, n = 64-256, the five depths)
    everywhere, and its n = 256 config (T = 64) at the angles N256_ANGLES only."""

    def __init__(self, data: dict):
        self.lowp = common.open_study("rate-distance", data, "supporting/rate-distance_lowp.json")
        self.n256 = common.open_study("rate-distance", data, "supporting/rate-distance_n256.json")

    def sums(self, n: int, j: int, key: str, layers: dict) -> dict:
        """{p (float): {family: sums}} of theta_j (beta key `key`) at the depths `layers` (family -> T); where both
        configs hold a rate, the n = 256 config's."""
        out: dict = {}
        for st, use in ((self.n256, n == 256 and j in N256_ANGLES), (self.lowp, True)):
            tag = dict(tags(st)).get(key)
            if not use or n not in st.sizes or tag is None:
                continue
            for p in st.rates(n, key):
                if not store.segments(store.condition_dir(st.data, n, tag, p)):
                    raise SystemExit(f"rate-distance: n = {n}, beta = {key}, p = {p}: nothing stored")
                at = at_depth_sums(st, n, tag, p)
                for m, T in layers.items():
                    if T in at:
                        out.setdefault(float(p), {}).setdefault(m, at[T])
        return out


def curves(sums: list, n: int) -> tuple:
    """Per layer, over the rates sorted: <k | k > 0>/n, <d_cont | k > 0>, and its standard error over the codes."""
    ps, K, Dm, Ds = [], [], [], []
    for p, s in sums:
        al, ks, ds, dq = (s[q].astype(float) for q in SUMS)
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


def rate_row(p: float, s: dict, n: int):
    """(c): one rate's [p, <k | k > 0>/n, <d_cont | k > 0>/n, its standard error] from the sums at one depth, to 6
    significant digits, as they were kept; None where no circuit holds a code."""
    al = s["alive"]
    if al < 1:
        return None
    km, dm = s["k_sum"] / al, s["d_sum"] / al
    dse = math.sqrt(max(s["d_sq"] / al - dm * dm, 0.0) / (al - 1)) if al > 1 else 0.0
    return [p, g6(km / n), g6(dm / n), g6(dse / n)]


def rows_at_rate(rows: list):
    """As at_rate, on (c)'s rows [p, <k>/n, <d_cont>/n, se]."""
    rows = sorted(rows, key=lambda x: x[0])
    for a, b in zip(rows[:-1], rows[1:]):
        if a[1] >= R0 > b[1]:
            f = (a[1] - R0) / (a[1] - b[1])
            return a[2] + f * (b[2] - a[2]), a[3] + f * (b[3] - a[3])
    return None


def angle_numbers(st, rd: RateDistance | None, j: int) -> dict:
    """Everything the three panels take from theta_j: (a) alpha_T at every depth, (b) gamma along each family, (c)
    alpha along each family."""
    key, tag = tags(st)[j]
    dT, rate_rows = {}, {}
    for n in FIT:
        sums = [(float(p), layer_sums(st, n, tag, p)) for p in st.rates(n, key)]
        p, K, Dm, Ds = curves(sums, n)
        dT[n] = [at_rate(p, K[:, t], Dm[:, t], Ds[:, t]) if t > 0 else None for t in range(K.shape[1])]
        if rd is not None:  # (c): each rate's row at the five depths, theta50's, then rate-distance's where it has none
            M = {m: f(n) for m, f in FAM.items()}
            per = {m: {} for m in M}
            for pf, s in sums:
                for m, T in M.items():
                    r = rate_row(pf, {q: float(s[q][T]) for q in SUMS}, n)
                    if r:
                        per[m][pf] = r
            for pf, cell in rd.sums(n, j, key, M).items():
                for m, s in cell.items():
                    if pf not in per[m]:
                        r = rate_row(pf, s, n)
                        if r:
                            per[m][pf] = r
            rate_rows[n] = {m: [per[m][q] for q in sorted(per[m])] for m in M}
    out = {"alpha_T": {}, "gamma": {}, "alpha": {}}
    # (a) alpha_T: the fit at one depth T for every size; rounded to 4 decimals
    for T in range(1, min(len(v) for v in dT.values())):
        pts = [dT[n][T] for n in FIT]
        if all(v is not None and v[0] > 0 and v[1] > 0 for v in pts):
            a, ae = wfit(np.log(FIT), np.log([v[0] for v in pts]), np.array([v[1] / v[0] for v in pts]))
            out["alpha_T"][T] = (round(a, 4), round(ae, 4))

    # (b) gamma = d ln<d_cont>/d ln T at T(n), between layers round(T/1.25) and round(1.25 T), averaged over sizes
    def gamma(n, T):
        lo, hi = int(round(T / 1.25)), int(round(T * 1.25))
        if hi >= len(dT[n]) or dT[n][lo] is None or dT[n][hi] is None:
            return None
        return math.log(dT[n][hi][0] / dT[n][lo][0]) / math.log(hi / lo)

    for m, Tf in FAM.items():
        Ts = [Tf(n) for n in FIT]
        if not all(T < len(dT[n]) and dT[n][T] is not None and dT[n][T][1] > 0 for n, T in zip(FIT, Ts)):
            continue
        g = [x for x in (gamma(n, T) for n, T in zip(FIT, Ts)) if x is not None]
        if g and any(Tf(q) in out["alpha_T"] for q in (160, 192)):
            out["gamma"][m] = round(float(np.mean(g)), 3)
    # (c) alpha along each family, from the rate rows at the five depths (6 digits); rounded to 3 decimals
    if rd is not None:
        for m in FAM:
            pts = {n: rows_at_rate(rate_rows[n][m]) for n in FIT if rate_rows[n][m]}
            pts = {n: v for n, v in pts.items() if v is not None and v[0] > 0}
            ok = [n for n in FIT if n in pts and pts[n][1] > 0]
            if len(ok) == len(FIT):
                a, ae = wfit(np.log(ok), np.log([pts[n][0] * n for n in ok]),
                             np.array([pts[n][1] / pts[n][0] for n in ok]))
                out["alpha"][m] = (round(a, 3), round(ae, 3))
    return out


def cell(v) -> str:
    """A number as the CSVs write it; empty where there is none."""
    return "" if v is None else num(v)


def main() -> int:
    ap = common.parser("Fig. S3's plotted numbers from the simulation data.", HERE)
    ap.add_argument("--panels", nargs="+", default=list("abc"), choices=list("abc"))
    args = common.parse(ap)
    t0 = time.time()
    st = common.open_study("theta50", args.data)
    rd = RateDistance(args.data) if "c" in args.panels else None
    res = []
    for j in range(50):
        res.append(angle_numbers(st, rd, j))
        print(f"  j = {j}: {time.time() - t0:.0f} s", flush=True)
    theta = np.arange(50) * pi / 98
    beta = np.sin(theta) ** 2
    lead = [[j, num(theta[j]), num(beta[j])] for j in range(50)]
    none = (None, None)
    if "a" in args.panels:
        cols = [f"{q}_T{T256[m]}" for m in FAM for q in ("alpha", "se")]
        rows = [lead[j] + [cell(v) for m in FAM for v in r["alpha_T"].get(T256[m], none)] for j, r in enumerate(res)]
        write(args.out / "a" / "figS3a.csv", ["j", "theta", "beta"] + cols, rows)
    if "b" in args.panels:
        rows = [lead[j] + [cell(r["gamma"].get(m)) for m in FAM] for j, r in enumerate(res)]
        write(args.out / "b" / "figS3b.csv", ["j", "theta", "beta"] + [f"gamma_{m}" for m in FAM], rows)
    if "c" in args.panels:
        cols = [f"{q}_{m}" for m in FAM for q in ("alpha", "se")]
        rows = [lead[j] + [cell(v) for m in FAM for v in r["alpha"].get(m, none)] for j, r in enumerate(res)]
        write(args.out / "c" / "figS3c.csv", ["j", "theta", "beta"] + cols, rows)
    print(f"wrote {args.out} in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
