"""The model of Eq. (S32) and its fit (step "fit"): the data fit of each angle from its starts, and the refit of each
graph resample. Definitions: README.md.

    y = z ln n + F(x) + n^-omega G(x),   x = (d + b d^2) n^(1/nu),   d = p - p_c

F and G are Chebyshev series of degrees K = 8 and L = 2 in x mapped onto [-1, 1] by the cells' extremes. The linear
part (z and the coefficients) is solved by weighted least squares at each value of the nonlinear part (p_c, u = 1/nu,
ln omega, b), which SciPy's bounded least squares searches.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

from cells import beta, fl, load_cells, read_csv, theta
from common import num, write  # (cells.py puts analysis/ on the path)

HERE = Path(__file__).resolve().parent
K, L = 8, 2  # the degrees of F and G
KEYS = ("pc", "u", "lw", "b")  # the nonlinear parameters: p_c, u = 1/nu, lw = ln omega, b
BOUNDS = {"u": (0.2, 1.5), "lw": (math.log(0.1), math.log(6.0)), "b": (-60.0, 60.0)}  # p_c: the angle's box
NMAX_B = {256: 200, 512: 200, 1024: 2000}  # the fit with sizes up to n_max uses the cells (and refits) of B resamples
FIT_HEAD = (["j", "theta", "beta", "p_c", "nu", "z", "omega", "b", "chi2", "dof", "cells", "pc_t", "u_t", "lw_t", "b_t",
             "box_lo", "box_hi"] + [f"f{i}" for i in range(K + 1)] + [f"g{i}" for i in range(L + 1)])
REFIT_HEAD = ["j", "rep", "p_c", "nu", "z", "omega", "chi2"]


def fit_data(c: dict, nmax: int, b: int | None = None) -> tuple:
    """(n, p, y, s) of the cells with n <= nmax: the data (b None) or resample b (its y, its NaN cells dropped; s the
    data's)."""
    y = c["y"] if b is None else c["boot"][b]
    keep = (c["n"] <= nmax) & np.isfinite(y)
    return c["n"][keep], c["p"][keep], y[keep], c["s"][keep]


def unpack(th) -> tuple:
    """(p_c, u, omega, b) from the optimizer's (p_c, u, ln omega, b)."""
    pc, u, lw, b = th
    return pc, u, math.exp(lw), b


def design(n, p, th, k=K, l=L) -> np.ndarray:
    """The columns of the linear part at the nonlinear parameters th: ln n, T_0..T_k(v), n^-omega T_0..T_l(v), with
    x = (d + b d^2) n^u and v = x mapped onto [-1, 1] by its extremes."""
    pc, u, om, b = unpack(th)
    d = p - pc
    x = (d + b * d * d) * n ** u
    lo, hi = float(x.min()), float(x.max())
    v = 2 * (x - lo) / max(hi - lo, 1e-12) - 1
    T = np.polynomial.chebyshev.chebvander(v, max(k, l))
    return np.hstack([np.log(n)[:, None], T[:, :k + 1], n[:, None] ** (-om) * T[:, :l + 1]])


def resid(th, D, k=K, l=L) -> tuple:
    """The weighted residuals (y - A c)/s, and c, the weighted least-squares solution of the linear part."""
    n, p, y, s = D
    A = design(n, p, th, k, l)
    sw = 1 / s  # the weights (multiplied, not divided: the last digits depend on it)
    c, *_ = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)
    return (y - A @ c) * sw, c


def fit(D, starts: list, box: tuple, k=K, l=L) -> dict:
    """Eq. (S32) fitted to the cells D = (n, p, y, s): bounded least squares (SciPy's "trf") from each start, the
    lowest chi^2 kept. k, l: the degrees of F and G (the error budget varies them)."""
    from scipy.optimize import least_squares
    lo = np.array([box[0]] + [BOUNDS[q][0] for q in KEYS[1:]])
    hi = np.array([box[1]] + [BOUNDS[q][1] for q in KEYS[1:]])
    best = None
    for st in starts:
        x0 = np.clip([st[q] for q in KEYS], lo + 1e-9, hi - 1e-9)
        r = least_squares(lambda th: resid(th, D, k, l)[0], x0, bounds=(lo, hi), method="trf", xtol=1e-12,
                          ftol=1e-12, gtol=1e-12, max_nfev=4000)
        chi2 = float(r.fun @ r.fun)
        if best is None or chi2 < best["chi2"]:
            _, c = resid(r.x, D, k, l)
            pc, u, om, b = unpack(r.x)
            best = {"chi2": chi2, "cells": len(D[2]), "dof": len(D[2]) - c.size - len(KEYS), "p_c": pc, "nu": 1 / u,
                    "omega": om, "b": b, "z": float(c[0]), "theta": r.x.tolist(), "coef": c}
    return best


def start_center(j: int) -> dict:
    """The start center of theta_j (starts.csv: p_c, nu, omega, b, and u_t, lw_t)."""
    r = next(r for r in read_csv(HERE / "starts.csv") if int(r["j"]) == j)
    return {k: float(v) for k, v in r.items()}


def box_around(pc: float) -> tuple:
    """The p_c bounds of the search: p_c +- 0.05, within 0.05-0.7."""
    return max(0.05, pc - 0.05), min(0.7, pc + 0.05)


def starts_around(pc, nu, om, b) -> list:
    """37 starts: the center, and p_c + (-0.004, 0, 0.004) x nu (0.9, 1, 1.1) x omega (0.5, 1.6) x b (0, b)."""
    out = [{"pc": pc, "u": 1 / nu, "lw": math.log(om), "b": b}]
    for dpc in (-0.004, 0.0, 0.004):
        for f in (0.9, 1.0, 1.1):
            for omx in (0.5, 1.6):
                for bb in (0.0, b):
                    out.append({"pc": pc + dpc, "u": 1 / (nu * f), "lw": math.log(om * omx), "b": bb})
    return out


def run_fit(out: Path, nmax: int, j: int, r0: int, r1: int) -> None:
    """The data fit of theta_j from the 37 starts around its start center (-> fit_n<nmax>/fit_<JJ>.csv), and the refits
    of resamples r0..r1-1, each from the data fit and from it with ln omega -+ 0.4
    (-> fit_n<nmax>/refits_<JJ>_<r0>-<r1>.csv)."""
    d = out / f"fit_n{nmax}"
    t0 = time.time()
    c = load_cells(out, NMAX_B[nmax], j)
    sc = start_center(j)
    box = box_around(sc["p_c"])
    f0 = fit(fit_data(c, nmax), starts_around(sc["p_c"], sc["nu"], sc["omega"], sc["b"]), box)
    coef = f0["coef"]
    write(d / f"fit_{j:02d}.csv", FIT_HEAD,
          [[j, num(theta(j)), num(beta(j))] + [num(f0[k]) for k in ("p_c", "nu", "z", "omega", "b", "chi2")]
           + [f0["dof"], f0["cells"]] + [num(v) for v in f0["theta"]] + [num(v) for v in box]
           + [num(v) for v in coef[1:K + 2]] + [num(v) for v in coef[K + 2:K + 3 + L]]])
    t1 = time.time()
    th = dict(zip(KEYS, f0["theta"]))
    starts = [th, {**th, "lw": th["lw"] + 0.4}, {**th, "lw": th["lw"] - 0.4}]
    rows = []
    for b in range(r0, min(r1, NMAX_B[nmax])):
        f = fit(fit_data(c, nmax, b), starts, box)
        rows.append([j, b] + [num(f[k]) for k in ("p_c", "nu", "z", "omega", "chi2")])
    if r1 > r0:
        write(d / f"refits_{j:02d}_{r0}-{r1}.csv", REFIT_HEAD, rows)
    print(f"  n_max = {nmax}, j = {j}: fit in {t1 - t0:.1f} s (p_c {f0['p_c']:.5f}, nu {f0['nu']:.4f}, z {f0['z']:.4f}, "
          f"{f0['cells']} cells); {len(rows)} refits in {time.time() - t1:.1f} s", flush=True)


def merge(out: Path, nmax: int, angles: list) -> None:
    """fit_n<nmax>/fits.csv (the data fits of these angles) and refits.csv (every resample of each, in order), from the
    parts; each resample must be there exactly once."""
    d = out / f"fit_n{nmax}"
    write(d / "fits.csv", FIT_HEAD, [[r[k] for k in FIT_HEAD] for j in angles for r in read_csv(d / f"fit_{j:02d}.csv")])
    have = {}
    for f in sorted(d.glob("refits_*_*-*.csv")):
        for r in read_csv(f):
            key = (int(r["j"]), int(r["rep"]))
            if key in have:
                raise SystemExit(f"{f.name}: resample {key} twice")
            have[key] = [r[k] for k in REFIT_HEAD]
    B = NMAX_B[nmax]
    missing = [(j, b) for j in angles for b in range(B) if (j, b) not in have]
    if missing:
        raise SystemExit(f"n_max = {nmax}: {len(missing)} refits missing, e.g. {missing[:4]}")
    write(d / "refits.csv", REFIT_HEAD, [have[(j, b)] for j in angles for b in range(B)])
    print(f"  wrote {d / 'fits.csv'} and refits.csv ({len(angles)} angles x {B})")


def load_fits(out: Path, nmax: int) -> dict:
    """{j: the data fit's row of fits.csv, as floats (j, dof, cells as ints)}"""
    return {int(r["j"]): {k: (int(v) if k in ("j", "dof", "cells") else fl(v)) for k, v in r.items()}
            for r in read_csv(Path(out) / f"fit_n{nmax}" / "fits.csv")}


def load_refits(out: Path, nmax: int) -> dict:
    """{quantity: {j: its refits (B,)}} from refits.csv, quantity one of p_c, nu, z, omega, chi2."""
    rows = read_csv(Path(out) / f"fit_n{nmax}" / "refits.csv")
    by = {k: {} for k in REFIT_HEAD[2:]}
    for r in rows:
        for k in by:
            by[k].setdefault(int(r["j"]), []).append(fl(r[k]))
    return {k: {j: np.array(v) for j, v in v_by_j.items()} for k, v_by_j in by.items()}

