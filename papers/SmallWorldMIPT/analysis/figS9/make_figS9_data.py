"""Fig. S9's plotted numbers: every CSV of figures/figS9, written to analysis/figS9/out/.

    python make_figS9_data.py [--fss DIR] [--out DIR] [--angles 0 10]

The loss landscapes of the final fit (Eq. (S32), n = 64-1024) at j = 0, 10, 13, 18, 23, 30, 49: profiles of chi^2,
every parameter not on the axes refitted, from ../fss/out (the B = 2000 cells and the n_max = 1024 data fits). About
4-5 minutes per angle; --angles splits them over processes. Definitions and the search: README.md.
"""
from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path

import numpy as np
from numpy.polynomial import chebyshev as C

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "fss"))
from cells import load_cells  # noqa: E402
from common import num, parse, parser, write  # noqa: E402
from model import K, L, fit_data, load_fits  # noqa: E402

ANGLES = [0, 10, 13, 18, 23, 30, 49]
KEYS = ("p_c", "nu", "omega", "b", "z")
NAMES = ("p_c", "nu", "omega", "b")  # the nonlinear parameters, searched directly (z is linear)
NU, OM, BB = (1 / 1.5, 5.0), (0.1, 6.0), 60.0  # the fit's bounds: 1/nu in [0.2, 1.5], omega in [0.1, 6], |b| <= 60
LB = {"p_c": 0.0, "nu": NU[0], "omega": OM[0], "b": -BB}
UB = {"p_c": 1.0, "nu": NU[1], "omega": OM[1], "b": BB}
LIM = {"p_c": (0.0, 1.0), "nu": NU, "omega": OM, "b": (-BB, BB), "z": (-2.0, 3.0)}
ZMAX = 12.0  # each axis spans its parameter's Delta chi^2 <= ZMAX interval, plus 10% on each side
G2 = 41  # points per map axis
G1 = {0: 61, 49: 61}  # points of the 1D profiles (41 at the other angles)
ENDS = (0, 49)  # the two ends' frames start from a coarse profile (TARGET), the others from the best fit outward
TARGET, G_COARSE = 40.0, 41


def residuals(pc, nu, om, b, data, zfix=None) -> tuple:
    """The weighted residuals at (p_c, nu, omega, b), the linear part (z, F's and G's coefficients) solved by least
    squares (zfix: z held, z ln n moved to the left side); and z. (None, None) where the cells' x are all equal."""
    n, p, y, s = data
    d = p - pc
    x = (d + b * d * d) * n ** (1 / nu)
    lo, hi = x.min(), x.max()
    if not hi > lo:
        return None, None
    T = C.chebvander(2 * (x - lo) / (hi - lo) - 1, max(K, L))
    A = np.hstack(([] if zfix is not None else [np.log(n)[:, None]]) + [T[:, :K + 1], n[:, None] ** (-om) * T[:, :L + 1]])
    yy = y - zfix * np.log(n) if zfix is not None else y
    c, *_ = np.linalg.lstsq(A / s[:, None], yy / s, rcond=None)
    return (yy - A @ c) / s, (zfix if zfix is not None else float(c[0]))


def chi2(pc, nu, om, b, data, zfix=None) -> tuple:
    """chi^2 at (p_c, nu, omega, b) and z; 1e12 outside the fit's bounds."""
    if not (NU[0] <= nu <= NU[1]) or not (OM[0] <= om <= OM[1] and abs(b) <= BB):
        return 1e12, None
    r, z = residuals(pc, nu, om, b, data, zfix)
    return (1e12, None) if r is None else (float(r @ r), z)


def profile(fixed: dict, free0: dict, data, zfix=None, starts=()) -> tuple:
    """chi^2 minimized over the free nonlinear parameters with `fixed` held (bounded least squares, SciPy's "trf", from
    free0 and each start; the lowest kept): (chi^2, the parameters, z)."""
    from scipy.optimize import least_squares
    free = [k for k in NAMES if k not in fixed]

    def full(v) -> dict:
        return {**fixed, **dict(zip(free, v))}

    def res(v):
        d = full(v)
        r = residuals(d["p_c"], d["nu"], d["omega"], d["b"], data, zfix)[0]
        return np.full(data[2].size, 1e6) if r is None else r

    lb, ub = np.array([LB[k] for k in free]), np.array([UB[k] for k in free])
    best = None
    for st in [free0, *starts]:
        x0 = np.clip(np.asarray([st[k] for k in free], float), lb + 1e-9, ub - 1e-9)
        r = least_squares(res, x0, bounds=(lb, ub), method="trf", x_scale="jac", xtol=1e-12, ftol=1e-12, gtol=1e-12,
                          max_nfev=3000)
        d = full(r.x)
        val = chi2(d["p_c"], d["nu"], d["omega"], d["b"], data, zfix)[0]
        if best is None or val < best[0]:
            best = (float(val), list(r.x))
    d = full(best[1])
    return best[0], d, chi2(d["p_c"], d["nu"], d["omega"], d["b"], data, zfix)[1]


def grid2(ax1, ax2, base, data, zaxis=False, sweeps=12) -> np.ndarray:
    """The profile on a 2D grid, in snake order, each point started from the previous point's solution and from the
    best fit; then relaxation sweeps: a point is refitted from each neighbor with a lower chi^2 and keeps the lower."""
    v1, v2 = ax1[1], ax2[1]
    out = np.full((len(v2), len(v1)), np.nan)
    sol = {}

    def fx(i2, i1):
        fixed = {ax1[0]: v1[i1]}
        if not zaxis:
            fixed[ax2[0]] = v2[i2]
        return fixed, (v2[i2] if zaxis else None)

    prev = dict(base)
    for i2 in range(len(v2)):
        for i1 in (range(len(v1)) if i2 % 2 == 0 else range(len(v1) - 1, -1, -1)):
            fixed, zfix = fx(i2, i1)
            c2, d, _ = profile(fixed, {k: prev[k] for k in prev if k not in fixed}, data, zfix=zfix,
                               starts=[{k: base[k] for k in base if k not in fixed}])
            out[i2, i1], sol[i2, i1] = c2, d
            prev = d
    for _ in range(sweeps):
        changed = 0
        for i2 in range(len(v2)):
            for i1 in range(len(v1)):
                fixed, zfix = fx(i2, i1)
                nb = [(i2 + a, i1 + b) for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))
                      if 0 <= i2 + a < len(v2) and 0 <= i1 + b < len(v1) and out[i2 + a, i1 + b] < out[i2, i1] - 1e-6]
                if not nb:
                    continue
                st = [{k: sol[q][k] for k in sol[q] if k not in fixed} for q in nb]
                c2, d, _ = profile(fixed, st[0], data, zfix=zfix, starts=st[1:])
                if c2 < out[i2, i1] - 1e-6:
                    out[i2, i1], sol[i2, i1] = c2, d
                    changed += 1
        if changed == 0:
            break
    return out


def profile_1d(k, v, base, data, x0) -> np.ndarray:
    """Delta chi^2 of parameter k's profile at the values v, each point started from the previous point's solution and
    from the best fit."""
    prof, prev = [], dict(base)
    for val in v:
        if k == "z":
            c2, d, _ = profile({}, prev, data, zfix=val, starts=[base])
        else:
            c2, d, _ = profile({k: val}, {kk: prev[kk] for kk in prev if kk != k}, data,
                               starts=[{kk: base[kk] for kk in base if kk != k}])
        prof.append(c2 - x0)
        prev = d
    return np.array(prof)


def frames(j, base, z0, x0, data) -> dict:
    """Each parameter's axis: its Delta chi^2 <= ZMAX interval, plus 10% on each side. At the ends (j = 0, 49) the
    interval is bracketed by a coarse profile (its own frame: steps growing by 1.6 until Delta chi^2 > TARGET, plus
    7.5%; 41 points), then bisected (14 steps); at the other angles by steps growing by 1.6 from the best fit until
    Delta chi^2 > ZMAX, then bisected (12 steps)."""

    def dchi(k, val):
        if k == "z":
            return profile({}, base, data, zfix=val)[0] - x0
        return profile({k: val}, {kk: base[kk] for kk in base if kk != k}, data)[0] - x0

    def step_out(k, ctr, sgn, step, level):
        """From ctr outward (sgn) by steps growing by 1.6 until Delta chi^2 > level: (the last value inside, the first
        beyond), or (the last inside, None) when the parameter's limit comes first."""
        inside = ctr
        while True:
            v = ctr * np.exp(sgn * step) if k == "omega" else ctr + sgn * step
            if not LIM[k][0] <= v <= LIM[k][1]:
                return inside, None
            if dchi(k, v) > level:
                return inside, v
            inside, step = v, step * 1.6

    def bisect(k, inside, beyond, steps):
        for _ in range(steps):
            mid = 0.5 * (inside + beyond)
            if dchi(k, mid) > ZMAX:
                beyond = mid
            else:
                inside = mid
        return 0.5 * (inside + beyond)

    R = {}
    for k in KEYS:
        ctr = z0 if k == "z" else base[k]
        limit = {-1: LIM[k][0], 1: LIM[k][1]}
        if j in ENDS:
            step0 = {"p_c": 1e-4 if j == 0 else 1e-3, "nu": 0.01, "omega": 0.03, "b": 0.1, "z": 0.005}[k]
            ends = []
            for sgn in (-1, 1):
                _, beyond = step_out(k, ctr, sgn, step0, TARGET)
                ends.append(limit[sgn] if beyond is None else beyond)
            lo, hi = ends
            if k == "omega":  # the coarse frame, geometric in omega
                g = (hi / lo) ** 0.075
                xs = np.geomspace(max(OM[0], lo / g), min(OM[1], hi * g), G_COARSE)
            else:
                m = 0.075 * (hi - lo)
                xs = np.linspace(max(LIM[k][0], lo - m), min(LIM[k][1], hi + m), G_COARSE)
            ds = profile_1d(k, xs, base, data, x0)
            ends = []
            for side in (-1, 1):  # the first coarse point beyond ZMAX on each side, then bisection
                idx = np.where(xs < ctr)[0][::-1] if side < 0 else np.where(xs > ctr)[0]
                out = next((i for i in idx if ds[i] > ZMAX), None)
                if out is None:
                    ends.append(xs[idx[-1]] if len(idx) else ctr)
                else:
                    ends.append(bisect(k, ctr, xs[out], 14))
            lo, hi = ends
            pad = 0.1 * (hi - lo)
            R[k] = (lo - pad, hi + pad)
        else:
            step0 = {"p_c": 1e-3, "nu": 0.01, "omega": 0.03, "b": 0.05, "z": 0.003}[k]
            ends = []
            for sgn in (-1, 1):
                inside, beyond = step_out(k, ctr, sgn, step0, ZMAX)
                ends.append(limit[sgn] if beyond is None else bisect(k, inside, beyond, 12))
            lo, hi = sorted(ends)
            pad = 0.1 * (hi - lo)
            R[k] = (max(LIM[k][0], lo - pad), min(LIM[k][1], hi + pad))
    return R


def interval(x, d) -> tuple:
    """The ends of the Delta chi^2 <= 1 interval of a 1D profile (linear between points, each side of its lowest)."""
    i0 = int(np.argmin(d))
    return np.interp(1.0, d[:i0 + 1][::-1], x[:i0 + 1][::-1]), np.interp(1.0, d[i0:], x[i0:])


def angle(fss_out: Path, out: Path, j: int) -> None:
    """The maps of the ten pairs and the scales of angle j."""
    t0 = time.time()
    data = fit_data(load_cells(fss_out, 2000, j), 1024)
    base = {k: load_fits(fss_out, 1024)[j][k] for k in NAMES}
    x0, z0 = chi2(*[base[k] for k in NAMES], data)
    R = frames(j, base, z0, x0, data)
    ax = {k: np.linspace(*R[k], G2) for k in R}
    maps = {}
    for k1, k2 in itertools.combinations(KEYS, 2):
        maps[k1, k2] = grid2((k1, ax[k1]), (k2, ax[k2]), base, data, zaxis=(k2 == "z")) - x0
        print(f"  j = {j}: map {k1}-{k2} ({time.time() - t0:.0f} s)", flush=True)
    best, s, scales = dict(base, z=z0), {}, []
    for k in KEYS:
        v = np.linspace(*R[k], G1.get(j, 41))
        lo, hi = interval(v, profile_1d(k, v, base, data, x0))
        s[k] = 0.5 * (hi - lo)
        r0, r1 = (best[k] - v.min()) / s[k], (v.max() - best[k]) / s[k]
        scales.append([k, num(best[k]), num(s[k]), num(lo), num(hi), num(v.min()), num(v.max()), num(r0), num(r1)])
    rows = []
    for (kx, ky), d in maps.items():
        u = (ax[kx] - best[kx]) / s[kx]
        w = (ax[ky] - best[ky]) / s[ky]
        rows += [[kx, ky, num(u[k]), num(w[i]), num(d[i, k])] for i in range(len(w)) for k in range(len(u))]
    write(out / f"j{j:02d}" / f"figS9_j{j:02d}.csv", ["kx", "ky", "u", "v", "dchi2"], rows)
    write(out / f"j{j:02d}" / f"figS9_j{j:02d}_scales.csv",
          ["param", "best", "s", "lo", "hi", "grid_min", "grid_max", "reach_lo", "reach_hi"], scales)
    print(f"  j = {j}: done in {time.time() - t0:.0f} s", flush=True)


def main() -> int:
    ap = parser("Fig. S9's plotted numbers from the fit.", HERE, data=False)
    ap.add_argument("--fss", default=str(HERE.parent / "fss" / "out"), help="the output of ../fss/fss.py")
    ap.add_argument("--angles", nargs="+", type=int, default=ANGLES, choices=ANGLES)
    args = parse(ap)
    for j in args.angles:
        angle(Path(args.fss), args.out, j)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
