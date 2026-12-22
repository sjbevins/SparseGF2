"""Fig. S8's plotted numbers: every CSV of figures/figS8, written to analysis/figS8/out/.

    python make_figS8_data.py [--fss DIR] [--out DIR] [--angles 0 49]

The final fit (Eq. (S32), n = 64-1024) at j = 0, 10, 13, 18, 23, 30, 49: the cells, the fitted curves, and the
parameters, from ../fss/out (the B = 2000 cells, the n_max = 1024 data fits and their 2000 refits). A few seconds.
Definitions: README.md.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "fss"))
from cells import load_cells  # noqa: E402
from common import num, parse, parser, write  # noqa: E402
from model import K, L, load_fits, load_refits  # noqa: E402

ANGLES = [0, 10, 13, 18, 23, 30, 49]
SIZES = [64, 96, 128, 160, 192, 224, 256, 512, 1024]
cheb = np.polynomial.chebyshev.chebval


def parts(f: dict, n, p) -> tuple:
    """x, F(x), G(x), and the model yhat of the fit f at sizes n and rates p: x = (d + b d^2) n^(1/nu), d = p - p_c;
    F and G Chebyshev series in 2 (x - x_min)/(x_max - x_min) - 1."""
    d = p - f["p_c"]
    x = (d + f["b"] * d * d) * n ** (1 / f["nu"])
    v = 2 * (x - f["x_min"]) / (f["x_max"] - f["x_min"]) - 1
    F, G = cheb(v, f["f"]), cheb(v, f["g"])
    return x, F, G, f["z"] * np.log(n) + F + n ** (-f["omega"]) * G


def angle(fss_out: Path, out: Path, j: int, fits: dict, refits: dict) -> None:
    """The three CSVs of angle j."""
    c = load_cells(fss_out, 2000, j)
    keep = (c["n"] <= 1024) & np.isfinite(c["y"])  # the cells of the fit, n = 64-1024
    n, p, y, s, top = c["n"][keep], c["p"][keep], c["y"][keep], c["s"][keep], c["is_topup"][keep]
    r = fits[j]
    f = {k: r[k] for k in ("p_c", "nu", "z", "omega", "b", "chi2")}
    f["f"] = [r[f"f{i}"] for i in range(K + 1)]
    f["g"] = [r[f"g{i}"] for i in range(L + 1)]
    d = p - f["p_c"]
    xf = (d + f["b"] * d * d) * n ** (1 / f["nu"])  # the cells' x (with 1/nu), whose extremes map F and G onto [-1, 1]
    f["x_min"], f["x_max"] = float(xf.min()), float(xf.max())
    x, Fx, G, yh = parts(f, n, p)
    Y = y - f["z"] * np.log(n) - n ** (-f["omega"]) * G
    e, E = np.exp(y), np.exp(Y)
    cols = [p, y, s, yh, x, e, e * (1 - np.exp(-s)), e * (np.exp(s) - 1), E, E * (1 - np.exp(-s)), E * (np.exp(s) - 1)]
    cells = [[str(int(n[i])), *(num(a[i]) for a in cols[:3]), str(int(top[i])), *(num(a[i]) for a in cols[3:])]
             for i in range(len(n))]
    curves = []
    for N in SIZES:
        pp = np.linspace(p[n == N].min(), p[n == N].max(), 80)
        curves += [[str(N), num(a), num(b)] for a, b in zip(pp, np.exp(parts(f, np.full_like(pp, N), pp)[3]))]
    lo, hi = np.nanpercentile(refits["p_c"][j], [16, 84])
    v0 = 2 * (0 - f["x_min"]) / (f["x_max"] - f["x_min"]) - 1
    th = j * math.pi / 98
    fit = ([str(j), num(th), num(math.sin(th) ** 2), num(f["p_c"]), num(lo), num(hi)]
           + [num(f[k]) for k in ("nu", "z", "omega", "b", "chi2")]
           + [str(r["dof"]), str(r["cells"]), str(K), str(L), num(f["x_min"]), num(f["x_max"])]
           + [num(v) for v in f["f"] + f["g"]] + [num(float(np.exp(cheb(v0, f["f"]))))])
    folder = out / f"j{j:02d}"
    write(folder / f"figS8_j{j:02d}.csv", ["n", "p", "y", "sigma", "is_topup", "y_fit", "x", "med_tau1", "err_lo",
                                           "err_hi", "collapse", "collapse_lo", "collapse_hi"], cells)
    write(folder / f"figS8_j{j:02d}_curves.csv", ["n", "p", "med_tau1_fit"], curves)
    write(folder / f"figS8_j{j:02d}_fit.csv", ["j", "theta", "beta", "p_c", "p_c_q16", "p_c_q84", "nu", "z", "omega",
                                               "b", "chi2", "dof", "cells", "K", "K_G", "x_min", "x_max"]
          + [f"f{i}" for i in range(K + 1)] + [f"g{i}" for i in range(L + 1)] + ["exp_F0"], [fit])
    print(f"  j = {j}: {len(n)} cells, p_c {f['p_c']:.5f} [{lo:.5f}, {hi:.5f}]")


def main() -> int:
    ap = parser("Fig. S8's plotted numbers from the fit.", HERE, data=False)
    ap.add_argument("--fss", default=str(HERE.parent / "fss" / "out"), help="the output of ../fss/fss.py")
    ap.add_argument("--angles", nargs="+", type=int, default=ANGLES, choices=ANGLES)
    args = parse(ap)
    fss_out = Path(args.fss)
    fits, refits = load_fits(fss_out, 1024), load_refits(fss_out, 1024)
    for j in args.angles:
        angle(fss_out, args.out, j, fits, refits)
    print(f"written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
