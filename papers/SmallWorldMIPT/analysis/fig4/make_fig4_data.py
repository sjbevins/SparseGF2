"""Fig. 4's plotted numbers: every data CSV of figures/fig4, written to analysis/fig4/out/.

    python make_fig4_data.py [--fss DIR] [--data DIR] [--dataset theta50=DIR] [--out DIR] [--panels a b c d]

(a), (b): the fit with n_max = 1024 and its 2000 refits at each angle, and the error budget of the ends (../fss/out,
made by `python ../fss/fss.py all`); (c), (d): that fit at the ring (j = 0) and at beta = 1 (j = 49) with its cells; the
inset of (a): the graphs of theta50 (its graph cache). Definitions: README.md. About 4 minutes, nearly all the inset.
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"  # one BLAS thread: a threaded eigvalsh changes lambda_2's last digits (1e-13 at n = 256)

import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "fss"))
from cells import G, J, POOLED, load_cells, read_csv  # noqa: E402
from common import num, parse, parser, write  # noqa: E402
from model import K, NMAX_B, fit_data, load_fits, load_refits, resid, unpack  # noqa: E402

THETA = np.arange(J) * np.pi / 98  # the angles as the figure drew them
BETA = np.sin(THETA) ** 2
NMAX = 1024
# the ends' drawing: the beta = 0 and 1 colors, the series colors (marker edges in (b)), and where each end's label
# sits relative to its value (x, and the offset in y)
END_COLOR = {0: "#2079e0", 49: "#ef4f5a"}
EDGE = {"p_c": "#000000", "nu": "#762a83", "z": "#1b7837"}
SYMBOL = {"p_c": "p_c", "nu": "\\nu", "z": "z"}
LABEL_AT = {("p_c", 0): (np.pi / 2 - 0.09, 0.004), ("p_c", 49): (np.pi / 2 - 0.09, 0.009),
            ("nu", 0): (0.08, -0.045), ("nu", 49): (np.pi / 2 + 0.01, 0.2),
            ("z", 0): (0.09, 0.0), ("z", 49): (np.pi / 2 - 0.04, 0.10)}
ENDS_HEAD = ["quantity", "beta", "j", "theta", "value", "bar_lo", "bar_hi", "marker_face", "marker_edge", "dashed_line",
             "dashed_color", "label", "label_x", "label_y", "label_color", "label_value", "label_error", "fit_value",
             "stat", "syst", "total"]


def q1684(v) -> tuple[float, float]:
    """The 16th and 84th percentiles of the finite values (numpy.percentile, linear interpolation)."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return (float(np.percentile(v, 16)), float(np.percentile(v, 84))) if v.size else (math.nan, math.nan)


def bar(v, lo, hi) -> tuple:
    """The ends of an error bar from v down to lo and up to hi, as drawn (v - max(v - lo, 0), v + max(hi - v, 0))."""
    v, lo, hi = (np.asarray(a, float) for a in (v, lo, hi))
    return v + -np.clip(v - lo, 0, None), v + np.clip(hi - v, 0, None)


def angle_table(fss_out: Path) -> dict:
    """{quantity: (value, q16, q84), each (J,)} of p_c, nu, z: the data fit and the 16-84% range of its refits."""
    F, R = load_fits(fss_out, NMAX), load_refits(fss_out, NMAX)
    out = {}
    for k in ("p_c", "nu", "z"):
        q = np.array([q1684(R[k][j]) if j in R[k] else (math.nan, math.nan) for j in range(J)])
        out[k] = (np.array([F[j][k] if j in F else math.nan for j in range(J)]), q[:, 0], q[:, 1])
    return out


def ends_rows(T: dict, key: str, dashed: bool, budget: dict) -> list:
    """The ends (j = 0, 49): the marker (value and bar ends, colors), the dashed line ((a)), and the label: the value
    with its one error from the error budget (stat, syst, total, and the label's text)."""
    v, lo, hi = T[key]
    rows = []
    for j, bk in ((0, "0"), (J - 1, "1")):
        blo, bhi = bar([v[j]], [lo[j]], [hi[j]])
        e = budget[(key, j)]
        val, err = e["label"][:-1].split("(")  # value(error)
        lx, dy = LABEL_AT[(key, j)]
        rows.append([key, bk, j, num(THETA[j]), num(v[j]), num(blo[0]), num(bhi[0]), END_COLOR[j], EDGE[key]]
                    + ([num(v[j]), END_COLOR[j]] if dashed else ["", ""])
                    + [f"${SYMBOL[key]}={e['label']}$", num(lx), num(v[j] + dy) if dy else num(v[j]), END_COLOR[j], val,
                       num(float(f"{err}e-{len(val.split('.')[1])}")), num(v[j]), e["stat"], e["syst"], e["total"]])
    return rows


def panel_ab(fss_out: Path, out: Path, s: str) -> None:
    """(a) p_c, (b) nu and z at every angle fitted, with the 16-84% of the refits; and the ends with their labels."""
    T = angle_table(fss_out)
    angles = sorted(load_fits(fss_out, NMAX))
    budget = {(r["quantity"], int(r["j"])): r for r in read_csv(fss_out / "budget" / "budget.csv")}
    if s == "a":
        v, lo, hi = T["p_c"]
        write(out / "a" / "fig4a_pc.csv", ["j", "theta", "beta", "p_c", "p_c_q16", "p_c_q84"],
              [[j, num(THETA[j]), num(BETA[j]), num(v[j]), num(lo[j]), num(hi[j])] for j in angles])
        write(out / "a" / "fig4a_ends.csv", ENDS_HEAD, ends_rows(T, "p_c", True, budget))
    else:
        (nu, nlo, nhi), (z, zlo, zhi) = T["nu"], T["z"]
        write(out / "b" / "fig4b_exponents.csv", ["j", "theta", "beta", "nu", "nu_q16", "nu_q84", "z", "z_q16", "z_q84"],
              [[j, num(THETA[j]), num(BETA[j]), num(nu[j]), num(nlo[j]), num(nhi[j]), num(z[j]), num(zlo[j]),
                num(zhi[j])] for j in angles])
        write(out / "b" / "fig4b_ends.csv", ENDS_HEAD, ends_rows(T, "nu", False, budget) + ends_rows(T, "z", False, budget))


def tag(j: int) -> str:
    """The file tag of theta_j = j pi/98 in theta50's graph cache: b0, b1, or bt<a>-<b> for sin^2(t pi/2), t = j/49."""
    if j in (0, J - 1):
        return f"b{j // (J - 1)}"
    t = Fraction(j, J - 1)
    return f"bt{t.numerator}-{t.denominator}"


def lambda2(edges: np.ndarray, n: int) -> float:
    """The second-smallest eigenvalue of the graph Laplacian (dense, numpy.linalg.eigvalsh)."""
    a, b = edges[:, 0], edges[:, 1]
    A = np.zeros((n, n))
    np.add.at(A, (a, b), 1.0)
    np.add.at(A, (b, a), 1.0)
    Lap = np.diag((A > 0).sum(axis=1).astype(float)) - A  # the degree: the qubit's distinct neighbors
    return float(np.linalg.eigvalsh(Lap)[1])


def panel_a_inset(graphs: Path, out: Path) -> None:
    """lambda_2(theta_j) averaged over graphs 0..999 of theta50 (the circuits' own graphs), over the ring's
    4 - 2 cos(2 pi/n) - 2 cos(4 pi/n)."""
    rows = []
    for n in POOLED:
        t0 = time.time()
        ring = 4 - 2 * math.cos(2 * math.pi / n) - 2 * math.cos(4 * math.pi / n)
        for j in range(J):
            with np.load(graphs / f"n{n:04d}_{tag(j)}.npz") as z:
                ptr, edges = z["ptr"], z["edges"]
            lam = np.array([lambda2(edges[ptr[g]:ptr[g + 1]], n) for g in range(G)])
            theta = math.pi * float(Fraction(j, 49)) / 2  # the graph statistics' angle (to rounding, THETA)
            rows.append([n, j, num(theta), num(math.sin(theta) ** 2), num(float(lam.mean()) / ring), G])
        print(f"  (a) inset, n = {n}: {time.time() - t0:.0f} s", flush=True)
    write(out / "a" / "fig4a_inset.csv", ["n", "j", "theta", "beta", "gain", "graphs"], rows)


def collapse(fss_out: Path, j: int) -> dict:
    """The fit of theta_j at its parameters (fits.csv) with its linear part solved again: x = (d + b d^2) n^u,
    Y = y - z ln n - n^-omega G(x), G0 = G(0)."""
    c = load_cells(fss_out, NMAX_B[NMAX], j)
    n, p, y, s = fit_data(c, NMAX)
    F = load_fits(fss_out, NMAX)[j]
    th = np.array([F["pc_t"], F["u_t"], F["lw_t"], F["b_t"]])
    _, coef = resid(th, (n, p, y, s))
    pc, u, om, bq = unpack(th)
    d = p - pc
    x = (d + bq * d * d) * n ** u
    lo, hi = float(x.min()), float(x.max())
    z, Gc = float(coef[0]), coef[K + 2:]
    Y = y - z * np.log(n) - n ** (-om) * np.polynomial.chebyshev.chebval(2 * (x - lo) / (hi - lo) - 1, Gc)
    keep = (c["n"] <= NMAX) & np.isfinite(c["y"])
    return {"n": n, "p": p, "y": y, "s": s, "x": x, "Y": Y, "ylo": c["y_q16"][keep], "yhi": c["y_q84"][keep],
            "top": c["is_topup"][keep], "p_c": pc, "nu": 1 / u, "z": z, "omega": om, "b": bq,
            "G0": float(np.polynomial.chebyshev.chebval(2 * (0 - lo) / (hi - lo) - 1, Gc)), "chi2": F["chi2"],
            "dof": F["dof"]}


def panel_cd(fss_out: Path, out: Path, s: str) -> None:
    """(c) the ring's collapse, (d) beta = 1's: every cell's x and e^Y with its bar, each size's line, and the fit."""
    j, bk = (0, "0") if s == "c" else (J - 1, "1")
    C = collapse(fss_out, j)
    n = C["n"]
    pts, ins = [], []
    for nn in sorted(set(n.astype(int))):
        idx = np.flatnonzero(n == nn)
        ev = np.exp(C["Y"][idx])
        lo, hi = bar(ev, np.exp(C["Y"][idx] - (C["y"][idx] - C["ylo"][idx])),
                     np.exp(C["Y"][idx] + (C["yhi"][idx] - C["y"][idx])))
        pts += [[nn, num(C["p"][q]), num(C["x"][q]), num(ev[k]), num(lo[k]), num(hi[k]), num(C["y"][q]),
                 num(C["ylo"][q]), num(C["yhi"][q]), num(C["s"][q]), int(C["top"][q])] for k, q in enumerate(idx)]
        ins += [[nn, num(C["p"][idx][k]), num(np.exp(C["Y"][idx][k]))] for k in np.argsort(C["p"][idx])]
    write(out / s / f"fig4{s}_points.csv", ["n", "p", "x", "y", "bar_lo", "bar_hi", "ln_med_tau1", "ln_med_q16",
                                            "ln_med_q84", "sigma", "top_up"], pts)
    write(out / s / f"fig4{s}_inset.csv", ["n", "p", "y"], ins)
    write(out / s / f"fig4{s}_fit.csv", ["beta", "j", "theta", "p_c", "nu", "z", "omega", "b", "G0", "chi2", "dof",
                                        "chi2_per_dof", "cells", "inset_p_c_line"],
          [[bk, j, num(THETA[j]), num(C["p_c"]), num(C["nu"]), num(C["z"]), num(C["omega"]), num(C["b"]), num(C["G0"]),
            num(C["chi2"]), C["dof"], num(C["chi2"] / C["dof"]), len(n), num(C["p_c"])]])


def main() -> int:
    ap = parser("Fig. 4's plotted numbers from the fit and the graphs of theta50.", HERE)
    ap.add_argument("--fss", default=str(HERE.parent / "fss" / "out"), help="the output of ../fss/fss.py")
    ap.add_argument("--panels", nargs="+", default=list("abcd"), choices=list("abcd"))
    args = parse(ap)
    fss_out = Path(args.fss)
    for s in args.panels:
        t = time.time()
        if s in "ab":
            panel_ab(fss_out, args.out, s)
            if s == "a":
                panel_a_inset(args.data["theta50"] / "graphs", args.out)
        else:
            panel_cd(fss_out, args.out, s)
        print(f"({s}) written to {args.out} in {time.time() - t:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
