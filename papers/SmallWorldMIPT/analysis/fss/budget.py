"""The error budget of the ends (step "budget"): the one error the Letter quotes for p_c, nu, and z at the ring (j = 0)
and at beta = 1 (j = 49), stat and syst in quadrature. Definitions: README.md.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

from cells import angle_cells, load_cells, read_csv
from common import num, load_config, write
from model import K, KEYS, L, box_around, fit, fit_data, load_fits, load_refits, start_center, starts_around

HERE = Path(__file__).resolve().parent
VARIANTS = {  # one analysis choice changed at a time: (degrees k, l of F and G; how the cells change)
    "base": (K, L, None), "L": (K, 1, None), "K10": (10, L, None), "K12": (12, L, None), "K14": (14, L, None),
    "nmin96": (K, L, "nmin96"), "winhi": (K, L, "winhi"), "winabs": (K, L, "winabs"), "own": (K, L, None)}
SOURCES = {"correction shape L": ["L"], "degree K (10, 12, 14)": ["K10", "K12", "K14"], "n_min (drop 64)": ["nmin96"],
           "rate window (winhi, winabs)": ["winhi", "winabs"]}
EXTERNAL = ["cells (own graphs)", "n_max (512 vs 1024)"]
DIGITS = {("p_c", 0): 4, ("p_c", 49): 3, ("nu", 0): 2, ("nu", 49): 1, ("z", 0): 2, ("z", 49): 2}  # the Letter's decimals
FIT_COLS = ("p_c", "nu", "z", "omega", "b", "chi2")


def grid_starts(pc, nu) -> list:
    """81 starts around (p_c, nu): p_c + (-0.004, 0, 0.004) x nu (0.9, 1, 1.1) x omega (0.4, 0.9, 1.8) x b (0, -3, 3)."""
    out = []
    for dpc in (-0.004, 0.0, 0.004):
        for nn in (nu * 0.9, nu, nu * 1.1):
            for om in (0.4, 0.9, 1.8):
                for b in (0.0, -3.0, 3.0):
                    out.append({"pc": pc + dpc, "u": 1 / nn, "lw": math.log(om), "b": b})
    return out


def at_bound(f: dict, box: tuple) -> list:
    """The bounds of the search a fit ends at (a degenerate fit, not a converged alternative)."""
    hits = ["p_c box"] if abs(f["p_c"] - box[0]) < 1e-6 or abs(f["p_c"] - box[1]) < 1e-6 else []
    om, u, b = f["omega"], 1 / f["nu"], f["b"]
    if abs(om - 0.1) < 1e-6 or abs(om - 6.0) < 1e-6:
        hits.append(f"omega = {om:g}")
    if abs(u - 0.2) < 1e-6 or abs(u - 1.5) < 1e-6:
        hits.append(f"nu = {1 / u:g}")
    if abs(abs(b) - 60.0) < 1e-6:
        hits.append(f"b = {b:g}")
    return hits


def label(v: float, e: float, d: int) -> str:
    """value(error) with d decimals, the error rounded to the last digit (at least 1)."""
    return f"{v:.{d}f}({max(1, int(math.floor(e / 10 ** -d + 0.5)))})"


def variant_fits(out: Path, j: int) -> tuple[dict, dict]:
    """The protocol fit of theta_j at n <= 1024 on the B = 200 cells, and each variant's fit from it."""
    cfg50 = load_config("theta50")
    D = fit_data(load_cells(out, 200, j), 1024)
    D_own = fit_data(angle_cells(out, cfg50, j, 200, own=True), 1024)
    # the protocol fit: from the n <= 512 fit's parameters, the same with p_c + 0.0005 and with ln omega + 0.5, and the
    # 81 starts around its (p_c, nu)
    sc = start_center(j)
    th0 = {"pc": sc["p_c"], "u": sc["u_t"], "lw": sc["lw_t"], "b": sc["b"]}
    prot = fit(D, [th0, {**th0, "pc": th0["pc"] + 0.0005}, {**th0, "lw": th0["lw"] + 0.5}]
               + grid_starts(sc["p_c"], sc["nu"]), box_around(sc["p_c"]))
    th = prot["theta"]
    starts = [dict(zip(KEYS, th))] + starts_around(prot["p_c"], prot["nu"], prot["omega"], th[3])
    box = box_around(prot["p_c"])
    V = {}
    for v, (k, l, cut) in VARIANTS.items():
        n, p, y, s = D_own if v == "own" else D
        if cut == "nmin96":
            keep = n >= 96
        elif cut in ("winhi", "winabs"):
            d = p - prot["p_c"]
            x = (d + th[3] * d * d) * n ** (1 / prot["nu"])  # x at the protocol fit
            keep = x <= np.quantile(x, 0.80) if cut == "winhi" else np.abs(x) <= 0.75 * np.abs(x).max()
        else:
            keep = np.ones(len(y), bool)
        V[v] = fit((n[keep], p[keep], y[keep], s[keep]), starts, box, k, l)
        V[v]["bound"] = at_bound(V[v], box)
    return prot, V


def budget(out: Path, angles=(0, 49)) -> None:
    """The one error of each end value: stat (sd of the 2000 refits, times the calibration factor of calibration.csv
    for p_c and nu) and syst in quadrature -> out/budget/budget.csv, variants.csv"""
    cal = {(r["quantity"], int(r["j"])): float(r["factor"]) for r in read_csv(HERE / "calibration.csv")}
    F1024, F512, R = load_fits(out, 1024), load_fits(out, 512), load_refits(out, 1024)
    rows, vrows = [], []
    for j in angles:
        t0 = time.time()
        prot, V = variant_fits(out, j)
        vrows.append([j, "protocol"] + [num(prot[q]) for q in FIT_COLS] + [prot["dof"], prot["cells"], "", ""])
        vrows += [[j, v] + [num(f[q]) for q in FIT_COLS] + [f["dof"], f["cells"], int("p_c box" in f["bound"]),
                                                             "; ".join(f["bound"])] for v, f in V.items()]
        for q in ("p_c", "nu", "z"):
            sd = float(np.std(R[q][j][np.isfinite(R[q][j])], ddof=1))
            factor = cal[(q, j)] if q != "z" else 1.0
            stat, value = sd * factor, F1024[j][q]
            res = {}
            for skip in (True, False):  # leave out the variant fits that end at a bound (True), or keep them
                parts = {}
                for src, vs in SOURCES.items():
                    shifts = [abs(V[v][q] - V["base"][q]) for v in vs if not (skip and V[v]["bound"])]
                    parts[src] = float(max(shifts)) if shifts else 0.0
                parts["cells (own graphs)"] = float(round(abs(V["own"][q] - prot[q]), 5))
                parts["n_max (512 vs 1024)"] = float(round(abs(F512[j][q] - prot[q]), 5))
                # Python floats: sum() adds them with compensated summation (Python >= 3.12), as the Letter's budget
                # did; numpy scalars would be added plainly and can differ in the last digit
                syst = math.sqrt(sum(x * x for x in parts.values()))
                total = math.hypot(stat, syst)
                res[skip] = (syst, total, label(value, total, DIGITS[(q, j)]), parts)
            rows.append([q, j, num(value), num(sd), num(factor), num(stat), num(res[True][0]), num(res[True][1]),
                         res[True][2], num(res[False][0]), num(res[False][1]), res[False][2]]
                        + [num(x) for x in res[True][3].values()])
        print(f"  budget j = {j}: {time.time() - t0:.0f} s; " + ", ".join(
            f"{v} at {'/'.join(f['bound'])}" for v, f in V.items() if f["bound"]), flush=True)
    write(out / "budget" / "budget.csv", ["quantity", "j", "value", "sd", "factor", "stat", "syst", "total", "label",
                                          "syst_all", "total_all", "label_all"] + list(SOURCES) + EXTERNAL, rows)
    write(out / "budget" / "variants.csv",
          ["j", "variant", *FIT_COLS, "dof", "cells", "at_box", "at_bound"], vrows)
