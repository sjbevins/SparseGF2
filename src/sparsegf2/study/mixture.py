"""Mixture designs: anchors plus fixed-m strata, so that any beta is an exact reweighting of the strata.

A graph drawn at beta has m ~ Bin(2n, beta) rewiring attempts and, given m, is a draw from Q_{n,m}:
P_{n,beta} = sum_m Bin(m; 2n, beta) Q_{n,m}. A design for size n (protocol section 3, the bank's):

    allocation N_j    per anchor beta_j: given (a table per size), or the near-minimax allocation, the fewest graphs
                      whose structural effective sample size reaches ess_target at every beta of a uniform theta
                      scan ("ess_target")
    quotas q_m        ceil(sum_j N_j Bin(m; 2n, beta_j)), m = 0..2n, exact
    anchor graphs     A_j graphs drawn from P_{n,beta_j}: given (a CSV or a table), or ceil(share N_j)
    fixed-m graphs    the top-up max(0, q_m - d_m), d_m the anchor graphs with m attempts, drawn from Q_{n,m}
    ESS_struct(beta)  1 / sum_m Bin(m; 2n, beta)^2 / r_m, r_m = max(q_m, d_m) the graphs with m attempts

Rates: in the coverage form (bankrules.RatePlan, the bank's rule) a fixed-m stratum runs the union of the windows of
every target beta whose coverage set A_n(beta) holds m, and an anchor stratum the union over its graphs' m; with a
plain rate set every stratum runs the same rates.
"""

from __future__ import annotations

import csv
import math
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np

from sparsegf2.study import bankrules
from sparsegf2.study import points as points_mod

DIGITS = 60  # decimal digits of the binomial weights of irrational (theta-grid) anchors
AMBIGUOUS = Decimal(
    "1e-40"
)  # a quota sum this close to an integer cannot be ceiled safely at DIGITS digits


# ---------------------------------------------------------------------------
# the allocation N_j
# ---------------------------------------------------------------------------


def pmf_rows(n: int, betas) -> np.ndarray:
    """Bin(m; 2n, beta) for m = 0..2n at each beta (rows), float64 (bankrules.binomial_pmf_rows)."""
    return bankrules.binomial_pmf_rows(n, [float(b) for b in betas])


def check_betas(points: int) -> np.ndarray:
    """The ESS check scan: `points` betas uniform in theta = arcsin(sqrt(beta)) on [0, pi/2], ends exact."""
    b = np.sin(np.linspace(0.0, math.pi / 2, points)) ** 2
    b[0], b[-1] = 0.0, 1.0
    return b


def structural_ess(P: np.ndarray, records: np.ndarray) -> np.ndarray:
    """ESS_struct at each row of P (Bin weights over m): 1 / sum_m P_m^2 / r_m (inf terms where r_m = 0 and P_m > 0
    give ESS 0)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(P > 0, P**2 / records, 0.0)
    return 1.0 / terms.sum(axis=1)


def optimize_allocation(
    n: int, anchors, ess_target: float, check_points: int, gap: float = 1e-4
) -> dict:
    """The fewest graphs reaching ess_target everywhere: minimize sum_j N_j subject to ESS_struct(beta_k) >= ess_target
    at every beta_k of the check scan, with the expected records q(N) = sum_j N_j Bin(.; 2n, beta_j). Each constraint
    sum_m Bin(m; 2n, beta_k)^2 / q_m(N) <= 1 / ess_target is convex in N, so a barrier method (Newton steps on
    t sum_j N_j - sum_k log(slack_k) - sum_j log N_j, t raised until the duality gap is below gap * sum_j N_j) finds the
    optimum. Then N_j = ceil of the optimum: ESS only grows with N, so the target still holds.

    The optimum is flat (many allocations come within a fraction of a percent of the fewest graphs), so the N_j need
    not look like any particular pattern; plan stores them and they are authoritative afterwards."""
    B = pmf_rows(n, anchors)  # J x M
    P2 = pmf_rows(n, check_betas(check_points)) ** 2  # K x M
    J, K, E = B.shape[0], P2.shape[0], float(ess_target)
    N = np.ones(J)
    N *= 1.5 * E * (P2 @ (1 / (N @ B))).max()  # strictly feasible
    t = J / N.sum()
    for _ in range(80):
        for _ in range(100):
            q = N @ B
            s = 1 / E - P2 @ (1 / q)
            G = -(P2 / q**2) @ B.T / s[:, None]  # grad f_k / slack_k
            g = t + G.sum(axis=0) - 1 / N
            H = 2 * (B * (P2 / (s[:, None] * q**3)).sum(axis=0)) @ B.T + G.T @ G + np.diag(1 / N**2)
            step = -np.linalg.solve(H, g)
            dec = -g @ step
            if dec < 1e-10:
                break
            phi = t * N.sum() - np.log(s).sum() - np.log(N).sum()
            a = 1.0
            while a > 1e-14:
                M = N + a * step
                if (M > 0).all():
                    sm = 1 / E - P2 @ (1 / (M @ B))
                    if (sm > 0).all() and t * M.sum() - np.log(sm).sum() - np.log(
                        M
                    ).sum() <= phi - 0.25 * a * dec:
                        break
                a *= 0.5
            N = M
        if (K + J) / t < gap * N.sum():
            break
        t *= 8
    return {"N": [int(math.ceil(x - 1e-9)) for x in N], "continuous_total": float(N.sum())}


# ---------------------------------------------------------------------------
# quotas, exactly
# ---------------------------------------------------------------------------


def _weights_exact(n: int, point) -> list:
    """Bin(m; 2n, beta), m = 0..2n: Fractions for a rational beta, DIGITS-digit Decimals for a theta point."""
    M = 2 * n
    if point.kind == "rational":
        return [bankrules.binom_pmf_exact(M, m, point.value) for m in range(M + 1)]
    with localcontext() as ctx:
        ctx.prec = DIGITS + 10
        b = points_mod.beta_of_t(point.value, DIGITS + 10)
        return [Decimal(math.comb(M, m)) * b**m * (1 - b) ** (M - m) for m in range(M + 1)]


def quotas(n: int, anchors: list, N: list[int]) -> list[int]:
    """q_m = ceil(sum_j N_j Bin(m; 2n, beta_j)), m = 0..2n: exact when every anchor is rational; with theta points
    at DIGITS digits, refusing a sum within AMBIGUOUS of an integer."""
    rows = [_weights_exact(n, pt) for pt in anchors]
    out = []
    exact = all(pt.kind == "rational" for pt in anchors)
    for m in range(2 * n + 1):
        if exact:
            sf = sum((Fraction(Nj) * r[m] for Nj, r in zip(N, rows, strict=False)), Fraction(0))
            out.append(-(-sf.numerator // sf.denominator))
            continue
        with localcontext() as ctx:
            ctx.prec = DIGITS + 10
            s = sum(
                Decimal(Nj) * Decimal(r[m].numerator) / Decimal(r[m].denominator)
                if isinstance(r[m], Fraction)
                else Decimal(Nj) * r[m]
                for Nj, r in zip(N, rows, strict=False)
            ) + Decimal(0)
            c = int(s.to_integral_value(rounding="ROUND_CEILING"))
            if abs(s - s.to_integral_value()) < AMBIGUOUS:
                raise ValueError(
                    f"n={n}, m={m}: the quota sum {s} is too close to an integer to ceil at {DIGITS} "
                    "digits"
                )
            out.append(c)
    return out


# ---------------------------------------------------------------------------
# anchor graph counts
# ---------------------------------------------------------------------------


def anchor_counts_from_csv(path, n: int, anchors: list) -> list[int]:
    """The bank's beta_anchor_plan.csv form: columns j, beta, n<size> ...; an anchor's row is the one with its
    beta (exact for a rational anchor; the nearest within 1e-12 for a theta point)."""
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    col = f"n{n}"
    if not rows or col not in rows[0] or "beta" not in rows[0]:
        raise ValueError(f"{path}: needs the columns beta and {col}")
    out = []
    for pt in anchors:
        if pt.kind == "rational":
            hit = [r for r in rows if Fraction(r["beta"]) == pt.value]
        else:
            hit = [r for r in rows if abs(float(Fraction(r["beta"])) - pt.float) < 1e-12]
        if len(hit) != 1:
            raise ValueError(f"{path}: no single row for {pt.key_label}")
        out.append(int(hit[0][col]))
    return out


# ---------------------------------------------------------------------------
# rates of the strata
# ---------------------------------------------------------------------------


class _Ms:
    """What RatePlan.rates reads of a bank: the attempt counts m of a stratum's graphs."""

    def __init__(self, ms: dict):
        self.ms = ms

    def stratum_ms(self, n: int, stratum: str) -> list[int]:
        return self.ms[(n, stratum)]


def rate_plan(cfg: dict, path_of) -> bankrules.RatePlan:
    """The bank's RatePlan from the config's coverage form (rates.coverage) and coverage tolerance."""
    cov = cfg["rates"]["coverage"]
    windows = {
        "half_width": cov["half_width"],
        "step": cov["step"],
        "total_mass_tolerance": float(cfg["sampling"]["coverage_tolerance"]),
        "fss_betas": cov["fss_betas"],
        "beta_range": tuple(cov["beta_range"]),
        "common_rates": cov["common_rates"],
        "sizes": list(cfg["sizes"]),
        "targets": cov.get("targets", {}),
        "table": cov.get("table", {}),
        "explicit": cov.get("explicit", {}),
        "crossover_csv": None,
        "crossover_sha256": None,
        "bands": None,
    }
    if cov.get("crossover"):
        windows["crossover_csv"] = str(path_of(cov["crossover"]["csv"]))
        windows["crossover_sha256"] = cov["crossover"].get("sha256")
    if cov.get("bands"):
        b = cov["bands"]
        windows["bands"] = {
            "edges_csv": str(path_of(b["edges"])),
            "edges_sha256": b.get("sha256"),
            "margin": b.get("margin", "0"),
            "t_min": b.get("t_min", ""),
        }
    return bankrules.RatePlan(windows, None)


def stratum_rates(rp: bankrules.RatePlan, n: int, name: str, ms: list[int]) -> list[str]:
    """A stratum's rates as decimal strings: RatePlan.rates of a stratum whose graphs have the attempt counts ms."""
    return [bankrules.p_token(p) for p in rp.rates(_Ms({(n, name): ms}), n, name)]


# ---------------------------------------------------------------------------
# the design of one size
# ---------------------------------------------------------------------------


def design_size(
    cfg: dict, n: int, anchors: list, anchor_ms, path_of, stored: dict | None = None
) -> dict:
    """The mixture design at size n (module docstring). anchor_ms(point, count) gives the attempt counts of an
    anchor's first `count` graphs (drawn and cached). `stored`: this size's design from an earlier plan with the same
    inputs, whose allocation and quotas are reused (authoritative)."""
    smp = cfg["sampling"]
    J = len(anchors)
    if stored is not None:
        N, q, how = stored["allocation"], stored["quotas"], stored["allocation_from"]
    else:
        alloc = smp["allocation"]
        if "table" in alloc:
            N, how = list(alloc["table"][str(n)]), "table"
            if len(N) != J:
                raise ValueError(
                    f'sampling.allocation.table["{n}"]: {len(N)} counts for {J} anchors'
                )
        else:
            N, how = (
                optimize_allocation(
                    n, [pt.float for pt in anchors], alloc["ess_target"], smp["ess_check_points"]
                )["N"],
                f"ess_target {alloc['ess_target']}",
            )
        q = quotas(n, anchors, N)
    ag = smp["anchor_graphs"]
    if "csv" in ag:
        A = anchor_counts_from_csv(path_of(ag["csv"]), n, anchors)
    elif "table" in ag:
        A = list(ag["table"][str(n)])
        if len(A) != J:
            raise ValueError(
                f'sampling.anchor_graphs.table["{n}"]: {len(A)} counts for {J} anchors'
            )
    else:
        A = [int(math.ceil(float(Fraction(str(ag["share"]))) * Nj - 1e-9)) for Nj in N]
    ms: list[list[int]] = [anchor_ms(pt, a) if a else [] for pt, a in zip(anchors, A, strict=False)]
    d = np.zeros(2 * n + 1, np.int64)
    for row in ms:
        np.add.at(d, np.asarray(row, np.int64), 1)
    F = [max(0, int(q[m]) - int(d[m])) for m in range(2 * n + 1)]
    records = d + np.array(F)
    P = pmf_rows(n, check_betas(smp["ess_check_points"]))
    ess = structural_ess(P, records.astype(float))
    k = int(np.argmin(ess))
    return {
        "allocation": N,
        "allocation_from": how,
        "quotas": [int(x) for x in q],
        "anchor_graphs": A,
        "anchor_ms": ms,
        "anchor_records": [int(x) for x in d],
        "fixed_m_graphs": F,
        "graphs": int(records.sum()),
        "ess_min": float(ess[k]),
        "ess_min_at_beta": float(check_betas(smp["ess_check_points"])[k]),
    }
