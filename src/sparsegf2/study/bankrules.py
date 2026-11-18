"""The bank's planning rules, copied verbatim (2026-10-22) so this study folder stands alone: the exact binomial
weight, the total-mass coverage sets A_n(beta) and the rate rule of the strata (RatePlan).

Sources (studies/2026-10-20-ws-bank): bank_schema.binom_pmf_exact; analysis.DEFAULT_TOTAL_MASS_TOLERANCE,
EXACT_MARGIN, binomial_weights, _fraction, _limit, binomial_pmf_rows, _coverage_exact, coverage_masks, coverage_set,
_near_cut, omitted_mass; runner.p_token, DEFAULT_FSS_BETAS, TARGET_MESH_INTERVALS, RatePlan. Each definition below is
the source text of the bank's, unchanged; tests/test_mixture.py checks them against the bank's modules.
RatePlan.rates(bank, n, stratum) reads a stratum's m values through bank.stratum_ms(n, stratum) and its explicit
lists by stratum name; mixture.py calls it with an object that answers stratum_ms.
"""

from __future__ import annotations

import csv
import hashlib
import math
from collections.abc import Iterable, Sequence
from fractions import Fraction
from math import comb
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# from bank_schema.py
# ---------------------------------------------------------------------------


def binom_pmf_exact(N: int, k: int, p: Fraction) -> Fraction:
    """The exact binomial probability of k successes in N trials at success p."""
    if not (0 <= k <= N):
        return Fraction(0)
    q = 1 - p
    return Fraction(comb(N, k)) * p**k * q ** (N - k)


# ---------------------------------------------------------------------------
# from analysis.py
# ---------------------------------------------------------------------------


#: tau of protocol Eq. 27: the total binomial mass a reconstruction may omit (bank.rate_windows.total_mass_tolerance).
DEFAULT_TOTAL_MASS_TOLERANCE = 1e-6


#: A float decision against tau that is closer than this relative margin is redone in exact rationals.
EXACT_MARGIN = 1e-9


def binomial_weights(n: int, beta: Fraction | float) -> np.ndarray:
    """pi_m = Bin(m; 2n, beta), m = 0..2n, exact rationals rounded once to float64."""
    beta = Fraction(beta) if not isinstance(beta, Fraction) else beta
    return np.array([float(binom_pmf_exact(2 * n, m, beta)) for m in range(2 * n + 1)])


def _fraction(beta: Fraction | float | str) -> Fraction:
    return Fraction(str(beta)) if isinstance(beta, (float, str)) else Fraction(beta)


def _limit(value: float) -> Fraction:
    """A tolerance given as a float, as the exact rational its repr names (1e-6 -> 1/10^6)."""
    return Fraction(repr(float(value)))


def binomial_pmf_rows(n: int, betas: Sequence[float] | np.ndarray) -> np.ndarray:
    """Bin(m; 2n, beta) for m = 0..2n at every beta (rows), in float64 from log-space (lgamma);
    relative error about 1e-13, exact zeros at beta = 0 and 1. The planning computation: every
    decision closer to its threshold than EXACT_MARGIN is redone in exact rationals."""
    import math

    M = 2 * n
    b = np.asarray(betas, dtype=float).reshape(-1)
    lf = np.array([math.lgamma(k + 1.0) for k in range(M + 1)])
    m = np.arange(M + 1)
    out = np.zeros((len(b), M + 1))
    inner = (b > 0) & (b < 1)
    if inner.any():
        bi = b[inner]
        log_pmf = (
            (lf[M] - lf - lf[::-1])[None, :]
            + m[None, :] * np.log(bi)[:, None]
            + (M - m)[None, :] * np.log1p(-bi)[:, None]
        )
        out[inner] = np.exp(log_pmf)
    out[b <= 0, 0] = 1.0
    out[b >= 1, M] = 1.0
    return out


def _coverage_exact(n: int, beta: Fraction, tau: Fraction) -> tuple[list[int], Fraction]:
    """A(beta) and its omitted mass in exact rationals (the definition of :func:`coverage_set`)."""
    M = 2 * n
    w = [binom_pmf_exact(M, m, beta) for m in range(M + 1)]
    order = sorted(range(M + 1), key=lambda m: (w[m], m))
    omitted, mass, i = set(), Fraction(0), 0
    while i < len(order):
        j, group = i, Fraction(0)
        while j < len(order) and w[order[j]] == w[order[i]]:
            group += w[order[j]]
            j += 1
        if mass + group > tau:
            break
        mass += group
        omitted.update(order[i:j])
        i = j
    return [m for m in range(M + 1) if m not in omitted], mass


def coverage_masks(
    n: int, betas: Sequence[float] | np.ndarray, tau: float = DEFAULT_TOTAL_MASS_TOLERANCE
) -> tuple[np.ndarray, np.ndarray]:
    """A(beta) of :func:`coverage_set` for many betas at once: a bool mask (len(betas), 2n + 1), True on
    the strata of A(beta), and the omitted mass delta(beta) = sum over m not in A(beta) of pi_m (<= tau).

    Floats first: the strata are sorted by weight and the lightest are dropped while their summed
    mass stays <= tau (tied weights together). A row whose cut lies within a relative EXACT_MARGIN of
    tau, or between two weights that close, is decided again in exact rationals (Fraction(str(beta)))."""
    b = np.asarray(betas, dtype=float).reshape(-1)
    M = 2 * n
    W = binomial_pmf_rows(n, b)
    order = np.argsort(W, axis=1, kind="stable")
    ws = np.take_along_axis(W, order, axis=1)
    cs = np.cumsum(ws, axis=1)
    k = (cs <= tau).sum(axis=1)  # cs is nondecreasing: the longest prefix with mass <= tau
    rows = np.arange(len(b))
    below = np.where(k > 0, cs[rows, np.maximum(k - 1, 0)], 0.0)
    above = np.where(k <= M, cs[rows, np.minimum(k, M)], np.inf)
    gap_lo = np.where((k > 0) & (k <= M), ws[rows, np.maximum(k - 1, 0)], 0.0)
    gap_hi = np.where((k > 0) & (k <= M), ws[rows, np.minimum(k, M)], np.inf)
    border = (
        (np.abs(below - tau) <= EXACT_MARGIN * tau)
        | (np.abs(above - tau) <= EXACT_MARGIN * tau)
        | (gap_hi <= gap_lo * (1 + EXACT_MARGIN))
    )
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.broadcast_to(np.arange(M + 1), order.shape), axis=1)
    mask = rank >= k[:, None]
    omitted = below.copy()
    for i in np.flatnonzero(border):
        keep, mass = _coverage_exact(n, _fraction(float(b[i])), _limit(tau))
        mask[i] = False
        mask[i, keep] = True
        omitted[i] = float(mass)
    return mask, omitted


def coverage_set(
    n: int, beta: Fraction | float | str, tau: float = DEFAULT_TOTAL_MASS_TOLERANCE
) -> list[int]:
    """A(beta) at size n (protocol Eq. 27, "Operational rule"): the smallest set of attempted-rewire
    counts m in 0..2n, taken in decreasing weight pi_{n,beta}(m), whose omitted mass is at most tau.

    Equivalently, m is omitted exactly when every stratum at most as heavy as m (m included) weighs at
    most tau in all; tied weights are therefore omitted or kept together, so A(beta) does not depend on
    how ties are ordered (it is the smallest such set whenever no tie straddles the cut). The binomial
    is unimodal, so A(beta) is an interval of m around the mode. beta = 0 gives {0}, beta = 1 {2n}."""
    b = _fraction(beta)
    if _near_cut(n, b, tau):  # decided with the rational beta itself, not its float
        return _coverage_exact(n, b, _limit(tau))[0]
    mask, _ = coverage_masks(n, [float(b)], tau)
    return [int(m) for m in np.flatnonzero(mask[0])]


def _near_cut(n: int, beta: Fraction, tau: float) -> bool:
    """Whether the float decision of A(beta) is within EXACT_MARGIN of tau (or of a tie)."""
    w = np.sort(binomial_pmf_rows(n, [float(beta)])[0])
    cs = np.cumsum(w)
    k = int((cs <= tau).sum())
    near = (k > 0 and abs(cs[k - 1] - tau) <= EXACT_MARGIN * tau) or (
        k <= 2 * n and abs(cs[k] - tau) <= EXACT_MARGIN * tau
    )
    return bool(near or (0 < k <= 2 * n and w[k] <= w[k - 1] * (1 + EXACT_MARGIN)))


def omitted_mass(
    n: int,
    beta: Fraction | float,
    absent: Iterable[int],
    limit: float | None = None,
    weights: np.ndarray | None = None,
) -> tuple[float, bool]:
    """delta = sum of pi_{n,beta}(m) over the strata ``absent`` (no data), and whether delta <= ``limit``
    (None: not compared, True). Floats from the exact weights (``weights``: binomial_weights(n, beta),
    when the caller has them); within a relative EXACT_MARGIN of the limit the comparison is made in
    exact rationals."""
    absent = sorted({int(m) for m in absent})
    b = Fraction(beta) if not isinstance(beta, Fraction) else beta
    pi = binomial_weights(n, b) if weights is None else weights
    delta = float(pi[absent].sum()) if absent else 0.0
    if limit is None:
        return delta, True
    if abs(delta - limit) > EXACT_MARGIN * max(limit, 1e-300):
        return delta, delta <= limit
    exact = sum((binom_pmf_exact(2 * n, m, b) for m in absent), Fraction(0))
    return float(exact), exact <= _limit(limit)


# ---------------------------------------------------------------------------
# from runner.py
# ---------------------------------------------------------------------------


def p_token(p: Any) -> str:
    """The exact rate as a string: a terminating decimal ("0.135") or "a/b"."""
    f = Fraction(str(p)) if isinstance(p, float) else Fraction(p)
    if not 0 <= f <= 1:
        raise ValueError(f"rate {p!r} outside [0, 1]")
    den = f.denominator
    twos = fives = 0
    while den % 2 == 0:
        den //= 2
        twos += 1
    while den % 5 == 0:
        den //= 5
        fives += 1
    if den != 1:
        return f"{f.numerator}/{f.denominator}"
    digits = max(twos, fives)
    if digits == 0:
        return str(f.numerator)
    scaled = str(f.numerator * 10**digits // f.denominator).rjust(digits + 1, "0")
    return f"{scaled[:-digits]}.{scaled[-digits:]}"


#: The fixed-beta finite-size-scaling cuts of protocol Eq. 25 (bank.rate_windows.fss_betas by default).
DEFAULT_FSS_BETAS = ("0", "0.01", "0.03", "0.10", "0.30", "0.60", "1")


#: The continuous target domain (``beta_range`` when no target betas are listed) is discretized uniformly
#: in theta = arcsin(sqrt(beta)): theta_i = i * (pi / 2) / TARGET_MESH_INTERVALS, i = 0..4096 (spacing
#: 3.8e-4 rad, so consecutive betas differ by at most 3.8e-4), restricted to beta_range, plus the range's
#: ends, the crossover knots and the FSS cuts. How fine that is: on the survey's crossover curves p_1/2
#: moves at most about 0.25 per radian of theta (n = 256, small beta), so less than 1e-4 per mesh cell,
#: a fiftieth of the 0.005 rate step; and each stratum's targets are widened by one mesh cell on either
#: side (``_continuous``), so the window of every beta between two mesh points is covered as well. The
#: omitted mass is certified at the mesh points only (protocol Proposition 8.2: a continuum bound needs
#: interval arithmetic, |P_beta(E) - P_beta'(E)| <= 2n |beta - beta'| is far too loose at this spacing).
TARGET_MESH_INTERVALS = 4096


class RatePlan:
    """Rates of every stratum, derived from per-target-beta windows (STORE_DESIGN.md, Running; protocol
    section 8.1).

    Coverage (Eq. 27, "Operational rule"). For a target beta, A_n(beta) is the smallest set of
    attempted-rewire counts m, taken in decreasing weight pi_{n,beta}(m), whose omitted mass is at most
    tau = ``total_mass_tolerance`` (``analysis.coverage_set``). The mixture is exact in beta only at a
    fixed p, so a count m runs the union of the windows of every target beta with m in A_n(beta), and an
    anchor stratum the union over its graphs' m. Then every target's reconstruction omits at most tau.

    Common FSS rates (Eq. 25). For every beta in ``fss_betas`` (protocol B_FSS), P_beta is the union over
    the sizes (``sizes``: the config's) of beta's window at each size (same lattice, half-width and
    step). At every n, every count m in A_n(beta) also runs P_beta. These rates are added to a stratum's
    list, never removed (also to an explicit list).

    The windows of size n are, in order:

    * ``table[n]``: an explicit window (list of rates) per target beta;
    * the rate intervals (``bands``, protocol v2 Specification 6.6): two edges per anchor beta and size
      read from ``bands.edges_csv`` (columns: beta, lo_<n> ..., hi_<n> ...; written by
      interval_analysis.py --write-edges), each interpolated linearly in theta = arcsin(sqrt(beta)); the
      window of beta is every multiple of ``step`` from lo - margin to hi + margin, rounded outward;
    * the crossover curve: p_1/2(n, beta) read at the anchors from ``crossover_csv`` (columns: beta,
      then one per n) and interpolated linearly in theta; the window of beta is the grid point (a
      multiple of ``step``) nearest p_1/2, plus and minus ``half_width / step`` grid points.
    ``common_rates`` is ``union`` (each FSS cut's P_beta, the union over sizes, runs at every size) or
    ``own`` (each size runs its own window of the cut). The target betas are ``targets[n]``, or the continuous domain ``beta_range``,
      discretized uniformly in theta (TARGET_MESH_INTERVALS), when none are listed.

    ``explicit[n][m]`` replaces the window-derived rates of m (for fixed_m<m> and for anchor graphs with
    m); ``explicit[n]["anchor<j>"]`` replaces an anchor stratum's union. Rates lie in (0, 1)."""

    def __init__(self, windows: dict, config_dir: Path | None = None):
        self.half = Fraction(windows["half_width"])
        self.step = Fraction(windows["step"])
        self.K = int(self.half / self.step)
        self.tau = float(windows.get("total_mass_tolerance", DEFAULT_TOTAL_MASS_TOLERANCE))
        self.fss_betas = sorted(
            {
                Fraction(str(b)) if isinstance(b, float) else Fraction(b)
                for b in windows.get("fss_betas", DEFAULT_FSS_BETAS)
            }
        )
        self.beta_range = tuple(Fraction(b) for b in windows.get("beta_range", ("0", "1")))
        self.explicit = {
            int(n): {k: [Fraction(p) for p in row] for k, row in t.items()}
            for n, t in (windows.get("explicit") or {}).items()
        }
        self.table = {
            int(n): {Fraction(b): [Fraction(p) for p in row] for b, row in t.items()}
            for n, t in (windows.get("table") or {}).items()
        }
        self.targets = {
            int(n): [Fraction(b) for b in row] for n, row in (windows.get("targets") or {}).items()
        }
        self.anchors: dict[int, tuple[np.ndarray, np.ndarray, list[Fraction]]] = {}
        path = windows.get("crossover_csv")
        if path is not None:
            path = Path(path)
            if not path.is_absolute() and config_dir is not None:
                path = Path(config_dir) / path
            data = path.read_bytes()
            want = windows.get("crossover_sha256")
            if want is not None and hashlib.sha256(data).hexdigest() != want:
                raise ValueError(
                    f"{path}: sha256 differs from bank.rate_windows.crossover_sha256; the windows "
                    "would move (pin a new file and hash deliberately)"
                )
            rows = list(csv.reader(data.decode("utf-8").splitlines()))
            sizes = [int(x) for x in rows[0][1:]]
            betas = [Fraction(r[0]) for r in rows[1:]]
            if betas != sorted(betas) or betas[0] != 0 or betas[-1] != 1:
                raise ValueError(f"{path}: the betas must increase from 0 to 1")
            thetas = np.arcsin(np.sqrt(np.array([float(b) for b in betas])))
            for i, n in enumerate(sizes):
                self.anchors[n] = (thetas, np.array([float(r[i + 1]) for r in rows[1:]]), betas)
            self.csv = str(path)
        else:
            self.csv = None  # type: ignore[assignment]
        self.common = windows.get("common_rates", "union")
        if self.common not in ("union", "own"):
            raise ValueError(f"common_rates: union or own, got {self.common!r}")
        self.bands: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.band_knots: list[Fraction] = []
        self.margin = Fraction(0)
        self.band_csv = None
        band = windows.get("bands")
        if band is not None:
            path = Path(band["edges_csv"])
            if not path.is_absolute() and config_dir is not None:
                path = Path(config_dir) / path
            data = path.read_bytes()
            want = band.get("edges_sha256")
            if want is not None and hashlib.sha256(data).hexdigest() != want:
                raise ValueError(
                    f"{path}: sha256 differs from bank.rate_windows.bands.edges_sha256; the intervals "
                    "would move (pin a new file and hash deliberately)"
                )
            rows = list(csv.reader(data.decode("utf-8").splitlines()))
            head = rows[0]
            betas = [Fraction(r[0]) for r in rows[1:]]
            if betas != sorted(betas) or betas[0] != 0 or betas[-1] != 1:
                raise ValueError(f"{path}: the betas must increase from 0 to 1")
            thetas = np.arcsin(np.sqrt(np.array([float(b) for b in betas])))
            col = {name: i for i, name in enumerate(head)}
            for name in head[1:]:
                kind, _, size = name.partition("_")
                if kind not in ("lo", "hi") or not size.isdigit():
                    raise ValueError(
                        f"{path}: columns are beta, lo_<n> ..., hi_<n> ...; got {name!r}"
                    )
            for n in sorted({int(name.split("_")[1]) for name in head[1:]}):
                lo = np.array([float(r[col[f"lo_{n}"]]) for r in rows[1:]])
                hi = np.array([float(r[col[f"hi_{n}"]]) for r in rows[1:]])
                if (lo > hi).any():
                    raise ValueError(f"{path}: lo_{n} above hi_{n}")
                self.bands[n] = (thetas, lo, hi)
            self.band_knots = betas
            self.margin = Fraction(band.get("margin", 0))
            self.band_csv = str(path)
        given = windows.get("sizes")
        self.sizes = (
            sorted(int(n) for n in given)
            if given
            else sorted(set(self.anchors) | set(self.table) | set(self.bands))
        )
        self._cache: dict[tuple[int, int], list[Fraction]] = {}
        self._coverage: dict[tuple[int, Fraction], frozenset[int]] = {}
        self._fss: dict[Fraction, list[Fraction]] = {}
        self._mesh: dict[int, dict] = {}

    # -- windows ---------------------------------------------------------------

    def p_half(self, n: int, beta: Fraction | float) -> float:
        if n not in self.anchors:
            raise ValueError(
                f"no crossover p_1/2 for n={n}: give its column, a window table or explicit lists"
            )
        thetas, ps, _ = self.anchors[n]
        theta = math.asin(math.sqrt(min(max(float(beta), 0.0), 1.0)))
        j = int(np.clip(np.searchsorted(thetas, theta, side="right") - 1, 0, len(thetas) - 2))
        w = float(np.clip((theta - thetas[j]) / (thetas[j + 1] - thetas[j]), 0.0, 1.0))
        return float((1 - w) * ps[j] + w * ps[j + 1])

    def _nearest(self, p: float) -> int:
        return math.floor(Fraction(p) / self.step + Fraction(1, 2))

    def _grid(self, lo: int, hi: int) -> list[Fraction]:
        return [i * self.step for i in range(lo, hi + 1) if 0 < i * self.step < 1]

    def has_windows(self, n: int) -> bool:
        return n in self.table or n in self.anchors or n in self.bands

    def edges(self, n: int, beta: Fraction | float) -> tuple[float, float]:
        """The rate interval's two edges at (n, beta) before the margin: lo and hi of the anchors, each
        interpolated linearly in theta = arcsin(sqrt(beta))."""
        thetas, lo, hi = self.bands[n]
        theta = math.asin(math.sqrt(min(max(float(beta), 0.0), 1.0)))
        return float(np.interp(theta, thetas, lo)), float(np.interp(theta, thetas, hi))

    def _bounds(self, n: int, beta: Fraction | float) -> tuple[int, int]:
        """Grid indices (multiples of step) of the first and last rate of target beta's window: the rate
        interval [lo - margin, hi + margin] rounded outward, or p_1/2's grid point -+ half_width."""
        if n in self.bands:
            lo, hi = self.edges(n, beta)
            low = Fraction(f"{lo:.9f}") - self.margin
            high = Fraction(f"{hi:.9f}") + self.margin
            return math.floor(low / self.step), math.ceil(high / self.step)
        c = self._nearest(self.p_half(n, beta))
        return c - self.K, c + self.K

    def window(self, n: int, beta: Fraction | float) -> list[Fraction]:
        """The window of one target beta: its table entry, else its rate interval or the grid around
        p_1/2(n, beta)."""
        b = Fraction(str(beta)) if isinstance(beta, float) else Fraction(beta)
        if n in self.table:
            return list(self.table[n].get(b, []))
        return self._grid(*self._bounds(n, b))

    def target_betas(self, n: int) -> list[Fraction] | None:
        """The discrete target betas of size n (None: the continuous beta_range, on the theta mesh)."""
        if n in self.table:
            return sorted(self.table[n])
        if n in self.targets:
            return list(self.targets[n])
        return None

    # -- coverage ----------------------------------------------------------------

    def coverage(self, n: int, beta: Fraction | float | str) -> frozenset[int]:
        """A_n(beta): the strata a reconstruction at beta needs (``analysis.coverage_set`` at tau)."""
        b = Fraction(str(beta)) if isinstance(beta, (float, str)) else Fraction(beta)
        key = (n, b)
        if key not in self._coverage:
            self._coverage[key] = frozenset(coverage_set(n, b, self.tau))
        return self._coverage[key]

    def mesh_betas(self) -> np.ndarray:
        """The continuous target domain as a mesh uniform in theta (TARGET_MESH_INTERVALS), restricted to
        beta_range, with the range's ends, the crossover knots and the FSS cuts added; increasing."""
        lo, hi = (float(b) for b in self.beta_range)
        theta = np.linspace(0.0, math.pi / 2, TARGET_MESH_INTERVALS + 1)
        betas = np.sin(theta) ** 2
        betas[0], betas[-1] = 0.0, 1.0
        extra = [lo, hi] + [float(b) for b in self.fss_betas] + [float(b) for b in self.band_knots]
        for _, _, knots in self.anchors.values():
            extra += [float(b) for b in knots]
        every = np.concatenate([betas, np.array(extra)])
        return np.unique(every[(every >= lo) & (every <= hi)])

    def _continuous(self, n: int) -> dict:
        """Per size, on the mesh: A_n(beta) of every mesh beta (``mask``), its omitted mass, the window
        bounds (grid indices of its first and last rate) and, per m, the lowest first and highest last
        index over the mesh points whose A_n, widened by one stratum on each side, contains m, and their
        neighbors (the one-cell widening of TARGET_MESH_INTERVALS). Both widenings are needed: A_n is cut greedily on both
        tails, so a stratum at its edge can belong to A_n(beta) for beta strictly inside a mesh cell and at
        neither end; within one cell the edges of A_n move by at most one stratum."""
        if n not in self._mesh:
            betas = self.mesh_betas()
            mask, omitted = coverage_masks(n, betas, self.tau)
            bounds = np.array([self._bounds(n, b) for b in betas], dtype=np.int64).reshape(-1, 2)
            grown = mask.copy()
            grown[:, 1:] |= mask[:, :-1]
            grown[:, :-1] |= mask[:, 1:]
            wide = grown.copy()
            wide[1:] |= grown[:-1]
            wide[:-1] |= grown[1:]
            big = np.iinfo(np.int64).max
            self._mesh[n] = {
                "betas": betas,
                "mask": mask,
                "omitted": omitted,
                "bounds": bounds,
                "lo": np.where(wide, bounds[:, :1], big).min(axis=0),
                "hi": np.where(wide, bounds[:, 1:], -big).max(axis=0),
                "needed": wide.any(axis=0),
            }
        return self._mesh[n]

    # -- common FSS rates ----------------------------------------------------------

    def fss_rates(self, beta: Fraction | float | str) -> list[Fraction]:
        """P_beta (Eq. 25): the union over the sizes of beta's window at each size (sizes without any
        window source are skipped: they can only run explicit lists)."""
        b = Fraction(str(beta)) if isinstance(beta, (float, str)) else Fraction(beta)
        if b not in self._fss:
            out: set[Fraction] = set()
            for n in self.sizes:
                if self.has_windows(n):
                    out.update(self.window(n, b))
            self._fss[b] = sorted(out)
        return self._fss[b]

    def fss_for(self, n: int, ms: Iterable[int]) -> list[Fraction]:
        """The FSS cuts beta whose A_n(beta) holds one of ``ms``."""
        ms = set(ms)
        return [b for b in self.fss_betas if ms & self.coverage(n, b)]

    def selection_rates(self, n: int, beta: Fraction | float | str) -> list[Fraction]:
        """The rates of ``--strata beta=b``: P_b when b is an FSS cut and common_rates is union, else b's
        window at n."""
        b = Fraction(str(beta)) if isinstance(beta, (float, str)) else Fraction(beta)
        if b in self.fss_betas and self.common == "union":
            return self.fss_rates(b)
        return self.window(n, b) if self.has_windows(n) else []

    # -- rates of a stratum ----------------------------------------------------------

    def rates_for_m(self, n: int, m: int) -> list[Fraction]:
        """The rates of attempted-rewire count m: its explicit list, else the union of the windows of every
        target beta with m in A_n(beta); plus, for every FSS cut beta with m in A_n(beta), P_beta
        (common_rates union) or beta's window at n (own)."""
        if (n, m) not in self._cache:
            if m in self.explicit.get(n, {}):
                out = set(self.explicit[n][m])
            else:
                betas = self.target_betas(n)
                out = set()
                if betas is not None:
                    for b in betas:
                        if m in self.coverage(n, b):
                            out.update(self.window(n, b))
                elif n not in self.anchors:
                    raise ValueError(
                        f"no rate windows for n={n}: give its crossover column, a window table or "
                        "explicit lists"
                    )
                else:
                    mesh = self._continuous(n)
                    if mesh["needed"][m]:
                        out.update(self._grid(int(mesh["lo"][m]), int(mesh["hi"][m])))
            for b in self.fss_for(n, [m]):
                out.update(self.fss_rates(b) if self.common == "union" else self.window(n, b))
            self._cache[(n, m)] = sorted(out)
        return list(self._cache[(n, m)])

    def rates(self, bank: Any, n: int, stratum: str) -> list[Fraction]:
        """The stratum's rates: an explicit list for the stratum (plus the FSS sets of its m), else the
        union over its m values."""
        if stratum in self.explicit.get(n, {}):
            out = set(self.explicit[n][stratum])
            for b in self.fss_for(n, bank.stratum_ms(n, stratum)):
                out.update(self.fss_rates(b))
            return sorted(out)
        out = set()
        for m in bank.stratum_ms(n, stratum):
            out.update(self.rates_for_m(n, m))
        return sorted(out)

    def describe(self) -> dict:
        """The rule, for plan.json and the dry run: tau, the mesh and P_beta of every FSS cut."""
        fss = {}
        for b in self.fss_betas:
            rates = self.fss_rates(b)
            fss[p_token(b)] = (
                {"rates": len(rates), "from": p_token(rates[0]), "to": p_token(rates[-1])}
                if rates
                else {"rates": 0}
            )
        windows = (
            {
                "kind": "rate intervals",
                "edges_csv": self.band_csv,
                "margin": p_token(self.margin),
                "step": p_token(self.step),
            }
            if self.bands
            else {
                "kind": "p_1/2 windows",
                "half_width": p_token(self.half),
                "step": p_token(self.step),
            }
        )
        return {
            "total_mass_tolerance": self.tau,
            "target_mesh": f"uniform in theta, {TARGET_MESH_INTERVALS} "
            "intervals on [0, pi/2] (plus range ends, crossover and interval knots and FSS cuts)",
            "windows": windows,
            "common_rates": self.common,
            "fss_sizes": self.sizes,
            "fss": fss,
        }
