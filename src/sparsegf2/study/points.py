"""The strata of a study, held exactly, and everything that depends on one: its name, its seeds, its graphs.

A stratum is a beta (Point: graphs drawn from P_{n,beta}) or, in a mixture design, a fixed number of rewiring
attempts m (FixedM: graphs drawn from Q_{n,m}, the bank's sample_fixed_m). Both answer the same questions: key (a
name unique among a study's strata), tag (its folder name part), label, record(), graph_seed, run_seed, graph.

A beta is one of two kinds:

* rational: an exact fraction, written as a decimal string ("0", "0.3", "1"). Seeds, graphs and trajectories are the
  bank's (the law's stratum ("anchor", beta)), so they can be shared with it.
* theta: a point of a theta grid, beta = sin^2(pi t / 2) = (1 - cos(pi t)) / 2 with t = j / (J - 1) a reduced
  fraction. Irrational unless t is 0, 1/3, 1/2, 2/3 or 1 (Niven's theorem); those five are made rational
  (beta = 0, 1/4, 1/2, 3/4, 1), so they coincide with an explicit list. A theta point is named and seeded by t, and
  its graphs draw each rewiring attempt with the exact comparison u < beta (u the 53-bit random dyadic of the
  bank's sampler).

Use: points_of(cfg) gives the config's betas; p.key (folder-safe name), p.label (for figures), p.value_str (50
digits), p.graph(n, g, master) (the graph), p.run_seed(n, ...) (the trajectories' seed).
"""

from __future__ import annotations

import builtins
import hashlib
import math
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
from typing import Any, cast

from sparsegf2.study import laws as wgs  # the bank's graph law and seeds

DIGITS = 60  # working precision of irrational betas (decimal digits)
RATIONAL_T = {
    Fraction(0): Fraction(0),
    Fraction(1, 3): Fraction(1, 4),
    Fraction(1, 2): Fraction(1, 2),
    Fraction(2, 3): Fraction(3, 4),
    Fraction(1): Fraction(1),
}  # t -> beta where beta is rational
THETA_GRAPH_SEED_TAG = int.from_bytes(
    b"WSB3", "big"
)  # graphs of theta points (WSB1: rational anchors, WSB2: fixed m)


def _pi() -> Decimal:
    """pi to the current decimal precision (the decimal module's documented recipe)."""
    with localcontext() as ctx:
        ctx.prec += 2
        three = Decimal(3)
        lasts: Any
        s: Any
        lasts, t, s, n, na, d, da = 0, three, 3, 1, 0, 0, 24
        while s != lasts:
            lasts = s
            n, na = n + na, na + 8
            d, da = d + da, da + 32
            t = (t * n) / d
            s += t
    return +s


def _cos(x: Decimal) -> Decimal:
    """cos(x) to the current decimal precision (Taylor series; the decimal module's documented recipe)."""
    with localcontext() as ctx:
        ctx.prec += 2
        lasts: Any
        s: Any
        num: Any
        i, lasts, s, fact, num, sign = 0, 0, 1, 1, 1, 1
        while s != lasts:
            lasts = s
            i += 2
            fact *= i * (i - 1)
            num *= x * x
            sign *= -1
            s += num / fact * sign
    return +s


def beta_of_t(t: Fraction, digits: int = DIGITS) -> Decimal:
    """(1 - cos(pi t)) / 2 to `digits` decimal digits."""
    with localcontext() as ctx:
        ctx.prec = digits + 10
        x = _pi() * Decimal(t.numerator) / Decimal(t.denominator)
        b = (1 - _cos(x)) / 2
    with localcontext() as ctx:
        ctx.prec = digits
        return +b


def _words(text: str) -> tuple[int, int]:
    h = int.from_bytes(hashlib.blake2b(text.encode("ascii"), digest_size=8).digest(), "little")
    return h & 0xFFFFFFFF, h >> 32


@dataclass(frozen=True)
class Point:
    """One beta, exactly: kind "rational" (value = beta) or "theta" (value = t, beta = sin^2(pi t / 2))."""

    kind: str
    value: Fraction
    token: str | None = None  # the decimal string of a rational beta as the config wrote it

    @property
    def beta(self) -> Fraction | Decimal:
        """The exact fraction (rational), or the value to DIGITS digits (theta)."""
        return self.value if self.kind == "rational" else beta_of_t(self.value)

    @property
    def value_str(self) -> str:
        return cast(str, self.token) if self.kind == "rational" else str(beta_of_t(self.value, 50))

    @property
    def float(self) -> builtins.float:
        return float(self.value) if self.kind == "rational" else float(beta_of_t(self.value))

    @property
    def theta(self) -> builtins.float:
        """theta = arcsin(sqrt(beta)) in radians."""
        return (
            math.asin(math.sqrt(float(self.value)))
            if self.kind == "rational"
            else math.pi * float(self.value) / 2
        )

    @property
    def key(self) -> str:
        """Folder-safe name: the decimal string (rational) or t<numerator>-<denominator> (theta)."""
        return (
            cast(str, self.token)
            if self.kind == "rational"
            else f"t{self.value.numerator}-{self.value.denominator}"
        )

    @property
    def label(self) -> str:
        """For figure titles: beta=0.3, or theta=7pi/58 (t = 7/29)."""
        if self.kind == "rational":
            return rf"\beta={self.token}"
        num, den = self.value.numerator, 2 * self.value.denominator
        return rf"\theta={'' if num == 1 else num}\pi/{den}"

    @property
    def tag(self) -> str:
        """The folder name part: b<key>."""
        return f"b{self.key}"

    @property
    def key_label(self) -> str:
        """Plain text for messages: beta=0.3, or theta=7pi/58 (t=7/29)."""
        if self.kind == "rational":
            return f"beta={self.token}"
        num, den = self.value.numerator, 2 * self.value.denominator
        return f"theta={'' if num == 1 else num}pi/{den} (t={self.value.numerator}/{self.value.denominator})"

    def record(self) -> dict:
        """What resolved/ stores for this beta."""
        r = {"key": self.key, "kind": self.kind, "theta": self.theta, "beta": self.value_str}
        if self.kind == "theta":
            r |= {
                "t": f"{self.value.numerator}/{self.value.denominator}",
                "formula": "beta = sin^2(pi t / 2)",
            }
        return r

    # seeds and graphs ---------------------------------------------------------------------------

    def _stratum_words(self) -> tuple[int, int]:
        if self.kind == "rational":
            return wgs.stratum_words("anchor", self.value)
        return _words(f"WSBT:{self.value.numerator}/{self.value.denominator}")

    def graph_seed(self, n: int, g: int, master_graph_seed: int) -> tuple[int, ...]:
        if self.kind == "rational":
            return wgs.anchor_graph_seed(master_graph_seed, n, self.value, g)
        lo, hi = self._stratum_words()
        return (THETA_GRAPH_SEED_TAG, master_graph_seed, n, lo, hi, g)

    def run_seed(
        self, n: int, master_circuit_seed: int, master_measurement_seed: int
    ) -> tuple[int, ...]:
        """The trajectories' seed: the same at every rate (nested measurement masks), the bank's rule."""
        if self.kind == "rational":
            return wgs.circuit_seed(
                master_circuit_seed, n, ("anchor", self.value), master_measurement_seed
            )
        lo, hi = self._stratum_words()
        mlo, mhi = wgs.measurement_words(master_measurement_seed)
        return (wgs.CIRCUIT_SEED_TAG, master_circuit_seed, n, lo, hi, mlo, mhi)

    def graph(self, n: int, g: int, master_graph_seed: int) -> wgs.GraphSample:
        """Graph g of (n, beta): a laws.GraphSample (edges, attempted_m, seed)."""
        seed = self.graph_seed(n, g, master_graph_seed)
        if self.kind == "rational":
            return wgs.sample_beta(n, self.value, seed, wgs.GENERATOR_VERSION)
        return sample_irrational(n, self.value, seed)


@dataclass(frozen=True)
class FixedM:
    """The stratum of graphs with exactly m rewiring attempts, Q_{n,m} (the bank's fixed_m<m>): graph g has the seed
    fixed_m_graph_seed(master, n, m, g), its trajectories the run seed of ("fixed_m", m)."""

    m: int
    kind = "fixed_m"

    @property
    def key(self) -> str:
        return f"m{self.m}"

    @property
    def tag(self) -> str:
        return f"m{self.m:04d}"

    @property
    def key_label(self) -> str:
        return f"m={self.m}"

    @property
    def label(self) -> str:
        return rf"m={self.m}"

    def record(self) -> dict:
        return {"key": self.key, "kind": "fixed_m", "m": self.m}

    def graph_seed(self, n: int, g: int, master_graph_seed: int) -> tuple[int, ...]:
        return wgs.fixed_m_graph_seed(master_graph_seed, n, self.m, g)

    def run_seed(
        self, n: int, master_circuit_seed: int, master_measurement_seed: int
    ) -> tuple[int, ...]:
        return wgs.circuit_seed(
            master_circuit_seed, n, ("fixed_m", self.m), master_measurement_seed
        )

    def graph(self, n: int, g: int, master_graph_seed: int) -> wgs.GraphSample:
        return wgs.sample_fixed_m(n, self.m, self.graph_seed(n, g, master_graph_seed))


def sample_irrational(n: int, t: Fraction, seed: tuple[int, ...]) -> wgs.GraphSample:
    """sample_beta's law at beta = sin^2(pi t / 2) exactly: each of the 2n slots attempted when u < beta, u the
    sampler's 53-bit dyadic draw; decided with the double of beta and checked at DIGITS digits when u is within 2^-52
    of it (beta is irrational, so it never equals u)."""
    words = wgs._words(seed)
    attempts = irrational_attempts(n, t, words)
    return wgs._build(n, words, attempts, len(attempts), wgs.GENERATOR_VERSION)


def irrational_attempts(n: int, t: Fraction, words: tuple[int, ...]) -> set[int]:
    """The slots sample_irrational attempts (fastgraph.draw builds the same graph on them)."""
    exact = beta_of_t(t)
    approx = float(exact)
    rng = wgs.seed_state(words)
    attempts = set()
    for s in range(2 * n):
        u = wgs.next_double(rng)
        below = u < approx if abs(u - approx) > 2.0**-52 else Decimal(u) < exact
        if below:
            attempts.add(s)
    return attempts


def points_of(cfg: dict) -> list[Point]:
    """The config's betas, in increasing order."""
    b = cfg["betas"]
    if "list" in b:
        pts = [Point("rational", Fraction(s), s) for s in b["list"]]
    else:
        J = b["theta_grid"]["count"]
        idx = b["theta_grid"].get("indices", range(J))
        pts = []
        for j in idx:
            t = Fraction(j, J - 1)
            if t in RATIONAL_T:
                beta = RATIONAL_T[t]
                pts.append(Point("rational", beta, _decimal(beta)))
            else:
                pts.append(Point("theta", t))
    return sorted(pts, key=lambda p: p.float)


def _decimal(x: Fraction) -> str:
    return {
        Fraction(0): "0",
        Fraction(1, 4): "0.25",
        Fraction(1, 2): "0.5",
        Fraction(3, 4): "0.75",
        Fraction(1): "1",
    }[x]
