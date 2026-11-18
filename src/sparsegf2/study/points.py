"""The strata of a study held exactly: a beta is a rational decimal string or a point of a theta grid.

This is the pure part (the exact values of a config's betas, their keys and labels) that :mod:`.config` needs to
check a config. The seeds and graphs of a point are added with the graph laws.
"""

from __future__ import annotations

import builtins
import math
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
from typing import Any, cast

DIGITS = 60  # working precision of irrational betas (decimal digits)
RATIONAL_T = {
    Fraction(0): Fraction(0),
    Fraction(1, 3): Fraction(1, 4),
    Fraction(1, 2): Fraction(1, 2),
    Fraction(2, 3): Fraction(3, 4),
    Fraction(1): Fraction(1),
}  # t -> beta where beta is rational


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
