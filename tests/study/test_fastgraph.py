"""fastgraph.draw gives the graphs of the verbatim law (laws.py, points.sample_irrational) bit for bit: edges,
attempted m and seed, for rational betas, theta points and fixed m, at sizes where attempts are blocked (n = 5, where
every vertex starts with all others as neighbors) and up to n = 1024; and fastgraph.build equals laws._build on the
same attempts."""

from fractions import Fraction

import numpy as np
import pytest

from sparsegf2.study import fastgraph, laws, points

MASTER = 2026102017


def _same(stratum, n: int, g: int) -> None:
    ref = stratum.graph(n, g, MASTER)
    edges, m, seed = fastgraph.draw(stratum, n, g, MASTER)
    assert np.array_equal(edges, np.asarray(ref.edges, dtype=np.int64)), (stratum, n, g)
    assert m == ref.attempted_m and seed == ref.seed
    assert edges.dtype == np.int64 and edges.shape == (2 * n, 2)


@pytest.mark.parametrize("beta", ["0", "0.01", "0.1", "0.3", "0.5", "0.9", "1"])
@pytest.mark.parametrize("n", [5, 6, 7, 8, 12, 16, 33, 64, 128])
def test_rational_betas(beta, n):
    pt = points.Point("rational", Fraction(beta), beta)
    for g in range(6):
        _same(pt, n, g)


@pytest.mark.parametrize("t", [Fraction(1, 7), Fraction(2, 9), Fraction(5, 11), Fraction(9, 10)])
@pytest.mark.parametrize("n", [5, 8, 16, 64])
def test_theta_points(t, n):
    pt = points.Point("theta", t)
    for g in range(4):
        _same(pt, n, g)


@pytest.mark.parametrize("n", [5, 6, 8, 16, 40])
def test_fixed_m_including_blocked_attempts(n):
    rng = np.random.default_rng(n)
    for m in sorted({0, 1, 2, n, 2 * n - 1, 2 * n, *map(int, rng.integers(0, 2 * n + 1, 4))}):
        for g in range(3):
            _same(points.FixedM(m), n, g)


def test_large_sizes():
    pt = points.Point("rational", Fraction(1), "1")
    for n in (256, 1024):
        _same(pt, n, 0)
    _same(points.Point("rational", Fraction(1, 10), "0.1"), 1024, 3)


@pytest.mark.parametrize("law", laws.LAWS)
@pytest.mark.parametrize("n", [5, 9, 24])
def test_build_equals_the_laws_build_on_the_same_attempts(law, n):
    rng = np.random.default_rng(n)
    for _ in range(8):
        attempts = {int(s) for s in np.flatnonzero(rng.random(2 * n) < rng.random())}
        seed = tuple(int(x) for x in rng.integers(0, 2**32, 4))
        ref = laws._build(n, seed, attempts, len(attempts), law)
        assert np.array_equal(
            fastgraph.build(n, seed, attempts, law), np.asarray(ref.edges, dtype=np.int64)
        )


def test_draw_refuses_an_unknown_stratum_and_the_checks_catch_bad_graphs():
    class Odd:
        kind = "odd"

        def graph_seed(self, n, g, master):
            return (1, 2, 3)

    with pytest.raises(ValueError):
        fastgraph.draw(Odd(), 8, 0, 1)
    ring = np.array(
        sorted((min(u, (u + r) % 8), max(u, (u + r) % 8)) for u in range(8) for r in (1, 2))
    )
    fastgraph._validate(8, ring, 0)
    for bad, m in ((ring[:-1], 0), (ring[::-1].copy(), 0), (ring, 17), (ring[:, ::-1].copy(), 0)):
        with pytest.raises(AssertionError):
            fastgraph._validate(8, bad, m)
    lonely = np.array(
        [
            (0, 1),
            (0, 2),
            (0, 3),
            (0, 4),
            (0, 5),
            (0, 6),
            (1, 2),
            (1, 3),
            (1, 4),
            (1, 5),
            (1, 6),
            (2, 3),
            (2, 4),
            (2, 5),
            (2, 6),
            (3, 4),
        ]
    )
    with pytest.raises(AssertionError):
        fastgraph._validate(8, lonely, 0)
