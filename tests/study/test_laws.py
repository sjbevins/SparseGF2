"""The bank's graph law, strata and seeds: graphs bit for bit against recorded edge digests, the ring at m = 0, the
invariants of every graph, and the exact decision of theta-point attempts (the Decimal tie rule).

``data/bank_digests.json`` holds the edge digests that the reference framework's modules drew once (see
``data/make_bank_digests.py``); nothing here needs that framework.
"""

import json
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from sparsegf2.study import fastgraph, laws, points

HERE = Path(__file__).resolve().parent
CASES = json.loads((HERE / "data" / "bank_digests.json").read_text(encoding="utf-8"))["cases"]


def _stratum(spec):
    if spec["kind"] == "rational":
        return points.Point("rational", Fraction(spec["beta"]), spec["beta"])
    if spec["kind"] == "theta":
        return points.Point("theta", Fraction(spec["t"]))
    return points.FixedM(spec["m"])


def _id(i, case):
    return f"{i}-{case['stratum']['kind']}-n{case['n']}-g{case['g']}"


def test_the_digest_spread_covers_the_designs():
    kinds = {c["stratum"]["kind"] for c in CASES}
    assert kinds == {"rational", "theta", "fixed_m"}
    assert {c["law"] for c in CASES} == set(laws.LAWS)
    assert {c["n"] for c in CASES} >= {16, 33, 64, 256}
    betas = {c["stratum"]["beta"] for c in CASES if c["stratum"]["kind"] == "rational"}
    assert betas >= {"0", "0.1", "0.5", "1"}
    assert len([c for c in CASES if c["stratum"]["kind"] == "theta"]) >= 100


@pytest.mark.parametrize("case", CASES, ids=[_id(i, c) for i, c in enumerate(CASES)])
def test_graphs_equal_the_recorded_digests_bit_for_bit(case):
    st = _stratum(case["stratum"])
    n, g, master, law = case["n"], case["g"], case["master"], case["law"]
    seed = st.graph_seed(n, g, master)
    assert list(seed) == case["seed"]
    if law == laws.GENERATOR_VERSION:
        ref = st.graph(n, g, master)
        edges, m, seed2 = fastgraph.draw(st, n, g, master)
        assert laws.edge_sha256(edges) == case["edge_sha256"]
        assert m == case["attempted_m"] and seed2 == seed
    elif st.kind == "rational":
        ref = laws.sample_beta(n, st.value, seed, law)
    else:
        ref = laws.sample_fixed_m(n, st.m, seed, law)
    assert ref.edge_sha256 == case["edge_sha256"] and ref.attempted_m == case["attempted_m"]
    assert list(ref.seed) == case["seed"] and ref.generator_version == law
    laws.validate_graph(n, ref.edges, ref.attempted_m)


@pytest.mark.parametrize("law", laws.LAWS)
@pytest.mark.parametrize("n", [5, 8, 33])
def test_m_zero_gives_the_ring(law, n):
    ring = sorted((min(u, (u + r) % n), max(u, (u + r) % n)) for u in range(n) for r in (1, 2))
    s = laws.sample_fixed_m(n, 0, (1, 2, 3), law)
    assert list(s.edges) == ring and s.attempted_m == 0
    assert list(laws.sample_beta(n, "0", (1, 2, 3), law).edges) == ring


@pytest.mark.parametrize("law", laws.LAWS)
def test_every_graph_is_simple_with_2n_edges(law):
    for n in (5, 6, 9, 20):
        for g in range(5):
            for m in (1, n, 2 * n):
                s = laws.sample_fixed_m(n, m, laws.fixed_m_graph_seed(7, n, m, g), law)
                assert len(s.edges) == 2 * n and len(set(s.edges)) == 2 * n
                assert all(0 <= a < b < n for a, b in s.edges)
            s = laws.sample_beta(n, Fraction(1, 2), laws.anchor_graph_seed(7, n, "0.5", g), law)
            laws.validate_graph(n, s.edges, s.attempted_m)


def test_the_two_laws_differ_and_the_slot_orders_are_as_documented():
    n = 6
    assert laws.slot_order(n, laws.VERTEX_MAJOR)[:4] == [(0, 1), (0, 2), (1, 2), (1, 3)]
    assert laws.slot_order(n, laws.OFFSET_MAJOR)[:4] == [(0, 1), (1, 2), (2, 3), (3, 4)]
    seed = laws.fixed_m_graph_seed(1, 40, 40, 0)
    vm = laws.sample_fixed_m(40, 40, seed, laws.VERTEX_MAJOR)
    om = laws.sample_fixed_m(40, 40, seed, laws.OFFSET_MAJOR)
    assert vm.edges != om.edges
    with pytest.raises(ValueError):
        laws.slot_order(4)
    with pytest.raises(ValueError):
        laws.slot_order(8, "no-such-law")


def test_validation_and_argument_errors():
    n = 8
    ring = laws.sample_fixed_m(n, 0, (1,)).edges
    with pytest.raises(AssertionError):
        laws.validate_graph(n, ring[:-1], 0)
    with pytest.raises(AssertionError):
        laws.validate_graph(n, ring, 2 * n + 1)
    with pytest.raises(AssertionError):
        laws.validate_graph(n, ring[:-1] + ((0, 1),), 0)
    with pytest.raises(AssertionError):
        laws.validate_graph(n, ring[:-1] + ((0, 0),), 0)
    with pytest.raises(ValueError):
        laws.sample_beta(n, "3/2", (1,))
    with pytest.raises(ValueError):
        laws.sample_fixed_m(n, 2 * n + 1, (1,))
    with pytest.raises(ValueError):
        laws.sample_fixed_m(n, True, (1,))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        laws.sample_beta(n, "0.5", (-1,))
    with pytest.raises(ValueError):
        laws.stratum_words("nope", 1)
    with pytest.raises(ValueError):
        laws.stream_index(-1, 0, 1)
    with pytest.raises(ValueError):
        laws.stream_index(0, -1, 1)
    with pytest.raises(ValueError):
        laws.stream_index(0, 0, 0)
    with pytest.raises(ValueError):
        laws.stream_index(2**62, 0, 8)
    assert laws.stream_index(3, 1, 1024) == 3073
    d = laws.sample_fixed_m(n, 2, (5,)).to_dict()
    assert (
        d["n"] == n
        and len(d["edges"]) == 2 * n
        and d["generator_version"] == laws.GENERATOR_VERSION
    )


def test_a_blocked_attempt_counts_and_moves_nothing():
    # at n = 5 every vertex already neighbors all others: nothing can move, but every attempt is counted
    s = laws.sample_fixed_m(5, 10, (9,))
    assert s.attempted_m == 10 and len(s.edges) == 10


def test_seed_words_of_the_strata():
    assert laws.stratum_words("anchor", "0.1") != laws.stratum_words("anchor", "0.2")
    assert laws.stratum_words("fixed_m", 3) != laws.stratum_words("fixed_m", 4)
    a = laws.circuit_seed(1, 16, ("anchor", Fraction(1, 10)), 2)
    assert len(a) == 7 and a[0] == laws.CIRCUIT_SEED_TAG
    assert points.Point("rational", Fraction(1, 10), "0.1").run_seed(16, 1, 2) == a
    assert points.FixedM(3).run_seed(16, 1, 2) == laws.circuit_seed(1, 16, ("fixed_m", 3), 2)
    th = points.Point("theta", Fraction(1, 7))
    assert (
        th.graph_seed(16, 0, 5)[0] == points.THETA_GRAPH_SEED_TAG
        and len(th.run_seed(16, 1, 2)) == 7
    )


def test_fixed_m_names():
    st = points.FixedM(12)
    assert (st.key, st.tag, st.label, st.key_label, st.kind) == (
        "m12",
        "m0012",
        "m=12",
        "m=12",
        "fixed_m",
    )
    assert st.record() == {"key": "m12", "kind": "fixed_m", "m": 12}


# ---------------------------------------------------------------------------
# theta points: the attempts are decided exactly
# ---------------------------------------------------------------------------


def _draws(values):
    """A stand-in for the sampler's stream that returns the given doubles in turn."""
    queue = list(values)
    return lambda rng: queue.pop(0)


@pytest.mark.parametrize(
    "t", [Fraction(1, 7), Fraction(2, 9), Fraction(5, 11), Fraction(9, 10), Fraction(3, 8)]
)
def test_theta_attempts_follow_the_exact_comparison_at_ties(t, monkeypatch):
    exact = points.beta_of_t(t)
    approx = float(exact)
    up, down = float(np.nextafter(approx, 1.0)), float(np.nextafter(approx, 0.0))
    us = [approx, up, down, up + (up - approx), down - (approx - down), 0.0, 0.999, approx]
    monkeypatch.setattr(laws, "next_double", _draws(us))
    got = points.irrational_attempts(len(us) // 2, t, (1, 2))
    assert got == {s for s, u in enumerate(us) if Decimal(u) < exact}


def test_the_double_of_beta_lands_on_both_sides_of_the_exact_value(monkeypatch):
    below = above = 0
    for j in range(1, 49):
        t = Fraction(j, 49)
        exact = points.beta_of_t(t)
        approx = float(exact)
        monkeypatch.setattr(laws, "next_double", _draws([approx, approx]))
        attempted = points.irrational_attempts(1, t, (1,)) == {0, 1}
        assert attempted == (Decimal(approx) < exact)
        below += attempted
        above += not attempted
    assert below > 0 and above > 0


def test_theta_graph_equals_laws_build_on_its_attempts():
    t = Fraction(2, 9)
    seed = points.Point("theta", t).graph_seed(16, 1, 99)
    s = points.sample_irrational(16, t, seed)
    att = points.irrational_attempts(16, t, laws._words(seed))
    assert s.attempted_m == len(att)
    assert s.edge_sha256 == laws._build(16, seed, att, len(att), laws.GENERATOR_VERSION).edge_sha256
