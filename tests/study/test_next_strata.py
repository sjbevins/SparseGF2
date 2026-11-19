"""The strata beyond the direct sampling of rational betas, pinned to the NEXT framework copy's values (next_strata.json,
made by data/make_next_strata.py): the trajectories' seeds of theta points and fixed-m strata, the exact quotas of
mixture designs, the near-minimax allocations and whole designs of one size. The fixtures theta_fixture and
mixture_fixture (test_digest.py) check the same paths end to end, trajectory by trajectory."""

import json
from fractions import Fraction
from pathlib import Path

import pytest

from sparsegf2.study import mixture, points

DATA = Path(__file__).parent / "data"
REF = json.loads((DATA / "next_strata.json").read_text(encoding="utf-8"))


def _stratum(spec: dict):
    if spec["kind"] == "fixed_m":
        return points.FixedM(spec["m"])
    if spec["kind"] == "theta":
        return points.Point("theta", Fraction(spec["t"]))
    return points.Point("rational", Fraction(spec["beta"]), spec["beta"])


ANCHORS = {name: [_stratum(s) for s in specs] for name, specs in REF["anchor_sets"].items()}


def test_the_reference_covers_theta_points_and_fixed_m_strata():
    kinds = {c["stratum"]["kind"] for c in REF["run_seeds"]}
    assert kinds == {"theta", "fixed_m", "rational"}
    assert any(p.kind == "theta" for p in ANCHORS["theta5"])


def test_run_seeds_of_every_stratum_kind_are_the_reference_ones():
    for case in REF["run_seeds"]:
        st = _stratum(case["stratum"])
        got = st.run_seed(case["n"], *case["masters"])
        assert list(got) == case["seed"], case


def test_quotas_are_the_reference_ones():
    for case in REF["quotas"]:
        got = mixture.quotas(case["n"], ANCHORS[case["anchors"]], case["N"])
        assert got == case["quotas"], (case["anchors"], case["n"])


def test_allocations_are_the_reference_ones():
    for case in REF["allocations"]:
        got = mixture.optimize_allocation(
            case["n"],
            [pt.float for pt in ANCHORS[case["anchors"]]],
            case["ess_target"],
            case["check_points"],
        )
        assert got["N"] == case["N"], (case["anchors"], case["n"])
        assert got["continuous_total"] == pytest.approx(case["continuous_total"], rel=1e-9)


@pytest.mark.parametrize("case", REF["designs"], ids=lambda c: f"{c['anchors']}-n{c['n']}")
def test_designs_of_one_size_are_the_reference_ones(case):
    n, master = case["n"], case["graph_master"]

    def anchor_ms(pt, count):
        return [pt.graph(n, g, master).attempted_m for g in range(count)]

    got = mixture.design_size(
        {"sampling": case["sampling"]}, n, ANCHORS[case["anchors"]], anchor_ms, lambda q: q
    )
    want = case["design"]
    assert set(got) == set(want)
    for key in ("ess_min", "ess_min_at_beta"):
        assert got[key] == pytest.approx(want[key], rel=1e-12, abs=1e-15), key
    assert {k: v for k, v in got.items() if not k.startswith("ess_")} == {
        k: v for k, v in want.items() if not k.startswith("ess_")
    }
