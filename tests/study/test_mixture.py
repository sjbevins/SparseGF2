"""Mixture designs: the bank's rules (exact binomial weights, coverage sets, rate tokens, the rate plan), the exact
quotas, the allocation, and the design of one size.

The survey-level checks of NEXT's mixture tests (planner, simulation and reweighted means) belong to the tasks that
port those modules.
"""

import csv
import math
from fractions import Fraction

import numpy as np
import pytest

from sparsegf2.study import bankrules, mixture, points


def _rat(token):
    return points.Point("rational", Fraction(token), token)


# ---------------------------------------------------------------------------
# the bank's rules
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [8, 16, 64])
def test_binomial_weights_are_exact_distributions(n):
    for beta in ("0", "0.07", "0.5", "0.9970689785771796", "1"):
        w = bankrules.binomial_weights(n, Fraction(beta))
        assert w.shape == (2 * n + 1,) and w.sum() == pytest.approx(1.0, abs=1e-12)
        exact = [bankrules.binom_pmf_exact(2 * n, m, Fraction(beta)) for m in range(2 * n + 1)]
        assert sum(exact) == 1 and np.allclose(w, [float(x) for x in exact], rtol=1e-12, atol=0)
        assert np.allclose(
            bankrules.binomial_pmf_rows(n, [float(beta)])[0], w, rtol=1e-9, atol=1e-300
        )
    assert bankrules.binom_pmf_exact(4, 5, Fraction(1, 2)) == 0


def test_coverage_sets_omit_at_most_the_tolerance():
    n = 16
    assert bankrules.coverage_set(n, "0") == [0] and bankrules.coverage_set(n, "1") == [2 * n]
    for beta in ("0.01", "0.3", "0.5", "0.77"):
        a = bankrules.coverage_set(n, beta)
        absent = sorted(set(range(2 * n + 1)) - set(a))
        delta, ok = bankrules.omitted_mass(n, Fraction(beta), absent, 1e-6)
        assert ok and delta <= 1e-6
        assert a == sorted(a) and bankrules.binomial_weights(n, Fraction(beta))[a].sum() >= 1 - 1e-6
    betas = np.sin(np.linspace(0, np.pi / 2, 33)) ** 2
    masks, omitted = bankrules.coverage_masks(n, betas)
    assert masks.shape == (33, 2 * n + 1) and (omitted <= 1e-6 + 1e-15).all()
    for i in (0, 7, 16, 32):
        assert [int(m) for m in np.flatnonzero(masks[i])] == bankrules.coverage_set(
            n, float(betas[i])
        )
    assert bankrules.omitted_mass(n, Fraction(1, 3), [])[0] == 0.0


def test_rate_tokens_are_exact():
    assert bankrules.p_token(Fraction(27, 200)) == "0.135" and bankrules.p_token(0.1) == "0.1"
    assert (
        bankrules.p_token(Fraction(1, 3)) == "1/3"
        and bankrules.p_token(1) == "1"
        and bankrules.p_token(0) == "0"
    )
    with pytest.raises(ValueError):
        bankrules.p_token(1.5)


def _coverage_cfg():
    return {
        "rates": {
            "coverage": {
                "half_width": "0.01",
                "step": "0.01",
                "fss_betas": [],
                "beta_range": ["0", "1"],
                "common_rates": "union",
                "table": {"8": {"0.1": ["0.1", "0.11"], "0.5": ["0.3", "0.31"]}},
                "targets": {"8": ["0.1", "0.5"]},
            }
        },
        "sampling": {"coverage_tolerance": "1e-6"},
        "sizes": [8],
    }


def test_rate_plan_unions_the_windows_of_the_targets_holding_m():
    rp = mixture.rate_plan(_coverage_cfg(), lambda x: x)
    low = bankrules.coverage_set(8, "0.1")
    assert 16 not in low  # m = 16 belongs to the coverage set of beta = 0.5 only
    assert mixture.stratum_rates(rp, 8, "m16", [16]) == ["0.3", "0.31"]
    assert mixture.stratum_rates(rp, 8, "m0", [0]) == ["0.1", "0.11", "0.3", "0.31"]
    # an anchor stratum runs the union over its graphs' m
    assert mixture.stratum_rates(rp, 8, "anchor0", [0, 16]) == ["0.1", "0.11", "0.3", "0.31"]


def test_rate_plan_refuses_bad_forms():
    cfg = _coverage_cfg()
    cfg["rates"]["coverage"]["common_rates"] = "some"
    with pytest.raises(ValueError):
        mixture.rate_plan(cfg, lambda x: x)


def test_rate_plan_reads_crossover_and_bands_files(tmp_path):
    cross = tmp_path / "cross.csv"
    cross.write_text("beta,8\n0,0.2\n0.5,0.3\n1,0.4\n", encoding="utf-8")
    bands = tmp_path / "bands.csv"
    bands.write_text("beta,lo_8,hi_8\n0,0.1,0.2\n0.5,0.2,0.3\n1,0.3,0.4\n", encoding="utf-8")
    cfg = _coverage_cfg()
    cov = cfg["rates"]["coverage"]
    del cov["table"]
    cov["crossover"] = {"csv": "cross.csv"}
    rp = mixture.rate_plan(cfg, lambda x: tmp_path / x)
    assert rp.p_half(8, Fraction(1, 2)) == pytest.approx(0.3)
    w = rp.window(8, Fraction(1, 2))
    assert w == [Fraction(i, 100) for i in (29, 30, 31)]
    cov["bands"] = {"edges": "bands.csv", "margin": "0", "t_min": ""}
    rp = mixture.rate_plan(cfg, lambda x: tmp_path / x)
    lo, hi = rp.edges(8, Fraction(1, 2))
    assert lo == pytest.approx(0.2) and hi == pytest.approx(0.3)
    assert rp.window(8, Fraction(1, 2))[0] == Fraction(20, 100) and rp.has_windows(8)
    cov["crossover"]["sha256"] = "0" * 64
    with pytest.raises(ValueError):
        mixture.rate_plan(cfg, lambda x: tmp_path / x)
    cov["crossover"]["sha256"] = None
    cov["bands"]["sha256"] = "0" * 64
    with pytest.raises(ValueError):
        mixture.rate_plan(cfg, lambda x: tmp_path / x)


# ---------------------------------------------------------------------------
# quotas, the allocation, the design of one size
# ---------------------------------------------------------------------------


def test_quotas_are_exact_ceilings_for_rational_anchors():
    n = 8
    anchors = [_rat("0.1"), _rat("0.5"), _rat("0.9")]
    N = [20, 33, 20]
    q = mixture.quotas(n, anchors, N)
    for m in range(2 * n + 1):
        s = sum(
            Fraction(Nj) * bankrules.binom_pmf_exact(2 * n, m, a.value)
            for Nj, a in zip(N, anchors, strict=True)
        )
        assert q[m] == math.ceil(s)
    assert min(q) >= 1 and sum(q) >= sum(N)


def test_quotas_with_theta_anchors_and_the_ambiguity_refusal():
    n = 8
    anchors = [_rat("0"), points.Point("theta", Fraction(1, 7)), _rat("1")]
    q = mixture.quotas(n, anchors, [10, 40, 10])
    assert len(q) == 2 * n + 1 and q[0] >= 10 and q[-1] >= 10 and sum(q) >= 60
    with pytest.raises(ValueError, match="too close to an integer"):
        mixture.quotas(n, [points.Point("theta", Fraction(1, 7))], [0])


def test_check_betas_pmf_rows_and_structural_ess():
    b = mixture.check_betas(9)
    assert b[0] == 0.0 and b[-1] == 1.0 and len(b) == 9 and (np.diff(b) > 0).all()
    P = mixture.pmf_rows(8, b)
    assert np.allclose(P.sum(axis=1), 1.0)
    ess_full = mixture.structural_ess(P, np.full(17, 4.0))
    assert np.allclose(ess_full, 4.0 / (P**2).sum(axis=1))
    records = np.full(17, 5.0)
    records[3] = 0.0
    ess = mixture.structural_ess(P, records)
    assert ess[0] > 0 and (ess[(P[:, 3] > 0)] == 0).all()


def test_the_allocation_reaches_the_ess_target():
    n = 8
    anchors = [_rat(b) for b in ("0", "0.25", "0.5", "0.75", "1")]
    out = mixture.optimize_allocation(n, [a.float for a in anchors], 6.0, 101)
    N = out["N"]
    assert len(N) == 5 and all(int(x) >= 0 for x in N)
    q = np.array(mixture.quotas(n, anchors, N), float)
    ess = mixture.structural_ess(mixture.pmf_rows(n, mixture.check_betas(101)), q)
    assert ess.min() >= 6.0 - 1e-9


def _cfg(**sampling):
    smp = {
        "allocation": {"table": {"8": [4, 6, 4]}},
        "anchor_graphs": {"share": 0.5},
        "ess_check_points": 101,
    }
    smp.update(sampling)
    return {"sampling": smp}


def _anchor_ms(n):
    def draw(pt, count):
        from sparsegf2.study import fastgraph

        return [fastgraph.draw(pt, n, g, 5)[1] for g in range(count)]

    return draw


def test_the_design_of_one_size_tops_up_the_quotas_with_fixed_m_graphs():
    n = 8
    anchors = [_rat("0.1"), _rat("0.5"), _rat("0.9")]
    d = mixture.design_size(_cfg(), n, anchors, _anchor_ms(n), lambda x: x)
    assert d["allocation"] == [4, 6, 4] and d["allocation_from"] == "table"
    assert d["anchor_graphs"] == [2, 3, 2]  # ceil(share * N_j)
    q, rec, top = d["quotas"], d["anchor_records"], d["fixed_m_graphs"]
    assert sum(rec) == 7 and all(f >= 0 for f in top)
    assert [r + f for r, f in zip(rec, top, strict=True)] == [
        max(a, b) for a, b in zip(q, rec, strict=True)
    ]
    assert d["graphs"] == sum(rec) + sum(top) and d["ess_min"] > 0
    assert len(d["anchor_ms"]) == 3 and [len(x) for x in d["anchor_ms"]] == [2, 3, 2]
    again = mixture.design_size(_cfg(), n, anchors, _anchor_ms(n), lambda x: x, stored=d)
    assert again == d


def test_the_design_takes_ess_target_allocation_and_anchor_tables_and_csv(tmp_path):
    n = 8
    anchors = [_rat("0"), _rat("0.5"), _rat("1")]
    smp = {
        "allocation": {"ess_target": 4},
        "anchor_graphs": {"table": {"8": [1, 2, 1]}},
        "ess_check_points": 41,
    }
    d = mixture.design_size({"sampling": smp}, n, anchors, _anchor_ms(n), lambda x: x)
    assert d["allocation_from"] == "ess_target 4" and d["anchor_graphs"] == [1, 2, 1]
    path = tmp_path / "anchors.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["j", "beta", "n8"])
        for j, (b, c) in enumerate((("0", 3), ("1/2", 4), ("1", 5))):
            w.writerow([j, b, c])
    assert mixture.anchor_counts_from_csv(path, n, anchors) == [3, 4, 5]
    assert mixture.anchor_counts_from_csv(
        path, n, [points.Point("theta", Fraction(1, 2) + Fraction(0))]
    ) == [4]
    with pytest.raises(ValueError):
        mixture.anchor_counts_from_csv(path, 16, anchors)
    with pytest.raises(ValueError):
        mixture.anchor_counts_from_csv(path, n, [_rat("0.3")])
    smp = {
        "allocation": {"table": {"8": [1, 1]}},
        "anchor_graphs": {"share": 1},
        "ess_check_points": 41,
    }
    with pytest.raises(ValueError, match="2 counts for 3 anchors"):
        mixture.design_size({"sampling": smp}, n, anchors, _anchor_ms(n), lambda x: x)
    smp = {
        "allocation": {"table": {"8": [1, 1, 1]}},
        "anchor_graphs": {"table": {"8": [1]}},
        "ess_check_points": 41,
    }
    with pytest.raises(ValueError, match="1 counts for 3 anchors"):
        mixture.design_size({"sampling": smp}, n, anchors, _anchor_ms(n), lambda x: x)
    smp = {
        "allocation": {"table": {"8": [1, 1, 1]}},
        "anchor_graphs": {"csv": "anchors.csv"},
        "ess_check_points": 41,
    }
    d = mixture.design_size({"sampling": smp}, n, anchors, _anchor_ms(n), lambda x: tmp_path / x)
    assert d["anchor_graphs"] == [3, 4, 5]


def test_rate_plan_mesh_explicit_and_fss_forms(tmp_path):
    cross = tmp_path / "cross.csv"
    cross.write_text("\n".join(["beta,8", "0,0.2", "0.5,0.3", "1,0.4", ""]), encoding="utf-8")
    cfg = _coverage_cfg()
    cov = cfg["rates"]["coverage"]
    del cov["table"], cov["targets"]
    cov["crossover"] = {"csv": "cross.csv"}
    cov["fss_betas"] = ["0.1", "0.5"]
    cov["explicit"] = {"8": {"anchor1": ["0.5"]}}
    rp = mixture.rate_plan(cfg, lambda x: tmp_path / x)
    mesh = mixture.stratum_rates(rp, 8, "m8", [8])  # the continuous domain, discretized in theta
    assert mesh == sorted(mesh, key=Fraction) and Fraction(mesh[0]) > 0 and Fraction(mesh[-1]) < 1
    low = mixture.stratum_rates(rp, 8, "m0", [0])
    high = mixture.stratum_rates(rp, 8, "m16", [16])
    assert Fraction(max(low)) < Fraction(max(high)) and set(low) != set(high)
    ex = mixture.stratum_rates(rp, 8, "anchor1", [8])
    assert "0.5" in ex and len(ex) < len(mesh)
    assert rp.selection_rates(8, "0.5") == rp.fss_rates(Fraction(1, 2))
    assert rp.selection_rates(8, "0.3") == rp.window(8, Fraction(3, 10))
    info = rp.describe()
    assert info["common_rates"] == "union" and set(info["fss"]) == {"0.1", "0.5"}
    cov["common_rates"] = "own"
    own = mixture.rate_plan(cfg, lambda x: tmp_path / x)
    assert mixture.stratum_rates(own, 8, "m8", [8])
    with pytest.raises(ValueError, match="no rate windows"):
        mixture.stratum_rates(
            mixture.rate_plan(_coverage_cfg() | {"sizes": [8]}, lambda x: x), 16, "m1", [1]
        )
    bare = _coverage_cfg()
    del bare["rates"]["coverage"]["table"], bare["rates"]["coverage"]["targets"]
    with pytest.raises(ValueError):
        mixture.rate_plan(bare, lambda x: x).p_half(8, 0.5)
