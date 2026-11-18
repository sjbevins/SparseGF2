"""Per-layer sums over trajectories (plain and mixture), against sums taken from the dense arrays."""

from types import SimpleNamespace

import numpy as np
import pytest
from _conditions import ALL, Cond, fresh, make_config, point, run

from sparsegf2.study import bankrules, derive, points, store


def _dense(cond: Cond, T: int):
    s = store.read(cond.folder, want_dcont=True, want_nlog=True)
    rows = len(s["g"])
    k = store.k_of(s["first_passage"], T)
    d = store.dcont_dense(s["dcont_row"], s["dcont_start"], s["dcont_value"], rows, T)
    nl = (
        store.runs_dense(s["nlog_row"], s["nlog_start"], s["nlog_value"], rows, T)
        if s["nlog"]
        else None
    )
    return s, k, d, nl


def test_plain_sums_equal_the_sums_of_the_dense_arrays(tmp_path):
    cfg = make_config(tmp_path, record=ALL[:3], depth=30)
    c = fresh(cfg, "1", "0.3", 6, 2)  # two circuits per graph: 12 rows
    run(c)
    sums = derive.load(tmp_path, c.folder, 16, 6, 2, need=("l_sum",))
    assert sums["cached"] is False and sums["weight"] == 12 and sums["rows"] == 12
    s, k, d, nl = _dense(c, 30)
    t = sums["t_max"]
    assert np.allclose(sums["alive"], (k[:, : t + 1] > 0).sum(axis=0))
    assert np.allclose(sums["k_sum"], k[:, : t + 1].sum(axis=0))
    assert np.allclose(sums["k_sq"], (k[:, : t + 1].astype(float) ** 2).sum(axis=0))
    assert "d_sum" not in sums and sums["dcont_cap"] == 2  # a capped distance has no mean
    assert np.allclose(sums["l_sum"], nl[:, : t + 1].sum(axis=0))
    assert np.allclose(sums["l_sq"], (nl[:, : t + 1].astype(float) ** 2).sum(axis=0))
    again = derive.load(tmp_path, c.folder, 16, 6, 2)
    assert again["cached"] is True and np.array_equal(again["k_sum"], sums["k_sum"])
    assert derive.at(again, "k_sum", 10).shape == (11,)
    with pytest.raises(store.Capped, match="its mean needs the full distance"):
        derive.at(again, "d_sum", 10)
    # fewer rows asked than stored: another key, and the sums of those rows only
    part = derive.load(tmp_path, c.folder, 16, 3, 1)
    assert part["weight"] == 3 and part["cached"] is False
    with pytest.raises(ValueError, match="of the 100 rows"):
        derive.compute(c.folder, 16, 10, 10)


def test_full_distance_sums_and_the_depth_beyond_the_last_known_layer(tmp_path):
    cfg = make_config(tmp_path, record=["k", "d_cont"], depth=60)
    c = fresh(cfg, "1", "0.4", 8)
    run(c)
    s, k, d, _ = _dense(c, 60)
    assert s["purified"].all(), (
        "rows must all purify within the depth for the sums to be constant after"
    )
    sums = derive.load(tmp_path, c.folder, 16, 8, 1)
    assert sums["constant_after"] is True and sums["t_max"] == int(s["to"].max())
    t = sums["t_max"]
    assert np.allclose(sums["d_sum"], d[:, : t + 1].sum(axis=0))
    assert np.allclose(sums["d_sq"], (d[:, : t + 1].astype(float) ** 2).sum(axis=0))
    assert "l_sum" not in sums
    deeper = derive.at(sums, "k_sum", t + 7)
    assert len(deeper) == t + 8 and np.all(deeper[t:] == sums["k_sum"][-1])
    with pytest.raises(ValueError, match="ell .N_log. is not stored"):
        derive.at(sums, "l_sum", 5)


def test_the_sums_stop_where_every_row_is_known(tmp_path):
    cfg = make_config(tmp_path, record=["k", "d_cont"], depth=8)
    c = fresh(cfg, "0", "0.05", 4)  # beta = 0, low rate: nothing purifies by layer 8
    run(c)
    sums = derive.load(tmp_path, c.folder, 16, 4, 1)
    assert sums["constant_after"] is False and sums["t_max"] == 8 and len(sums["k_sum"]) == 9
    with pytest.raises(ValueError, match="known only to layer 8 < 12"):
        derive.at(sums, "k_sum", 12)


def test_weights_leave_out_rows_and_scale_the_rest(tmp_path):
    cfg = make_config(tmp_path, record=ALL[:3], depth=30)
    c = fresh(cfg, "1", "0.3", 6)
    run(c)
    data = store.read(c.folder, want_dcont=True, want_nlog=True)
    w = np.array([0.0, 2.0, 0.5, 0.0, 1.0, 1.0])
    sums = derive.weighted(data, 16, w)
    _, k, _, nl = _dense(c, 30)
    keep = w > 0
    t = sums["t_max"]
    assert sums["rows"] == 4 and sums["weight"] == w.sum()
    assert np.allclose(sums["k_sum"], (w[keep, None] * k[keep][:, : t + 1]).sum(axis=0))
    assert np.allclose(sums["l_sum"], (w[keep, None] * nl[keep][:, : t + 1]).sum(axis=0))
    assert derive.key_of(c.folder, 6, 1) != derive.key_of(c.folder, 5, 1)


# mixture sums --------------------------------------------------------------------------------------------------


def _mixture(tmp_path, ms=(14, 16, 18), graphs=2, circuits=2):
    cfg = make_config(tmp_path, record=ALL[:3], depth=30)
    cfg["circuit"]["circuits_per_graph"] = circuits
    n = 16
    counts = [0] * (2 * n + 1)
    for m in ms:
        counts[m] = graphs
    design = {
        "anchor_records": [0] * (2 * n + 1),
        "fixed_m_graphs": counts,
        "anchor_graphs": [0, 0],
        "anchor_ms": [[], []],
    }
    conds = {}
    for m in ms:
        st = points.FixedM(m)
        rows = [(g, c) for g in range(graphs) for c in range(circuits)]
        cond = Cond(cfg, st, n, "0.3", 30, new_rows=rows, target=rows)
        run(cond)
        conds[st.key] = cond
    plan = SimpleNamespace(
        designs={n: design},
        cfg=cfg | {"sampling": {"coverage_tolerance": "1e-6"}},
        points=[point("0"), point("1")],
        data=tmp_path,
        condition=lambda n, key, p: conds[key],
    )
    return plan, conds, design


def test_mixture_sums_reweight_the_strata(tmp_path):
    plan, conds, design = _mixture(tmp_path)
    target = point("0.5")
    A, wm, strata = derive.mixture_parts(plan, 16, target)
    pi = bankrules.binomial_pmf_rows(16, [0.5])[0]
    Z = sum(pi[m] for m in A)
    assert sorted(wm) == [14, 16, 18] and sorted(A) == sorted(set(A)) and set(wm) <= set(A)
    assert all(abs(wm[m] - pi[m] / (2 * Z)) < 1e-15 for m in wm)
    assert [st.key for st, _ in strata] == ["m14", "m16", "m18"] and all(
        len(gm) == 2 for _, gm in strata
    )
    sums = derive.mixture_load(plan, 16, target, "0.3", 30, need=("l_sum",))
    assert sums["cached"] is False and sums["t_max"] == 30 and sums["constant_after"] is False
    expected_k, expected_l, weight = 0.0, 0.0, 0.0
    for m, cond in zip((14, 16, 18), conds.values(), strict=True):
        _, k, _, nl = _dense(cond, 30)
        expected_k = expected_k + wm[m] / 2 * k.sum(axis=0)
        expected_l = expected_l + wm[m] / 2 * nl.sum(axis=0)
        weight += wm[m] / 2 * len(k)
    assert np.allclose(sums["k_sum"], expected_k) and np.allclose(sums["l_sum"], expected_l)
    assert abs(sums["weight"] - weight) < 1e-12 and sums["rows"] == 12
    reads: dict = {}
    again = derive.mixture_load(plan, 16, target, "0.3", 30, cache_reads=reads, need=("l_sum",))
    assert again["cached"] is True and np.allclose(again["k_sum"], sums["k_sum"])
    assert derive.mixture_key(plan, 16, target, "0.3") == derive.mixture_key(
        plan, 16, target, "0.3"
    )
    # another beta: another cache file, and the strata's folders are read once through cache_reads
    other = derive.mixture_load(plan, 16, point("0.45"), "0.3", 30, cache_reads=reads)
    assert other["cached"] is False and len(reads) == 3
    assert not np.allclose(other["k_sum"], sums["k_sum"])


def test_a_rational_anchor_target_reads_the_anchor_strata(tmp_path):
    cfg = make_config(tmp_path, record=["k"], depth=10)
    n = 16
    ms = [3, 0, 3]  # attempts of anchor 0 (beta = 0.1)'s three graphs; graph 1 has none
    design = {
        "anchor_records": [1, 0, 0, 2] + [0] * (2 * n - 3),
        "fixed_m_graphs": [0] * (2 * n + 1),
        "anchor_graphs": [3, 0],
        "anchor_ms": [ms, []],
    }
    plan = SimpleNamespace(
        designs={n: design},
        cfg=cfg | {"sampling": {"coverage_tolerance": "1e-6"}},
        points=[point("0.1"), point("1")],
        data=tmp_path,
    )
    A, wm, strata = derive.mixture_parts(plan, n, point("0.1"))
    assert 3 in A and wm.keys() <= set(A) and [st.key for st, _ in strata] == ["0.1"]
    assert strata[0][1] == {g: m for g, m in enumerate(ms) if m in wm} and set(wm) == {0, 3}
