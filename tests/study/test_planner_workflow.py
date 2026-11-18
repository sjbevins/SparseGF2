"""The planner on small surveys: every way a config can grow gives exactly what a fresh run gives.

A data folder grown step by step (a larger depth, more graphs, a new observable) is compared, condition by condition
and row by row, with a folder simulated in one go from the final config: first passages, final layers, the contiguous
distance at every layer, and the derived per-layer sums. Also the mixture designs, which need the planner.
"""

import copy
import json

import numpy as np
import pytest

from sparsegf2.study import bankrules, derive, planner, points, simulate, store
from sparsegf2.study import config as config_mod
from sparsegf2.study import engine as engine_mod

BASE = {
    "study": "workflow-test",
    "betas": {"list": ["0", "1"]},
    "sampling": {"mode": "direct", "graphs_per_beta": 4},
    "sizes": [16],
    "rates": {"list": ["0.08", "0.2", "0.35"]},
    "depth": {"scaling": "n", "coefficient": 4},
    "record": ["k", "d_cont"],
    "plots": [{"name": "k", "quantity": "k/n"}, {"name": "d", "quantity": "d_cont/n"}],
}


def _config(tmp_path, data: str, **changes) -> dict:
    raw = copy.deepcopy(BASE) | {"location": {"data": data}}
    for k, v in changes.items():
        raw[k] = v
    path = tmp_path / f"config-{data}.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return config_mod.load(path)


def _run(cfg) -> planner.Plan:
    plan = planner.make(cfg)
    assert not plan.problems
    eng = engine_mod.record()
    planner.write_study(plan, eng)
    for c in plan.conditions:
        if not c.done:
            simulate.execute(cfg, c, eng, threads=2)
    return plan


def _rows(folder, T):
    s = store.read(folder, want_dcont=True)
    dense = store.dcont_dense(s["dcont_row"], s["dcont_start"], s["dcont_value"], len(s["g"]), T)
    return {
        (int(g), int(c)): (
            s["first_passage"][i].tolist(),
            int(s["final_layer"][i]),
            dense[i].tolist(),
        )
        for i, (g, c) in enumerate(zip(s["g"], s["c"], strict=True))
    }


def _same(cfg_a, cfg_b) -> None:
    pa, pb = planner.make(cfg_a), planner.make(cfg_b)
    assert all(c.done for c in pa.conditions) and all(c.done for c in pb.conditions)
    for ca in pa.conditions:
        cb = pb.condition(ca.n, ca.stratum.key, ca.p)
        assert _rows(ca.folder, ca.T) == _rows(cb.folder, cb.T), ca.describe()
        G = len(ca.target)
        sa = derive.load(pa.data, ca.folder, ca.n, G, 1)
        sb = derive.load(pb.data, cb.folder, cb.n, G, 1)
        for name in ("alive", "k_sum", "k_sq", "d_sum", "d_sq"):
            assert np.array_equal(derive.at(sa, name, ca.T), derive.at(sb, name, cb.T)), (
                ca.describe(),
                name,
            )


def test_the_plan_lists_every_condition_with_its_work(tmp_path):
    cfg = _config(tmp_path, "a")
    plan = planner.make(cfg)
    assert len(plan.conditions) == 2 * 3 and not plan.problems
    assert all(
        c.actions == ["new"] and c.stored == 0 and len(c.target) == 4 for c in plan.conditions
    )
    assert plan.depth[16] == 64 and plan.horizon(16, "0") == 64 and plan.stored_study is None
    s = planner.summary(plan)
    assert (
        s["by_work"]["new"] == 6
        and s["trajectories_to_simulate"] == 24
        and s["engines_stored"] == []
    )
    assert planner.make(cfg, scan=False).conditions[0].new_rows == plan.conditions[0].target
    folder = planner.write(plan)
    assert (folder / "conditions.json").exists() and (folder / "rates.json").exists()
    assert json.loads((folder / "depth.json").read_text(encoding="utf-8"))["T"] == {"16": 64}
    planner.write_study(plan, engine_mod.record())
    study = json.loads((folder / "study.json").read_text(encoding="utf-8"))
    assert study["engine"]["id"] == engine_mod.ENGINE_ID and study["study"] == "workflow-test"
    # the identity is written once, at the first run
    planner.write_study(plan, {"id": "other"})
    again = json.loads((folder / "study.json").read_text(encoding="utf-8"))
    assert again["engine"]["id"] == engine_mod.ENGINE_ID


def test_rates_from_tables_windows_and_bands(tmp_path):
    (tmp_path / "centers.csv").write_text("n,beta,center\n16,0,0.2\n16,1,0.3\n", encoding="utf-8")
    (tmp_path / "edges.csv").write_text(
        "n,beta,low,high\n16,0,0.1,0.2\n16,1,0.2,0.3\n", encoding="utf-8"
    )
    window = {
        "window": {
            "centers": "centers.csv",
            "half_width": "0.05",
            "step": "0.05",
            "floor": "0.05",
            "ceiling": "0.9",
        }
    }
    plan = planner.make(_config(tmp_path, "w", rates=window), scan=False)
    assert plan.rates[(16, "0")] == ["0.15", "0.2", "0.25"]
    assert plan.rates[(16, "1")] == ["0.25", "0.3", "0.35"]
    bands = {"bands": {"edges": "edges.csv", "step": "0.05"}}
    plan = planner.make(_config(tmp_path, "b", rates=bands), scan=False)
    assert plan.rates[(16, "0")] == ["0.1", "0.15", "0.2"]
    assert plan.rates[(16, "1")] == ["0.2", "0.25", "0.3"]
    table = {"table": {"16": {"1": {"list": ["0.4"]}}, "default": {"list": ["0.1", "0.2"]}}}
    plan = planner.make(_config(tmp_path, "t", rates=table), scan=False)
    assert plan.rates[(16, "1")] == ["0.4"] and plan.rates[(16, "0")] == ["0.1", "0.2"]
    folder = planner.write(plan)
    assert (
        json.loads((folder / "rates.json").read_text(encoding="utf-8"))["inputs"]["tables"] is None
    )
    plan = planner.make(_config(tmp_path, "w", rates=window), scan=False)
    folder = planner.write(plan)
    sha = json.loads((folder / "rates.json").read_text(encoding="utf-8"))["inputs"]["tables"]
    assert isinstance(sha, str) and len(sha) == 64
    wrong = {"window": window["window"] | {"centers": "edges.csv"}}
    with pytest.raises(ValueError, match="needs the columns"):
        planner.make(_config(tmp_path, "x", rates=wrong), scan=False)
    (tmp_path / "gap.csv").write_text("n,beta,center\n16,0,0.2\n16,0.5,0.3\n", encoding="utf-8")
    gap = {"window": window["window"] | {"centers": "gap.csv"}}
    with pytest.raises(ValueError, match="no center for n=16"):
        planner.make(_config(tmp_path, "g", rates=gap), scan=False)


def test_the_derived_sums_equal_the_per_layer_values(tmp_path):
    cfg = _config(tmp_path, "a")
    plan = _run(cfg)
    for c in plan.conditions:
        s = store.read(c.folder, want_dcont=True)
        k = store.k_of(s["first_passage"], c.T)
        d = store.dcont_dense(
            s["dcont_row"], s["dcont_start"], s["dcont_value"], len(s["g"]), c.T
        ).astype(float)
        sums = derive.load(plan.data, c.folder, c.n, len(c.target), 1)
        assert np.array_equal(derive.at(sums, "k_sum", c.T), k.sum(axis=0))
        assert np.array_equal(derive.at(sums, "alive", c.T), (k > 0).sum(axis=0))
        assert np.array_equal(derive.at(sums, "d_sum", c.T), d.sum(axis=0))
        assert np.all(d[k == 0] == 0) and np.all(d[k > 0] >= 1)


def test_a_larger_depth_and_more_graphs_give_a_fresh_runs_trajectories(tmp_path):
    _run(_config(tmp_path, "grown"))  # 4 graphs, T = 4n
    deeper = {"scaling": "n", "coefficient": 10}
    plan = planner.make(_config(tmp_path, "grown", depth=deeper))
    assert {a for c in plan.conditions for a in c.actions} == {
        "extend"
    }  # only unpurified rows continue
    assert all(c.rows_to_simulate < len(c.target) for c in plan.conditions if c.p == "0.35")
    _run(_config(tmp_path, "grown", depth=deeper))
    more = {"mode": "direct", "graphs_per_beta": 7}
    deepest = {"scaling": "n", "coefficient": 16}
    plan = planner.make(_config(tmp_path, "grown", depth=deepest, sampling=more))
    assert "rows" in {a for c in plan.conditions for a in c.actions}
    _run(_config(tmp_path, "grown", depth=deepest, sampling=more))
    _run(_config(tmp_path, "fresh", depth=deepest, sampling=more))
    _same(
        _config(tmp_path, "grown", depth=deepest, sampling=more),
        _config(tmp_path, "fresh", depth=deepest, sampling=more),
    )


def test_adding_d_cont_reruns_and_matches_a_fresh_run(tmp_path):
    _run(_config(tmp_path, "konly", record=["k"], plots=[{"name": "k", "quantity": "k/n"}]))
    plan = planner.make(_config(tmp_path, "konly"))
    assert all(c.actions == ["rerecord"] for c in plan.conditions)
    assert all(c.rows_to_simulate == len(c.target) for c in plan.conditions)
    _run(_config(tmp_path, "konly"))
    _run(_config(tmp_path, "fresh"))
    _same(_config(tmp_path, "konly"), _config(tmp_path, "fresh"))


def test_a_smaller_depth_or_fewer_graphs_needs_no_simulation(tmp_path):
    _run(_config(tmp_path, "a"))
    small = {
        "depth": {"scaling": "n", "coefficient": 2},
        "sampling": {"mode": "direct", "graphs_per_beta": 2},
    }
    plan = planner.make(_config(tmp_path, "a", **small))
    assert all(c.done for c in plan.conditions)
    _run(_config(tmp_path, "b", **small))
    pb = planner.make(_config(tmp_path, "b", **small))
    for ca in plan.conditions:
        cb = pb.condition(ca.n, ca.stratum.key, ca.p)
        sa = derive.load(plan.data, ca.folder, 16, 2, 1)
        sb = derive.load(pb.data, cb.folder, 16, 2, 1)
        for name in ("k_sum", "d_sum"):
            assert np.array_equal(derive.at(sa, name, ca.T), derive.at(sb, name, cb.T))


def test_a_changed_seed_or_circuit_is_refused(tmp_path):
    _run(_config(tmp_path, "a"))
    seeds = dict(config_mod.DEFAULTS["seeds"], circuit=1)
    plan = planner.make(_config(tmp_path, "a", seeds=seeds))
    assert len(plan.problems) == 1 and '"seeds"' in plan.problems[0]
    assert "location.data" in plan.problems[0]
    plan = planner.make(_config(tmp_path, "a", circuit={"periodic": False}))
    assert len(plan.problems) == 1 and '"circuit"' in plan.problems[0]
    plan = planner.make(_config(tmp_path, "a", circuit={"circuits_per_graph": 2}))
    assert not plan.problems  # more circuits per graph are more rows, not another identity
    assert {a for c in plan.conditions for a in c.actions} == {"rows"}


# ---------------------------------------------------------------------------
# a small mixture study
# ---------------------------------------------------------------------------


def _small(tmp_path) -> dict:
    raw = {
        "study": "mixture-test",
        "location": {"data": "data"},
        "betas": {"theta_grid": {"count": 5}},
        "sampling": {
            "mode": "mixture",
            "allocation": {"ess_target": 6},
            "anchor_graphs": {"share": 0.5},
            "ess_check_points": 401,
        },
        "sizes": [8],
        "rates": {"list": ["0.1", "0.3"]},
        "depth": {"scaling": "n", "coefficient": 4},
        "record": ["k", "d_cont"],
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return config_mod.load(path)


def test_a_small_mixture_design(tmp_path):
    cfg = _small(tmp_path)
    plan = planner.make(cfg)
    d = plan.designs[8]
    assert [p.kind for p in plan.points] == ["rational", "theta", "rational", "theta", "rational"]
    assert d["ess_min"] >= 6 and all(q >= 1 for q in d["quotas"])
    assert [max(q, r) for q, r in zip(d["quotas"], d["anchor_records"], strict=True)] == [
        r + f for r, f in zip(d["anchor_records"], d["fixed_m_graphs"], strict=True)
    ]
    assert d["anchor_graphs"] == [int(np.ceil(0.5 * N - 1e-9)) for N in d["allocation"]]
    kinds = {c.stratum.kind for c in plan.conditions}
    assert kinds == {"rational", "theta", "fixed_m"}
    assert plan.mixture and set(plan.targets) == {(8, p.key) for p in plan.points}
    folder = planner.write(plan)
    assert json.loads((folder / "mixture.json").read_text(encoding="utf-8"))["sizes"]["8"]
    # a design is stored, and reused while its inputs are unchanged
    again = planner.make(cfg)
    assert again.designs[8]["allocation"] == d["allocation"]
    assert again.designs[8]["quotas"] == d["quotas"]


def test_the_mixture_means_follow_protocol_v3(tmp_path):
    cfg = _small(tmp_path)
    plan = planner.make(cfg)
    eng = engine_mod.record()
    planner.write(plan)
    planner.write_study(plan, eng)
    for c in plan.conditions:
        simulate.execute(cfg, c, eng, threads=2)
    plan = planner.make(cfg)
    assert all(c.done for c in plan.conditions)
    n, T, d = 8, plan.depth[8], plan.designs[8]
    for pt in plan.points:
        for p in ("0.1", "0.3"):
            A = bankrules.coverage_set(n, pt.value if pt.kind == "rational" else pt.float, 1e-6)
            pi = (
                bankrules.binomial_pmf_rows(n, [pt.float])[0]
                if pt.kind == "theta"
                else bankrules.binomial_weights(n, pt.value)
            )
            # every graph of the design with its count m, and its k(t)
            per_m: dict = {}
            for st in [*plan.points, *[points.FixedM(m) for m in range(2 * n + 1)]]:
                if (n, st.key, p) not in plan._index:
                    continue
                c = plan.condition(n, st.key, p)
                s = store.read(c.folder)
                k = store.k_of(s["first_passage"], T)
                ms = (
                    d["anchor_ms"][plan.points.index(st)]
                    if st.kind != "fixed_m"
                    else [st.m] * len(s["g"])
                )
                for i, g in enumerate(s["g"]):
                    per_m.setdefault(ms[int(g)], []).append(k[i])
            Z = sum(pi[m] for m in A)
            want = sum(pi[m] * np.mean(per_m[m], axis=0) for m in A) / Z
            sums = derive.mixture_load(plan, n, pt, p, T)
            assert sums["weight"] == pytest.approx(1.0)
            assert np.allclose(derive.at(sums, "k_sum", T), want, rtol=1e-12, atol=1e-12), (
                pt.key,
                p,
            )
