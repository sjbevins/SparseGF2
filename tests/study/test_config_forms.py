"""The study config's forms and their problems: sampling, sizes, rates, depth, circuit, record, stop rule, seeds, run,
selections and the entries of analyses and graph analyses. Each error test names the key; accept tests check the
filled-in result."""

import copy
import json

import pytest

from sparsegf2.study import points
from sparsegf2.study.config import (
    ConfigError,
    active,
    check,
    depth,
    gates_per_layer,
    load,
    rate_set,
    site_depths,
    stop_rule,
)

BASE = {
    "study": "forms",
    "betas": {"list": ["0", "1"]},
    "sizes": [64, 128],
    "rates": {"from": "0.1", "to": "0.3", "step": "0.1"},
    "record": ["k", "d_cont"],
}
TABLE = {"table": {"0": {"64": 10, "128": 20}, "1": {"64": 30, "128": 40}}}


def build(**top):
    raw = copy.deepcopy(BASE)
    raw.update(copy.deepcopy(top))
    return raw


def problems(raw, base=None):
    with pytest.raises(ConfigError) as e:
        check(raw, base=base)
    assert e.value.problems and str(len(e.value.problems)) in str(e.value)
    return "\n".join(e.value.problems)


@pytest.mark.parametrize(
    "top,text",
    [
        ({"study": 3}, '"study" must be a string'),
        ({"study": "a b"}, '"study" must be a folder name'),
        ({"location": 3}, '"location" must be an object'),
        ({"location": {"data": ""}}, '"location.data" must be a path string'),
        ({"location": {"dta": "x"}}, 'did you mean "data"?'),
        ({"graphs": 3}, '"graphs" must be an object'),
        ({"graphs": {"law": "x", "k": 4}}, '"graphs.law": only'),
        ({"graphs": {"law": "ws-range2-vertex-major/2", "k": 6}}, '"graphs.k": only 4'),
        ({"betas": 3}, '"betas" must be an object with one key'),
        ({"betas": {"list": []}}, '"betas.list" must be a non-empty list'),
        ({"betas": {"list": ["0", "0"]}}, '"betas.list" repeats a value'),
        ({"betas": {"list": ["2"]}}, "is outside [0, 1]"),
        ({"betas": {"theta_grid": 3}}, '"betas.theta_grid" must be an object'),
        ({"betas": {"theta_grid": {"count": 1}}}, "betas.theta_grid.count must be an integer >= 2"),
        (
            {"betas": {"theta_grid": {"count": 5, "indices": [9]}}},
            '"betas.theta_grid.indices" must list grid indices 0..4',
        ),
        ({"sampling": 3}, '"sampling" must be an object'),
        ({"sampling": {"mode": "weird"}}, '"sampling.mode" must be "direct" or "mixture"'),
        (
            {"sampling": {"mode": "direct", "graphs_per_beta": {"x": 5}}},
            '"sampling.graphs_per_beta" keys must be sizes',
        ),
        (
            {"sampling": {"mode": "direct", "graphs_per_beta": 0}},
            "sampling.graphs_per_beta must be",
        ),
        ({"sizes": []}, '"sizes" must be a non-empty list'),
        ({"sizes": [4]}, "sizes[0] must be an integer >= 8"),
        ({"sizes": [64, 64]}, '"sizes" repeats a value'),
        ({"sizes": [{"n": 64, "enabled": False}]}, '"sizes": every size is switched off'),
        ({"sizes": [{"m": 64}]}, 'must be a value or {"n": ..., "enabled": true or false}'),
        ({"sizes": [{"n": 64, "enabled": "yes"}]}, '"sizes[0].enabled" must be true or false'),
        ({"depth": 0}, '"depth" must be a number of layers >= 1'),
        ({"depth": "n"}, '"depth" must be {"scaling"'),
        (
            {"depth": {"scaling": "n", "coefficient": True}},
            '"depth.coefficient" must be a positive',
        ),
        ({"depth": {"scaling": "n", "coefficient": "x"}}, '"depth.coefficient" must be a positive'),
        ({"circuit": 3}, '"circuit" must be an object'),
        ({"circuit": {"picture": "none"}}, '"circuit.picture": only "purification"'),
        ({"circuit": {"schedule": "x"}}, '"circuit.schedule" must be one of'),
        ({"circuit": {"gates_per_layer": 0}}, '"circuit.gates_per_layer" must be one of'),
        ({"circuit": {"periodic": 1}}, '"circuit.periodic" must be true or false'),
        ({"circuit": {"circuits_per_graph": 0}}, "circuit.circuits_per_graph must be"),
        ({"record": []}, '"record" must be a non-empty list'),
        ({"record": ["d_cont"]}, '"record" must include "k"'),
        ({"record": ["k", "k"]}, '"record" repeats an observable'),
        ({"record": ["k", "d_cnt"]}, 'unknown observable "d_cnt"; did you mean "d_cont"?'),
        ({"record": ["k", "qq"]}, 'unknown observable "qq"; recordable: ['),
        (
            {"record": ["k", {"name": "x", "enabled": False}]},
            'unknown observable "x" (switched off)',
        ),
        (
            {"record": ["k", {"name": "N_log", "cap": 3}]},
            '"record[1].cap": only "d_cont" takes a cap',
        ),
        ({"record": ["k", {"name": "d_cont", "cap": 1}]}, "record[1].cap must be an integer >= 2"),
        ({"record": ["k", "site_information"]}, '"site_information" needs the depths'),
        ({"record": ["k", {"name": "site_information"}]}, '"site_information" needs "depths"'),
        (
            {"record": ["k", {"name": "d_cont", "depths": [8]}]},
            '"record[1].depths": only "site_information" takes depths',
        ),
        (
            {"record": ["k", {"name": "site_information", "depths": []}]},
            "must be a non-empty list of layers",
        ),
        (
            {"record": ["k", {"name": "site_information", "depths": [8, 8]}]},
            '"record[1].depths" repeats a layer',
        ),
        (
            {"record": ["k", {"name": "site_information", "depths": 5}]},
            "must be a list of layers, such as [8, 16, 32], or per size",
        ),
        (
            {"record": ["k", {"name": "site_information", "depths": {"099": [8], "default": [1]}}]},
            'key "099" is not a size',
        ),
        (
            {"record": ["k", {"name": "site_information", "depths": {"64": [8]}}]},
            "gives no depths for n = 128",
        ),
        ({"seeds": 3}, '"seeds" must be an object'),
        ({"seeds": {"graph": -1}}, "seeds.graph must be an integer >= 0"),
        ({"seeds": {"graf": 1}}, 'did you mean "graph"?'),
        ({"run": 3}, '"run" must be an object'),
        ({"run": {"threads": "many"}}, '"run.threads" must be "auto", "all" or a number'),
        ({"run": {"threads": 0}}, "run.threads must be an integer >= 1"),
        ({"run": {"chunk": 0}}, "run.chunk must be an integer >= 1"),
        ({"plots": 3}, '"plots" must be a list'),
        ({"analyses": 3}, '"analyses" must be a list'),
        ({"graph_analyses": 3}, '"graph_analyses" must be a list'),
    ],
)
def test_problems_name_the_key(top, text):
    assert text in problems(build(**top))


def test_circuit_stop_rule():
    base = build(record=["k", {"name": "d_cont", "cap": 3}])
    ok = check(dict(base, circuit={"stop_at_distance": {"at_least": 3, "not_before": 5}}))
    assert ok["circuit"]["stop_at_distance"] == {"at_least": 3, "not_before": 5}
    assert ok["dcont_cap"] == 3 and ok["record"] == ["k", "d_cont"]
    assert '"at_least": 2' in problems(build(circuit={"stop_at_distance": 3}))
    assert "at_least must be an integer >= 2" in problems(
        build(circuit={"stop_at_distance": {"at_least": 1}})
    )
    assert "reads d_cont at every layer" in problems(
        build(record=["k"], circuit={"stop_at_distance": {}})
    )
    msg = problems(dict(base, circuit={"stop_at_distance": {"at_least": 4}}))
    assert '"record" caps d_cont at 3' in msg and "raise the cap to at least 4" in msg
    assert 'not_before" must be a number of layers >= 0' in problems(
        build(circuit={"stop_at_distance": {"not_before": -1}})
    )
    assert 'unknown key "circuit.stop_at_distance.stop"' in problems(
        build(circuit={"stop_at_distance": {"stop": 1}})
    )
    # the rule defaults to at_least 2, not_before 0; stop_rule reads it per size and beta
    c = check(
        build(circuit={"stop_at_distance": {"not_before": {"scaling": "n", "coefficient": 2}}})
    )
    pt = points.points_of(c)[0]
    assert stop_rule(c, 64, pt) == {"at_least": 2, "not_before": 128}
    assert stop_rule(check(build()), 64, pt) is None


def test_site_information_depths_and_readers():
    rec = ["k", {"name": "site_information", "depths": [16, 8]}]
    c = check(build(record=rec))
    assert c["record"] == ["k", "site_information"] and c["site_depths"] == [16, 8]
    assert site_depths(c, 64) == (8, 16)
    per = {"64": [4], "default": [2, 1]}
    c = check(build(record=["k", {"name": "site_information", "depths": per}]))
    assert site_depths(c, 64) == (4,) and site_depths(c, 128) == (1, 2)
    assert site_depths(check(build()), 64) == ()
    # a key for a size the config does not run is unused (a config shrinks by deleting sizes)
    wider = {"64": [4], "128": [2], "4096": [8]}
    c = check(build(record=["k", {"name": "site_information", "depths": wider}]))
    assert site_depths(c, 64) == (4,) and site_depths(c, 128) == (2,)
    off = check(build(record=["k", {"name": "site_information", "depths": [8], "enabled": False}]))
    assert off["record_off"] == ["site_information"] and "site_depths" not in off
    switched = check(build(record=["k", {"name": "site_information", "enabled": False}]))
    assert switched["record"] == ["k"]


def test_sampling_forms():
    assert check(build(sampling={"mode": "direct", "graphs_per_beta": {"64": 5, "128": 6}}))
    raw = build(betas={"theta_grid": {"count": 5}}, sampling={"mode": "mixture"})
    assert check(raw)["sampling"]["mode"] == "mixture"
    table = {"table": {"64": [1, 2], "128": [3, 4]}}
    assert check(dict(raw, sampling={"mode": "mixture", "allocation": table}))
    assert check(dict(raw, sampling={"mode": "mixture", "anchor_graphs": table}))
    cases = [
        ({"allocation": {"x": 1}}, '"sampling.allocation" must be {"ess_target"'),
        ({"allocation": {"ess_target": 0}}, "sampling.allocation.ess_target must be"),
        (
            {"allocation": {"table": {"64": [1, -2], "128": [1]}}},
            'allocation.table.64" must be a list',
        ),
        (
            {"anchor_graphs": {"share": 2}},
            '"sampling.anchor_graphs.share" must be a number in (0, 1]',
        ),
        ({"anchor_graphs": {"nope": 1}}, '"sampling.anchor_graphs" must be {"share"'),
        ({"anchor_graphs": {"csv": "missing.csv"}}, "missing.csv"),
        ({"anchor_graphs": {"table": {"64": [1]}}}, "must have one entry per size"),
        ({"coverage_tolerance": "2"}, '"sampling.coverage_tolerance" must be a number in (0, 1)'),
        (
            {"coverage_tolerance": 1e-6},
            '"sampling.coverage_tolerance" must be a number in (0, 1)',
        ),
        ({"ess_check_points": 2}, "sampling.ess_check_points must be an integer >= 3"),
    ]
    for given, text in cases:
        assert text in problems(dict(raw, sampling={"mode": "mixture", **given}))
    assert "gives depths per beta, which the strata of a mixture design do not have" in problems(
        dict(raw, depth=TABLE)
    )


def test_a_mixture_csv_that_exists_is_accepted(tmp_path):
    (tmp_path / "anchors.csv").write_text("beta,n64\n0,1\n", encoding="utf-8")
    raw = build(betas={"theta_grid": {"count": 5}})
    raw["sampling"] = {"mode": "mixture", "anchor_graphs": {"csv": "anchors.csv"}}
    assert check(raw, base=tmp_path)["sampling"]["anchor_graphs"] == {"csv": "anchors.csv"}
    raw["sampling"]["anchor_graphs"] = {"csv": "anchors.txt"}
    assert "must be the path of a CSV file" in problems(raw, base=tmp_path)


def test_rate_set_forms_and_problems():
    assert check(build(rates={"list": ["0.1", "0.2"]}))
    for rates, text in [
        (3, '"rates" must be an object'),
        ({}, "got an empty object"),
        ({"frm": "0.1"}, '"frm" (did you mean "from"?)'),
        ({"list": []}, '"rates.list" must be a non-empty list'),
        ({"list": ["0.1", "0.1"]}, '"rates.list" repeats a rate'),
        ({"from": "0.3", "to": "0.1", "step": "0.1"}, '"from" must not exceed "to"'),
        ({"from": "0.1", "to": "0.3", "step": "0.1", "x": 1}, 'unknown key "rates.x"'),
        ({"ranges": []}, '"rates.ranges" must be a non-empty list'),
        ({"ranges": [3]}, '"rates.ranges[0]" must be {"from", "to", "step"}'),
        (
            {"ranges": [{"from": "0.1", "to": "0.2", "step": "0.1", "enabled": 2}]},
            '"rates.ranges[0].enabled" must be true or false',
        ),
        (
            {"ranges": [{"from": "0.1", "to": "0.2", "step": "0.1", "enabled": False}]},
            "every range is switched off",
        ),
    ]:
        assert text in problems(build(rates=rates))


def test_rates_per_size_and_beta_forms(tmp_path):
    (tmp_path / "c.csv").write_text("x\n", encoding="utf-8")
    rs = {"from": "0.1", "to": "0.2", "step": "0.1"}
    table = {"table": {"default": rs, "64": {"0": rs, "t1-5": {"list": ["0.1"]}}}}
    assert check(build(rates=table), base=tmp_path)["rates"] == table
    window = {"window": {"centers": "c.csv", "half_width": "0.1", "step": "0.05"}}
    c = check(build(rates=window), base=tmp_path)
    assert c["rates"]["window"]["floor"] == "0.005" and c["rates"]["window"]["ceiling"] == "1"
    assert check(build(rates={"bands": {"edges": "c.csv", "step": "0.01"}}), base=tmp_path)
    for rates, text in [
        ({"table": {"64": {}}}, '"rates.table" must have a "default"'),
        ({"table": {"default": rs, "x": {}}}, '"rates.table.x": keys are sizes'),
        ({"table": {"default": rs, "64": {"zz": rs}}}, "must be a decimal string"),
        ({"window": 3}, '"rates.window" must be an object'),
        ({"window": {"centers": "c.txt", "half_width": "x", "step": "0"}}, "rates.window.step"),
        ({"bands": 3}, '"rates.bands" must be an object'),
        ({"bands": {"edges": "gone.csv", "step": "0.01"}}, "gone.csv"),
        ({"bands": {"edges": "c.csv"}, "table": {"default": rs}}, "takes one form"),
    ]:
        assert text in problems(build(rates=rates), base=tmp_path)
    mixture = build(betas={"theta_grid": {"count": 5}}, sampling={"mode": "mixture"})
    assert "gives rates per (n, beta)" in problems(dict(mixture, rates=table), base=tmp_path)


def test_rate_coverage(tmp_path):
    (tmp_path / "x.csv").write_text("x\n", encoding="utf-8")
    mixture = build(betas={"theta_grid": {"count": 5}}, sampling={"mode": "mixture"})
    good = {"coverage": {"crossover": {"csv": "x.csv"}}}
    c = check(dict(mixture, rates=copy.deepcopy(good)), base=tmp_path)
    assert c["rates"]["coverage"]["half_width"] == "0.05"
    assert c["rates"]["coverage"]["step"] == "0.005"
    bands = {"coverage": {"bands": {"edges": "x.csv", "margin": "0.1"}, "targets": [1]}}
    assert check(dict(mixture, rates=bands), base=tmp_path)
    assert check(dict(mixture, rates={"coverage": {"table": {"a": 1}}}), base=tmp_path)
    cross = {"crossover": {"csv": "x.csv"}}
    cases = [
        ({"coverage": 3}, '"rates.coverage" must be an object'),
        ({"coverage": {**cross, "half_width": "0.0123"}}, "must be a whole number of steps"),
        ({"coverage": {**cross, "fss_betas": 3}}, "fss_betas"),
        ({"coverage": {**cross, "fss_betas": ["x"]}}, "fss_betas[0]"),
        ({"coverage": {**cross, "common_rates": "both"}}, "common_rates"),
        ({"coverage": {**cross, "beta_range": 3}}, "beta_range"),
        ({"coverage": {**cross, "beta_range": ["0.5", "0.5"]}}, "low must be below high"),
        ({"coverage": {"crossover": 3}}, 'must be an object with "csv"'),
        ({"coverage": {"crossover": {"csv": "x.csv", "sha256": "zz"}}}, "64 lowercase hex digits"),
        (
            {"coverage": {"bands": {"edges": "x.csv", "margin": "x"}, "targets": [1]}},
            "bands.margin",
        ),
        ({"coverage": {"half_width": "0.05"}}, "needs target windows"),
        ({"coverage": {"bands": {"edges": "x.csv"}}}, "without listed targets"),
        ({"coverage": cross, "x": 1}, "takes one form"),
    ]
    for rates, text in cases:
        assert text in problems(dict(mixture, rates=rates), base=tmp_path)
    assert 'needs "sampling.mode": "mixture"' in problems(dict(build(), rates=good), base=tmp_path)


def test_depth_forms_and_the_depth_function():
    c = check(build(depth=TABLE))
    pt0, pt1 = points.points_of(c)
    assert depth(c["depth"], 64, pt0) == 10 and depth(c["depth"], 128, pt1) == 40
    assert depth(7, 64) == 7
    with_default = {**TABLE, "default": {"scaling": "n", "coefficient": 1}}
    assert depth(with_default, 256, pt0) == 256 and depth(with_default, 64) == 64
    with pytest.raises(ValueError, match="no depth for n = 256"):
        depth(TABLE, 256, pt0)
    with pytest.raises(ValueError, match="no beta given"):
        depth(TABLE, 64)
    assert depth({"table": {"1.0": {"64": 3}}}, 64, pt1) == 3
    assert depth({"table": {"zz": {"64": 3}}, "default": 4}, 64, pt1) == 4
    with pytest.raises(ValueError, match="unknown depth scaling"):
        depth({"scaling": "x", "coefficient": 1}, 64)
    assert depth({"scaling": "sqrtn", "coefficient": 1}, 50) == 8
    assert depth({"scaling": "log2n", "coefficient": 1}, 100) == 7
    assert check(build(depth=12))["depth"] == 12
    assert check(build(depth={**TABLE, "default": 5}))
    for d, text in [
        ({"table": {}}, "must be a non-empty object"),
        ({"table": {"0": {}}}, '"depth.table.0" must be a non-empty object of sizes'),
        ({"table": {"0": {"x": 1}}}, 'keys must be sizes such as "1024"'),
        ({"table": {"0": {"64": 0}}}, "must be an integer >= 1"),
        ({"table": {"0": {"64": 1}}, "default": TABLE}, "not another table"),
        ({"table": {"0": {"64": 1, "128": 1}}}, "gives no depth at beta = 1 for n = 64, 128"),
        ({"table": {"0.5": {"64": 1}}, "default": 4}, 'name no beta of "betas"'),
        ({"table": {"zz": {"64": 1}}, "default": 4}, "must be a decimal string"),
        ({"table": {"0": {"64": 1}}, "extra": 1}, 'unknown key "depth.extra"'),
    ]:
        assert text in problems(build(depth=d))
    theta = build(
        betas={"theta_grid": {"count": 40}}, depth={"table": {"t1-39": {"64": 1}}, "default": 9}
    )
    assert check(theta)
    theta["depth"] = {"table": {"t1-3": {"64": 1}}, "default": 9}
    assert "a theta point by its reduced key" in problems(theta)


def test_depth_of_a_theta_point_and_small_helpers():
    raw = build(
        betas={"theta_grid": {"count": 40}}, depth={"table": {"t1-39": {"64": 5}}, "default": 9}
    )
    c = check(raw)
    pts = points.points_of(c)
    assert depth(c["depth"], 64, pts[1]) == 5 and depth(c["depth"], 64, pts[2]) == 9
    assert gates_per_layer({"gates_per_layer": "n/2"}, 64) == 32
    assert gates_per_layer({"gates_per_layer": "2n"}, 64) == 128
    assert gates_per_layer({"gates_per_layer": 7}, 64) == 7
    off = {"from": "0.1", "to": "0.2", "step": "0.1", "enabled": False}
    assert rate_set({"ranges": [off, {"list": ["0.3"]}]}) == ["0.3"]
    entries = [{"name": "a"}, {"name": "b", "enabled": False}]
    assert active(entries) == [{"name": "a"}]
    assert active(entries, only=["b"]) == [{"name": "b", "enabled": False}]


def test_load_reads_json_and_names_a_syntax_error(tmp_path):
    p = tmp_path / "c.json"
    p.write_text("﻿" + json.dumps(BASE), encoding="utf-8")
    assert load(p)["_dir"] == str(tmp_path.resolve())
    p.write_text("{", encoding="utf-8")
    with pytest.raises(ConfigError, match="not valid JSON"):
        load(p)
    with pytest.raises(ConfigError, match="top level must be a JSON object"):
        check([])
    with pytest.raises(ConfigError, match='"study" is required'):
        check({"sizes": [64]})


def test_plot_and_selection_problems():
    heat = {"name": "h", "quantity": "d_cont/n"}
    assert check(build(plots=[heat]))["plots"][0]["color"]["cmap"] == "inferno"
    assert 'needs "N_log" recorded' in problems(build(plots=[{"name": "e", "quantity": "ell"}]))
    assert "is used twice" in problems(build(plots=[heat, heat]))
    assert '"name" must be a folder name' in problems(build(plots=[{"name": 3, "quantity": "k/n"}]))
    capped = build(record=["k", {"name": "d_cont", "cap": 2}], plots=[heat])
    assert "needs the full d_cont" in problems(capped)
    capped["plots"] = [{**heat, "enabled": False}]
    assert check(capped)
    curves = {"name": "cv", "kind": "curves", "select": [{"n": 999, "p": "x"}, 5]}
    msg = problems(build(plots=[curves]))
    assert '"select": n = 999 is not one of "sizes" [64, 128]' in msg
    assert '"select" p must be a decimal string' in msg
    cond = {
        "name": "cd",
        "kind": "condition",
        "select": [{"n": [64, 128], "beta": "0", "p": "0.1"}],
    }
    assert check(build(plots=[cond]))["plots"][0]["kind"] == "condition"
    assert '"select": n = 5' in problems(
        build(plots=[{**cond, "select": [{"n": [5], "beta": "0", "p": "0.1"}]}])
    )
    needs = build(record=["k"], plots=[{"name": "d", "kind": "depth", "rows": ["tstar"]}])
    assert 'needs "d_cont" recorded' in problems(needs)


def test_analysis_entries():
    base = build(analyses=[{"name": "on", "beta": "1"}])
    assert check(base)["analyses"][0]["kind"] == "onset"
    assert 'needs "beta": the config has several betas' in problems(
        build(analyses=[{"name": "on"}])
    )
    assert 'needs "d_cont" recorded' in problems(dict(base, record=["k"]))
    twice = [{"name": "a", "beta": "1"}, {"name": "a", "beta": "1"}]
    assert "is used twice" in problems(build(analyses=twice))
    assert '"sizes": n = 9 is not one of "sizes"' in problems(
        build(analyses=[{"name": "a", "beta": "1", "sizes": [9]}])
    )
    assert '"name" must be a folder name' in problems(
        build(analyses=[{"name": "a b", "beta": "1"}])
    )


def test_graph_analysis_entries():
    entry = {"name": "spec", "kind": "laplacian_spectrum"}
    c = check(build(graph_analyses=[entry]))
    assert c["graph_analyses"][0]["kind"] == "laplacian_spectrum"
    cases = [
        ({"name": "spec", "sizes": [9]}, '"sizes": n = 9 is not one of "sizes"'),
        ({"name": "spec", "betas": ["0.5"]}, "is not a beta of the config"),
        ({"name": "spec", "graphs": 5000}, '"graphs": 5000 is more than the 1000 graphs of n = 64'),
        ({"name": "bad name"}, '"name" must be a folder name'),
        (
            {"name": "spec", "bin_widths": [0.5], "figures": {"bin_width": 0.1}},
            'not one of "bin_widths"',
        ),
    ]
    for given, text in cases:
        assert text in problems(build(graph_analyses=[given]))
    assert "is used twice" in problems(
        build(analyses=[{"name": "spec", "beta": "1"}], graph_analyses=[entry])
    )
    assert "is used twice" in problems(build(graph_analyses=[entry, entry]))
    mixture = build(
        betas={"theta_grid": {"count": 5}}, sampling={"mode": "mixture"}, graph_analyses=[entry]
    )
    assert 'needs "sampling": {"mode": "direct"}' in problems(mixture)
    per_size = build(
        sampling={"mode": "direct", "graphs_per_beta": {"64": 4}},
        graph_analyses=[{"name": "s", "graphs": 9, "sizes": [64]}],
    )
    assert "more than the 4 graphs" in problems(per_size)
    assert "must be an object" in problems(build(graph_analyses=[3]))
