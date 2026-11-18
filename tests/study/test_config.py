"""The study config: defaults, checks, the rate sets, the depth, the option tables and the JSON Schema."""

import copy
import json
import math
from fractions import Fraction
from pathlib import Path

import pytest

from sparsegf2.study import analysis_options, plot_options, schema
from sparsegf2.study import config as config_mod
from sparsegf2.study import options as options_mod
from sparsegf2.study.config import ConfigError, check, depth, load, path, rate_set, theta_grid

HERE = Path(__file__).resolve().parent
EXAMPLE = json.loads((HERE / "data" / "example_config.json").read_text(encoding="utf-8"))


def errors_of(raw):
    with pytest.raises(ConfigError) as e:
        check(raw)
    return str(e.value)


def test_example_loads_with_defaults():
    c = load(HERE / "data" / "example_config.json")
    assert c["circuit"]["stop_at_purification"] is True
    assert c["seeds"]["graph"] == 2026102017
    assert c["location"]["data"] == "../../runs/example-study"
    assert c["location"]["figures"] == "../../runs/example-study/figures"
    assert path(c, c["location"]["data"]) == (HERE / "data" / "../../runs/example-study").resolve()
    assert c["plots"][0]["T_lines"][0] == {"scaling": "log2n", "coefficient": 1}


def test_misspelled_key_gets_the_closest_name():
    raw = copy.deepcopy(EXAMPLE)
    raw["rate"] = raw.pop("rates")
    msg = errors_of(raw)
    assert 'unknown key "rate"; did you mean "rates"?' in msg
    assert '"rates" is required' in msg


def test_nested_misspelling():
    raw = copy.deepcopy(EXAMPLE)
    raw["depth"] = {"scalling": "n", "coefficient": 4}
    assert 'unknown key "depth.scalling"; did you mean "scaling"?' in errors_of(raw)


def test_plot_needing_an_unrecorded_observable_names_the_fix():
    raw = copy.deepcopy(EXAMPLE)
    raw["record"] = ["k"]
    msg = errors_of(raw)
    assert (
        'plots "01_dcont_heatmap" needs "d_cont" recorded at every layer: add "d_cont" to "record" (now ["k"])'
        in msg
    )


def test_every_problem_is_listed_at_once():
    raw = copy.deepcopy(EXAMPLE)
    raw["sizes"] = [63, 64, 64]
    raw["depth"] = {"scaling": "n3", "coefficient": -1}
    msg = errors_of(raw)
    assert "must be even" in msg and "repeats a value" in msg
    assert (
        '"depth.scaling" must be one of' in msg
        and '"depth.coefficient" must be a positive number' in msg
    )


def test_rates_must_be_strings_and_on_the_grid():
    raw = copy.deepcopy(EXAMPLE)
    raw["rates"] = {"from": 0.05, "to": "0.70", "step": "0.01"}
    assert "must be a decimal string" in errors_of(raw)
    raw["rates"] = {"from": "0.05", "to": "0.705", "step": "0.01"}
    assert "whole number of steps" in errors_of(raw)


def test_rate_set_is_exact():
    rs = rate_set({"from": "0.05", "to": "0.70", "step": "0.005"})
    assert rs[0] == "0.05" and rs[1] == "0.055" and rs[-1] == "0.7" and len(rs) == 131
    assert all(
        Fraction(b) - Fraction(a) == Fraction(1, 200) for a, b in zip(rs, rs[1:], strict=False)
    )


def test_ranges_are_a_union_with_shared_ends_once():
    r = {
        "ranges": [
            {"from": "0.0025", "to": "0.04", "step": "0.0025"},
            {"from": "0.04", "to": "0.1", "step": "0.005"},
            {"from": "0.11", "to": "0.35", "step": "0.01"},
        ]
    }
    rs = rate_set(r)
    assert rs[:2] == ["0.0025", "0.005"] and rs[-1] == "0.35" and len(rs) == 16 + 12 + 25
    assert rs.count("0.04") == 1 and "0.045" in rs and "0.1" in rs and "0.11" in rs
    assert [Fraction(v) for v in rs] == sorted(Fraction(v) for v in rs)
    raw = copy.deepcopy(EXAMPLE)
    raw["rates"] = r
    assert check(raw)["rates"] == r
    raw["rates"] = {"ranges": [{"from": "0.05", "to": "0.705", "step": "0.01"}]}
    assert "rates.ranges[0]" in errors_of(raw) and "whole number of steps" in errors_of(raw)
    raw["rates"] = {"ranges": [{"list": ["0.1"]}]}
    assert '"rates.ranges[0]" must be' in errors_of(raw)


@pytest.mark.parametrize(
    "scaling,coefficient,n,T",
    [
        ("log2n", 4, 64, 24),
        ("log2n", 4, 1024, 40),
        ("sqrtn", 2, 64, 16),
        ("n", 32, 256, 8192),
        ("n2", 1, 128, 16384),
        ("const", 500, 64, 500),
        ("n", "0.5", 64, 32),
        ("log2n", 1, 96, math.ceil(math.log2(96))),
    ],
)
def test_depth(scaling, coefficient, n, T):
    assert depth({"scaling": scaling, "coefficient": coefficient}, n) == T


def test_theta_grid_is_uniform_in_theta():
    grid = theta_grid(30)
    assert len(grid) == 30 and grid[0] == 0.0 and abs(grid[-1] - 1.0) < 1e-15
    assert all(abs(g - math.sin(math.pi * j / 58) ** 2) < 1e-15 for j, g in enumerate(grid))
    assert grid == sorted(grid)


def test_mixture_defaults_and_checks():
    raw = copy.deepcopy(EXAMPLE)
    raw["betas"] = {"theta_grid": {"count": 30}}
    raw["sampling"] = {"mode": "mixture"}
    c = check(raw)
    assert c["sampling"]["allocation"] == {"ess_target": 1000} and c["sampling"][
        "anchor_graphs"
    ] == {"share": 0.2}
    assert (
        c["sampling"]["coverage_tolerance"] == "1e-6" and c["sampling"]["ess_check_points"] == 5001
    )
    raw["sampling"] = {"mode": "mixture", "graphs_per_beta": 10}
    assert 'unknown key "sampling.graphs_per_beta"' in errors_of(raw)
    raw["sampling"] = {"mode": "mixture", "allocation": {"table": {"64": [1, 2]}}}
    assert '"sampling.allocation.table" must have one entry per size' in errors_of(raw)
    raw["sampling"] = {"mode": "mixture"}
    raw["rates"] = {"bands": {"edges": "x.csv", "step": "0.01"}}
    assert "which the strata of a mixture design do not have" in errors_of(raw)
    raw["sampling"] = {"mode": "direct"}
    raw["rates"] = {"coverage": {"crossover": {"csv": "x.csv"}}}
    assert (
        '"rates.coverage" (rates of the strata from target windows) needs "sampling.mode": "mixture"'
        in errors_of(raw)
    )


def test_unknown_colormap_suggests_one():
    raw = copy.deepcopy(EXAMPLE)
    raw["plots"][0]["color"]["cmap"] = "infern"
    assert 'did you mean "inferno"?' in errors_of(raw)


def test_option_tables_are_documented_from_the_declarations():
    md = plot_options.markdown()
    assert md.startswith("#### Every plot\n\n| key | default | meaning |\n|---|---|---|\n")
    assert "| `quantity` | `(required)` |" in md
    assert '#### `"kind": "depth"`' in md
    assert '#### `"kind": "onset"`' in analysis_options.markdown()
    plain = plot_options.text("heatmap")
    assert "[every plot]" in plain and '[kind "heatmap"]' in plain and 'kind "curves"' not in plain
    assert '[analysis kind "onset"]' in analysis_options.text("onset")
    assert "laplacian_spectrum" in analysis_options.text("laplacian_spectrum")
    md2, plain2 = options_mod.document([("T", {"a": options_mod.Opt(1, "the a | b", (1, 2, 3))})])
    assert (
        "| `a` | `1` | the a / b One of: 1, 2, 3. |" in md2
        and "[T]" in plain2
        and "a  = 1" in plain2
    )


def test_every_declared_key_of_the_entries_is_defaulted():
    entry = options_mod._check(
        {}, {"x": options_mod.Opt(None, "m"), "g": {"y": options_mod.Opt(2, "m")}}, "w", []
    )
    assert entry == {"x": None, "g": {"y": 2}}
    errors: list = []
    plot_options.check({"name": "a", "kind": "nope"}, "plots[0]", errors)
    assert any('"kind" must be one of' in e for e in errors)
    errors = []
    assert plot_options.check("x", "plots[0]", errors) == {} and errors == [
        "plots[0] must be an object"
    ]
    assert analysis_options.check_graph("x", "g", errors) == {}
    errors = []
    assert analysis_options.check({"name": "a", "kind": "nope"}, "a", errors)["name"] == "a"
    assert errors and '"kind" must be one of' in errors[0]


def test_json_schema_describes_the_config_and_the_example_validates_its_keys():
    sch = schema.json_schema()
    assert sch == schema.build() and sch["type"] == "object"
    props = sch["properties"]
    assert set(props) == set(config_mod.DEFAULTS) | {"study", "betas", "sizes", "rates"}
    assert json.dumps(list(config_mod.DEPTH_SCALINGS)) in json.dumps(props["depth"])
    json.dumps(sch)
    assert set(EXAMPLE) <= set(props)


def test_betas_are_checked_against_the_theta_grid_and_depth_tables():
    from sparsegf2.study import points

    pts = points.points_of({"betas": {"theta_grid": {"count": 4}}})
    assert [p.key for p in pts] == ["0", "0.25", "0.75", "1"]
    raw = copy.deepcopy(EXAMPLE)
    raw["depth"] = {"table": {"0": {"64": 10, "128": 20, "256": 40}, "0.5": {"64": 1}}}
    assert 'key(s) "0.5" name no beta of "betas"' in errors_of(raw)
    raw["depth"] = {"scaling": "n", "coefficient": 32}
    raw["graph_analyses"] = [{"name": "g", "betas": ["0.5"]}]
    assert '"betas": "0.5" is not a beta of the config' in errors_of(raw)


def test_an_analysis_entry_needs_only_a_name_and_bad_keys_are_named(tmp_path):
    import json

    base = {
        "study": "a",
        "location": {"data": "data"},
        "betas": {"list": ["1"]},
        "sizes": [16, 32],
        "rates": {"list": ["0.1", "0.2"]},
        "record": ["k", "d_cont"],
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps({**base, "analyses": [{"name": "01_onset"}]}), encoding="utf-8")
    cfg = config_mod.load(path)
    a = cfg["analyses"][0]
    assert (
        a["kind"] == "onset"
        and a["rate_fit"]["observables"] == ["median"]
        and not a["depth_fit"]["show"]
    )
    path.write_text(
        json.dumps({**base, "analyses": [{"name": "01_onset", "rate_fitt": {}}]}), encoding="utf-8"
    )
    try:
        config_mod.load(path)
        raise AssertionError("an unknown key passed")
    except config_mod.ConfigError as e:
        assert 'did you mean "rate_fit"?' in str(e)


def test_a_config_with_plots_loads_without_matplotlib_or_cmasher(monkeypatch):
    """The core checks need neither plotting library: a color, colormap or marker is accepted as a name."""
    import sys

    for name in [m for m in sys.modules if m.split(".")[0] in ("matplotlib", "cmasher")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(
        sys.modules, "matplotlib", None
    )  # makes `import matplotlib` raise ImportError
    monkeypatch.setitem(sys.modules, "cmasher", None)
    c = check(copy.deepcopy(EXAMPLE))
    assert c["plots"][0]["color"]["cmap"] == "inferno"
    raw = copy.deepcopy(EXAMPLE)
    raw["plots"][0]["color"]["cmap"] = "no-such-map"  # unchecked without matplotlib
    assert check(raw)["plots"][0]["color"]["cmap"] == "no-such-map"
    assert plot_options._cmap("") == "a colormap name"
    assert plot_options._color("red") is None and plot_options._color(3) is not None
    assert plot_options._colors(["red", "#fff"]) is None and plot_options._colors([]) is not None
    assert plot_options._shapes(["v", "o"]) is None and plot_options._shapes([1]) is not None
    assert plot_options._tau_colors({"0": "k"}) is None
