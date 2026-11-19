"""The extra records of a survey (at_depths, erasure, prefix_information), the graph analysis "graph_measures" and the
"same_circuits_as" check, each against a first-principles reference on a small synthetic study: the joint state saved
by the erasure record's snapshots is rebuilt as a PhaseFreeTableau, and I(A:R), the codes' N_log and d_cont and the
region counts are computed from it without the engine's probes."""

import copy
import itertools
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest

from sparsegf2 import cli
from sparsegf2.study import (
    analysis_options,
    config,
    digest,
    extras,
    planner,
    points,
    simulate,
    store,
)
from sparsegf2.tableau import PhaseFreeTableau

N = 16
_E = {"max_size": 3, "logical_sites": False, "snapshots": False}
LAYERS = [0, 5, 12, 30]
SMALL = {
    "study": "ex",
    "betas": {"list": ["1"]},
    "sampling": {"mode": "direct", "graphs_per_beta": 5},
    "sizes": [N],
    "rates": {"list": ["0.15", "0.3"]},
    "depth": 30,
    "record": [
        "k",
        {"name": "at_depths", "depths": LAYERS, "observables": ["d_cont", "N_log"]},
        {
            "name": "erasure",
            "depths": LAYERS,
            "max_size": 3,
            "orderings": 200,
            "logical_sites": True,
            "snapshots": True,
        },
        {"name": "prefix_information", "depths": LAYERS},
    ],
    "run": {"threads": 2, "chunk": 3},
}


def study(*args) -> int:
    return cli.main(["study", *map(str, args)])


def write(tmp_path: Path, name: str, base: dict, data: str, **changes) -> str:
    raw = copy.deepcopy(base) | {"location": {"data": data}} | changes
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return str(path)


def run_config(path: str) -> Path:
    assert study("run", path) == 0
    return planner.make(config.load(path)).data


def conditions(data: Path):
    return [(f, store.read(f, want_extras=True)) for f in digest.condition_folders(data)]


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("extras")
    path = write(tmp, "small", SMALL, "small")
    return tmp, path, run_config(path)


# --- the config ----------------------------------------------------------------------------------


def test_a_config_without_extra_records_has_no_extras_key():
    raw = {k: SMALL[k] for k in ("study", "betas", "sampling", "sizes", "rates", "depth")}
    cfg = config.check(raw)
    assert "extras" not in cfg and cfg["same_circuits_as"] is None and cfg["record"] == ["k"]


def test_extra_records_are_filled_in_and_switched():
    cfg = config.check(SMALL)
    assert cfg["record"] == ["k", "at_depths", "erasure", "prefix_information"]
    assert cfg["extras"]["erasure"] == {
        "depths": LAYERS,
        "max_size": 3,
        "orderings": 200,
        "logical_sites": True,
        "snapshots": True,
    }
    assert cfg["extras"]["at_depths"]["cap"] is None
    off = copy.deepcopy(SMALL)
    off["record"][3]["enabled"] = False
    cfg = config.check(off)
    assert "prefix_information" in cfg["record_off"] and "prefix_information" not in cfg["extras"]
    per_size = copy.deepcopy(SMALL) | {"sizes": [16, 24]}
    per_size["record"] = ["k", {"name": "erasure", "depths": {"16": [3], "default": [4, 8]}}]
    cfg = config.check(per_size)
    assert config.extras_at(cfg, 16)["erasure"]["layers"] == (3,)
    assert config.extras_at(cfg, 24)["erasure"]["layers"] == (4, 8)
    assert (
        cfg["extras"]["erasure"]["orderings"] == 1000 and cfg["extras"]["erasure"]["max_size"] == 4
    )


@pytest.mark.parametrize(
    ("entry", "text"),
    [
        ("erasure", "needs the depths"),
        ({"name": "erasure"}, 'needs "depths"'),
        ({"name": "erasure", "depths": [3], "orderings": 0}, "integer >= 1"),
        ({"name": "erasure", "depths": [3], "orderings": 2**32}, "at most"),
        ({"name": "erasure", "depths": [3], "snapshots": "yes"}, "true or false"),
        ({"name": "erasure", "depths": [3], "max_size": 0}, "integer >= 1"),
        ({"name": "erasure", "depths": [3], "bogus": 1}, "unknown key"),
        ({"name": "at_depths", "depths": [3], "observables": []}, "non-empty list"),
        ({"name": "at_depths", "depths": [3], "observables": ["k"]}, "non-empty list"),
        (
            {"name": "at_depths", "depths": [3], "observables": ["N_log"], "cap": 2},
            "caps d_cont",
        ),
        ({"name": "at_depths", "depths": [3], "cap": 1}, "integer >= 2"),
        ({"name": "prefix_information", "depths": [3, 3]}, "repeats a layer"),
        ({"name": "prefix_information", "depths": [3], "orderings": 5}, "unknown key"),
    ],
)
def test_extra_records_are_refused_with_what_to_change(entry, text):
    raw = copy.deepcopy(SMALL) | {"record": ["k", entry]}
    with pytest.raises(config.ConfigError, match=text):
        config.check(raw)


def test_extra_records_refuse_a_stop_rule_and_same_circuits_needs_a_path():
    raw = copy.deepcopy(SMALL) | {
        "circuit": {"stop_at_distance": {"at_least": 2, "not_before": 12}},
        "record": ["k", "d_cont", {"name": "prefix_information", "depths": [3]}],
    }
    with pytest.raises(config.ConfigError, match="stop_at_distance"):
        config.check(raw)
    with pytest.raises(config.ConfigError, match="same_circuits_as"):
        config.check(copy.deepcopy(SMALL) | {"same_circuits_as": 3})


def test_the_schema_and_the_documentation_know_the_new_keys():
    from sparsegf2.study import schema

    text = json.dumps(schema.json_schema())
    for word in ("at_depths", "erasure", "prefix_information", "same_circuits_as", "orderings"):
        assert word in text
    for kind in ("at_depths", "erasure", "prefix_information"):
        assert kind in config.RECORDABLE
    assert "graph_measures" in analysis_options.GRAPH_KINDS


# --- the records against first principles --------------------------------------------------------


def _tableau(words: np.ndarray) -> PhaseFreeTableau:
    return PhaseFreeTableau.from_words(words, 2 * N)


def test_records_equal_what_the_saved_joint_state_gives(made):
    """Every record of every row at every layer, from the tableau the erasure record saved (no probe of the engine)."""
    _, _, data = made
    refs = range(N, 2 * N)
    checked = {"dead": 0, "live": 0}
    for _, s in conditions(data):
        er, at, px = (
            s["extras"]["erasure"],
            s["extras"]["at_depths"],
            s["extras"]["prefix_information"],
        )
        assert er["layers"] == at["layers"] == px["layers"] == LAYERS
        k_all = store.k_of(s["first_passage"], max(LAYERS))
        for i in range(len(s["g"])):
            for b, L in enumerate(LAYERS):
                k = int(k_all[i, L])
                if not er["arrays"]["held"][i, b]:  # the row had stopped: no code
                    assert k == 0
                    checked["dead"] += 1
                    continue
                tab = _tableau(er["arrays"]["words"][i, b])
                code = tab.physical_code(N)
                assert code.num_logical == k
                if k == 0:
                    continue
                checked["live"] += 1
                assert at["arrays"]["dcont"][i, b] == code.contiguous_distance()
                assert (
                    at["arrays"]["nlog"][i, b] == code.logical_sites() == er["arrays"]["nlog"][i, b]
                )
                sites = [tab.mutual_information([q], refs) for q in range(N)]
                assert sum(x > 0 for x in sites) == er["arrays"]["nlog"][i, b]
                want = [
                    sum(
                        tab.mutual_information(a, refs) > 0
                        for a in itertools.combinations(range(N), m)
                    )
                    for m in (1, 2, 3)
                ]
                assert list(er["arrays"]["counts"][i, b]) == want
                assert list(px["arrays"]["info"][i, b]) == [
                    tab.mutual_information(range(a), refs) for a in range(N + 1)
                ]
    assert checked["live"] > 20 and checked["dead"] > 0


def test_a_layer_without_a_code_holds_the_canonical_values(made):
    _, _, data = made
    n_dead = 0
    for _, s in conditions(data):
        k_all = store.k_of(s["first_passage"], max(LAYERS))
        for ex_kind, e in s["extras"].items():
            for name, a in e["arrays"].items():
                if name == "words":  # saved up to the row's last layer, none after it
                    assert not a[e["arrays"]["held"] == 0].any()
                    continue
                if name == "held":
                    continue
                cell = extras.canonical(ex_kind, name, e["params"], N)
                for i, b in np.argwhere(k_all[:, e["layers"]] == 0):
                    n_dead += 1
                    assert np.array_equal(a[i, b], cell), (ex_kind, name)
    assert n_dead > 0
    cell = extras.canonical("erasure", "hist", {"orderings": 200, **_E}, N)
    assert cell[N + 1] == 200 and cell.sum() == 200
    levels = extras.canonical("erasure", "hist_levels", {"orderings": 200, **_E}, N)
    assert list(levels[:, N + 1]) == [10, 100]
    assert extras.levels_of(9) == [] and extras.levels_of(10**6)[-1] == 10**6


def test_the_orderings_histogram_is_consistent_with_the_counts(made):
    """hist sums to M, the levels are prefixes (their sums are the level sizes), and D = 1 has the frequency N_1 / n."""
    _, _, data = made
    gap = 0.0
    for _, s in conditions(data):
        er = s["extras"]["erasure"]
        k_all = store.k_of(s["first_passage"], max(LAYERS))
        hist, lev, counts = (
            er["arrays"][x].astype(np.int64) for x in ("hist", "hist_levels", "counts")
        )
        assert np.all(hist.sum(axis=-1) == 200)
        assert np.all(lev.sum(axis=-1) == np.array([10, 100]))
        assert np.all(lev[..., 1, :] <= hist) and np.all(hist[..., 0] == 0)
        live = k_all[:, er["layers"]] > 0
        assert np.all(hist[live][:, N + 1] == 0) and np.all(hist[~live][:, N + 1] == 200)
        gap = max(gap, float(np.abs(hist[..., 1][live] / 200 - counts[..., 0][live] / N).max()))
    assert gap < 0.2  # 200 orderings: the frequency of D = 1 is within sampling error of N_1 / n


def test_the_ordering_stream_is_keyed_by_the_probe_name_and_extends(tmp_path):
    """A larger M continues the orderings of a smaller one: its first 10 and 100 are the smaller run's."""
    small = copy.deepcopy(SMALL) | {
        "record": ["k", {"name": "erasure", "depths": [12], "max_size": 1, "orderings": 100}],
        "rates": {"list": ["0.15"]},
    }
    big = copy.deepcopy(small)
    big["record"][1]["orderings"] = 1000
    a = run_config(write(tmp_path, "a", small, "a"))
    b = run_config(write(tmp_path, "b", big, "b"))
    (_, sa), (_, sb) = conditions(a)[0], conditions(b)[0]
    ha, hb = sa["extras"]["erasure"]["arrays"], sb["extras"]["erasure"]["arrays"]
    assert np.array_equal(ha["hist_levels"], hb["hist_levels"][:, :, :2])
    assert hb["hist"].sum(axis=-1).min() == 1000 and ha["hist"].sum(axis=-1).max() == 100
    assert extras.FIRST_FAILURE == "first_failure"


# --- growth, rerecords, digests and verify ------------------------------------------------------


def test_a_grown_depth_and_a_run_in_one_go_digest_the_same(tmp_path):
    one = run_config(write(tmp_path, "one", SMALL, "one", run={"threads": 2, "chunk": 2}))
    shallow = copy.deepcopy(SMALL["record"])
    for entry in shallow[1:]:
        entry["depths"] = [0, 5, 12]
    grown = write(tmp_path, "shallow", SMALL, "grown", depth=14, record=shallow)
    first = run_config(grown)
    assert all(
        s["extras"]["prefix_information"]["layers"] == [0, 5, 12] for _, s in conditions(first)
    )
    two = run_config(write(tmp_path, "grown", SMALL, "grown"))
    assert any(len(store.segments(f)) > 1 for f in digest.condition_folders(two))
    assert digest.digest_folder(one)["digest"] == digest.digest_folder(two)["digest"]
    assert (
        digest.digest_folder(one)["conditions"].keys()
        == digest.digest_folder(two)["conditions"].keys()
    )


def _headers(data: Path) -> list[dict]:
    """The extra records of every segment header of a data folder, as written."""
    out = []
    for folder in digest.condition_folders(data):
        for seg in store.segments(folder):
            with np.load(seg) as z:
                out.append(json.loads(bytes(z["header"]).decode("utf-8")).get("extras", {}))
    return out


def test_observables_in_any_order_grow_verify_and_digest(tmp_path, capsys):
    """at_depths with its observables listed N_log first: the settings are kept in one canonical order, so a study
    grown by graphs and then by depth reads, verifies and digests, and equals a run in one go of either order."""
    entry = {"name": "at_depths", "depths": [0, 5, 12], "observables": ["N_log", "d_cont"]}
    base = copy.deepcopy(SMALL) | {
        "record": ["k", entry],
        "depth": 14,
        "sampling": {"mode": "direct", "graphs_per_beta": 3},
    }
    assert config.check(base)["extras"]["at_depths"]["observables"] == ["d_cont", "N_log"]
    data = run_config(write(tmp_path, "g3", base, "grown"))
    more = base | {"sampling": {"mode": "direct", "graphs_per_beta": 5}}
    plan = planner.make(config.load(write(tmp_path, "g5", more, "grown")))
    assert {tuple(c.actions) for c in plan.conditions} == {("rows",)}
    run_config(write(tmp_path, "g5", more, "grown"))
    deep = copy.deepcopy(more) | {"depth": 30}
    deep["record"][1]["depths"] = LAYERS
    final = write(tmp_path, "deep", deep, "grown")
    plan = planner.make(config.load(final))
    assert any("extend" in c.actions for c in plan.conditions) and not any(
        c.rerecord for c in plan.conditions
    )
    run_config(final)
    assert all(len(store.segments(f)) > 1 for f in digest.condition_folders(data))
    assert all(
        h["at_depths"]["params"]["observables"] == ["d_cont", "N_log"] for h in _headers(data)
    )
    capsys.readouterr()
    assert study("verify", final, "--samples", 10, "--seed", 3) == 0
    assert "all 10 identical" in capsys.readouterr().out
    grown = digest.digest_folder(data)
    one = run_config(write(tmp_path, "one", deep, "one"))
    canon = copy.deepcopy(deep)
    canon["record"][1]["observables"] = ["d_cont", "N_log"]
    two = run_config(write(tmp_path, "two", canon, "two"))
    assert grown == digest.digest_folder(one) == digest.digest_folder(two)
    # a folder whose segments wrote the settings in another order (before they were canonical) reads as one record
    folder = digest.condition_folders(data)[0]
    seg = store.segments(folder)[0]
    with np.load(seg) as z:
        arrays = {k: z[k] for k in z.files}
    header = json.loads(bytes(arrays["header"]).decode("utf-8"))
    header["extras"]["at_depths"]["params"]["observables"] = ["N_log", "d_cont"]
    arrays["header"] = np.frombuffer(json.dumps(header, sort_keys=True).encode("utf-8"), np.uint8)
    np.savez_compressed(seg, **arrays)
    assert _headers(data)[0]["at_depths"]["params"]["observables"] == ["N_log", "d_cont"]
    s = store.read(folder, want_extras=True)
    assert s["extras"]["at_depths"]["params"]["observables"] == ["d_cont", "N_log"]
    assert digest.digest_folder(data) == grown


def test_a_study_without_the_records_is_recorded_again_and_keeps_them(tmp_path):
    plain = write(tmp_path, "plain", SMALL, "grow", record=["k"])
    data = run_config(plain)
    assert all("extras" not in s for _, s in conditions(data))
    full = write(tmp_path, "full", SMALL, "grow")
    plan = planner.make(config.load(full))
    assert {a for c in plan.conditions for r in c.rerecord for a in [r]} == set(extras.KINDS)
    run_config(full)
    again = planner.make(config.load(full))
    assert all(c.done for c in again.conditions)
    # dropping a kind from the config does not drop it from the data
    narrow = write(tmp_path, "narrow", SMALL, "grow", record=["k", SMALL["record"][3]])
    plan = planner.make(config.load(narrow))
    assert all(c.done for c in plan.conditions)
    more = write(tmp_path, "more", SMALL, "grow", rates={"list": ["0.15", "0.3", "0.4"]})
    run_config(more)
    assert all(
        set(s["extras"]) == set(extras.KINDS)
        for _, s in conditions(planner.make(config.load(more)).data)
    )


def test_more_orderings_rerecord_and_check_the_stored_levels(tmp_path):
    base = copy.deepcopy(SMALL) | {
        "record": ["k", {"name": "erasure", "depths": [12], "max_size": 2, "orderings": 100}],
    }
    path = write(tmp_path, "m100", base, "grow")
    data = run_config(path)
    before = {f.name: s["extras"]["erasure"]["arrays"]["hist_levels"] for f, s in conditions(data)}
    base["record"][1]["orderings"] = 1000
    path = write(tmp_path, "m1000", base, "grow")
    plan = planner.make(config.load(path))
    assert all(c.rerecord == ["erasure"] for c in plan.conditions)
    run_config(path)
    for f, s in conditions(data):
        er = s["extras"]["erasure"]
        assert er["params"]["orderings"] == 1000
        assert np.array_equal(er["arrays"]["hist_levels"][:, :, :2], before[f.name])
    # fewer orderings than stored: what is stored covers it, nothing to do
    base["record"][1]["orderings"] = 100
    assert all(
        c.done for c in planner.make(config.load(write(tmp_path, "m", base, "grow"))).conditions
    )


def test_depths_beyond_the_depth_are_a_problem(tmp_path):
    path = write(
        tmp_path, "late", SMALL, "late", record=["k", {"name": "erasure", "depths": [5, 99]}]
    )
    plan = planner.make(config.load(path))
    assert any("erasure" in p and "99" in p for p in plan.problems)


def test_the_digest_covers_the_extra_records_and_verify_checks_them(made, tmp_path, capsys):
    _, path, data = made
    base = digest.digest_folder(data)
    assert study("verify", path, "--samples", 6, "--seed", 1) == 0
    out = capsys.readouterr().out
    assert "erasure at T = 0, 5, 12, 30" in out and "identical" in out
    # changing one stored histogram changes its trajectory's digest, hence the condition's and the dataset's
    folder = digest.condition_folders(data)[0]
    seg = store.segments(folder)[0]
    copy_dir = tmp_path / "tampered"
    shutil.copytree(data, copy_dir)
    target = copy_dir / "conditions" / folder.name / seg.name
    with np.load(target) as z:
        arrays = {k: z[k] for k in z.files}
    arrays["x_erasure_hist"] = arrays["x_erasure_hist"].copy()
    arrays["x_erasure_hist"][0, 1, 3] += 1
    arrays["x_erasure_hist"][0, 1, 4] -= 1
    np.savez_compressed(target, **arrays)
    bad = digest.digest_folder(copy_dir)
    assert bad["digest"] != base["digest"]
    assert bad["conditions"][folder.name]["digest"] != base["conditions"][folder.name]["digest"]
    # ... and verify finds it
    raw = json.loads(Path(path).read_text(encoding="utf-8")) | {"location": {"data": str(copy_dir)}}
    cfg2 = tmp_path / "tampered.json"
    cfg2.write_text(json.dumps(raw), encoding="utf-8")
    assert study("verify", str(cfg2), "--samples", 200, "--seed", 1) == 1
    assert "erasure hist" in capsys.readouterr().out


def test_the_digest_refuses_a_folder_that_holds_a_kind_in_some_segments_only(tmp_path):
    base = copy.deepcopy(SMALL) | {"record": ["k", "d_cont", "N_log"], "depth": 12}
    data = run_config(write(tmp_path, "mixed", base, "mixed"))
    base2 = base | {"record": ["k"], "depth": 30}
    run_config(
        write(tmp_path, "mixed", base2, "mixed")
    )  # the extension records no d_cont, no N_log
    folder = next(f for f in digest.condition_folders(data) if len(store.segments(f)) > 1)
    with pytest.raises(
        ValueError, match=rf"{folder.name}: d_cont is recorded in \d+ of \d+ segments"
    ):
        digest.read_condition(folder)
    with pytest.raises(ValueError, match="d_cont"):
        digest.digest_folder(data)


def test_the_digest_of_a_folder_without_any_d_cont_still_works(tmp_path):
    data = run_config(write(tmp_path, "plain", SMALL, "plain", record=["k", "N_log"]))
    s = digest.read_condition(digest.condition_folders(data)[0])
    assert "dcont_row" not in s and "nlog_row" in s
    assert len(digest.digest_folder(data)["conditions"]) == 2


# --- units of extras and store -------------------------------------------------------------------


def test_covers_and_merge_never_shrink_a_record():
    a = {"observables": ["d_cont"], "cap": 2}
    b = {"observables": ["d_cont", "N_log"], "cap": None}
    assert extras.covers(b, a) and not extras.covers(a, b)
    assert extras.covers(
        {"observables": ["d_cont"], "cap": None}, {"observables": ["d_cont"], "cap": 3}
    )
    assert not extras.covers(
        {"observables": ["d_cont"], "cap": 2}, {"observables": ["d_cont"], "cap": 3}
    )
    e = {"max_size": 3, "orderings": 100, "logical_sites": False, "snapshots": True}
    f = {"max_size": 2, "orderings": 1000, "logical_sites": True, "snapshots": False}
    assert not extras.covers(e, f) and not extras.covers(f, e)
    m = extras.merge(
        {"erasure": {"layers": (1,), "params": e}}, {"erasure": {"layers": (2,), "params": f}}
    )
    assert m["erasure"]["layers"] == (1, 2)
    assert m["erasure"]["params"] == {
        "max_size": 3,
        "orderings": 1000,
        "logical_sites": True,
        "snapshots": True,
    }
    assert extras.covers(m["erasure"]["params"], e) and extras.covers(m["erasure"]["params"], f)
    mm = extras.merge(
        {"at_depths": {"layers": (1,), "params": a}}, {"at_depths": {"layers": (1,), "params": b}}
    )
    assert mm["at_depths"]["params"] == {"observables": ["d_cont", "N_log"], "cap": None}
    assert extras.upto({"erasure": {"layers": (1, 9), "params": e}}, 5)["erasure"]["layers"] == (1,)
    assert extras.upto({"erasure": {"layers": (9,), "params": e}}, 5) == {}
    assert extras.label({"erasure": {"layers": (1, 9), "params": e}}) == "erasure at T = 1, 9"


def test_a_segment_refuses_layers_outside_it_and_misshaped_arrays(tmp_path):
    ident = {"n": 4, "stratum": {"key": "1"}, "p": "0.1"}
    arrays = {"info": np.zeros((2, 1, 5), np.int16)}
    ex = {"prefix_information": {"layers": [9], "params": {}, "arrays": arrays}}
    args = (tmp_path, ident, 0, 5, {"id": "t"}, [0, 1], [0, 0], np.zeros((2, 5), np.int32), [5, 5])
    with pytest.raises(ValueError, match="outside the segment"):
        store.write_segment(*args, extras=ex)
    ex = {
        "prefix_information": {"layers": [3], "params": {}, "arrays": {"info": np.zeros((2, 2, 5))}}
    }
    with pytest.raises(ValueError, match="rows x layers"):
        store.write_segment(*args, extras=ex)


def test_a_folder_written_before_the_records_reads_as_before():
    data = Path(__file__).parent / "data" / "next_fixture"
    for f in digest.condition_folders(data):
        s = store.read(f, want_extras=True)
        assert "extras" not in s and all(held == {} for _, _, held in s["extras_segments"])
        assert s["any"] == {"d_cont": True, "N_log": True, "first_touch": False}


def test_the_second_pass_of_the_prefix_record_is_checked(monkeypatch):
    """prefix_information refuses a chunk whose reversed pass has another k."""
    cfg = config.check(SMALL | {"record": ["k", {"name": "prefix_information", "depths": [12]}]})
    pt = points.points_of(cfg)[0]
    rows = [(0, 0), (1, 0)]
    got = list(simulate.chunks(cfg, pt, N, "0.15", rows, 20))
    assert got[0]["extras"]["prefix_information"]["arrays"]["info"].shape == (2, 1, N + 1)
    real = extras._values

    def lying(res, name, layers):
        v = real(res, name, layers)
        reversed_pass = list(res.spec.system_order) == list(range(N))[::-1]
        return v + 1.0 if name == "code_dimension" and reversed_pass else v

    monkeypatch.setattr(extras, "_values", lying)
    with pytest.raises(RuntimeError, match="k differs between the pass"):
        list(simulate.chunks(cfg, pt, N, "0.15", rows, 20))


# --- same_circuits_as ----------------------------------------------------------------------------

PLAIN = {"record": ["k"], "depth": 20}


def _same(tmp_path, other: Path, name: str = "b", **changes) -> str:
    return write(
        tmp_path,
        name,
        SMALL | PLAIN | {"record": ["k", "N_log"]},
        name,
        same_circuits_as=str(other),
        **changes,
    )


def test_same_circuits_as_checks_identity_graphs_and_first_passages(tmp_path, capsys):
    from sparsegf2.study import samecircuits

    a = run_config(write(tmp_path, "a", SMALL | PLAIN, "a"))
    path = _same(tmp_path, a)
    assert planner.make(config.load(path)).problems == []
    run_config(path)
    assert study("verify", path, "--samples", 4, "--seed", 1) == 0
    out = capsys.readouterr().out
    assert "same circuits as" in out and "2 conditions shared" in out and "identical" in out
    report = samecircuits.check(planner.make(config.load(path)))
    assert report["ok"] and report["conditions_shared"] == 2
    assert report["graphs_compared"] == 5  # once per (n, beta)
    assert report["rows_compared"] == 10


def test_same_circuits_as_names_what_differs(tmp_path):
    from sparsegf2.study import samecircuits

    a = run_config(write(tmp_path, "a", SMALL | PLAIN, "a"))
    other = write(tmp_path, "c", SMALL | PLAIN, "c", seeds={"circuit": 7}, same_circuits_as=str(a))
    problems = planner.make(config.load(other)).problems
    assert problems and "not the circuits of" in problems[0] and "seeds" in problems[0]
    gone = _same(tmp_path, tmp_path / "nowhere", "gone")
    assert "holds no conditions" in planner.make(config.load(gone)).problems[0]
    run_config(_same(tmp_path, a, "b"))  # a study made from the true circuits
    # a stored graph that differs, edge for edge
    bad = tmp_path / "a_graphs"
    shutil.copytree(a, bad)
    cache = next((bad / "graphs").glob("n0016_*.npz"))
    with np.load(cache) as z:
        arrays = {k: z[k] for k in z.files}
    arrays["edges"] = arrays["edges"].copy()
    arrays["edges"][0] = [0, 9]
    np.savez_compressed(cache, **arrays)
    path = _same(tmp_path, bad, "b")
    mismatches = samecircuits.check(planner.make(config.load(path)))["mismatches"]
    assert any("graph 0 differs edge for edge" in m for m in mismatches)
    # a stored row with other first passages
    bad2 = tmp_path / "a_rows"
    shutil.copytree(a, bad2)
    seg = store.segments(digest.condition_folders(bad2)[0])[0]
    with np.load(seg) as z:
        arrays = {k: z[k] for k in z.files}
    arrays["first_passage"] = arrays["first_passage"].copy()
    arrays["first_passage"][0, 1] += 1
    np.savez_compressed(seg, **arrays)
    report = samecircuits.check(planner.make(config.load(_same(tmp_path, bad2, "b"))))
    assert not report["ok"] and any("other first passages" in m for m in report["mismatches"])


# --- graph_measures ------------------------------------------------------------------------------


def _bfs_total(adj: list, sources) -> tuple[int, bool]:
    total, connected = 0, True
    for s in sources:
        dist = {s: 0}
        queue = [s]
        for u in queue:
            for v in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    queue.append(v)
        total += sum(dist.values())
        connected &= len(dist) == len(adj)
    return total, connected


def _reference(n: int, edges: np.ndarray, sources) -> dict:
    """The measures by their definitions, with no code of graph_measures: dense Laplacian, breadth-first search in
    python, trace(A^3)."""
    A = np.zeros((n, n))
    for a, b in edges:
        A[a, b] = A[b, a] = 1
    deg = A.sum(axis=1)
    total, connected = _bfs_total([list(np.flatnonzero(A[i])) for i in range(n)], sources)
    return {
        "lambda2": np.sort(np.linalg.eigvalsh(np.diag(deg) - A))[1],
        "transitivity": np.trace(A @ A @ A) / np.sum(deg * (deg - 1)),
        "path": total / (len(sources) * (n - 1)) if connected else math.nan,
        "connected": int(connected),
        "shortcuts": int(sum(min(abs(a - b), n - abs(a - b)) > 2 for a, b in edges)),
    }


GM_RAW = SMALL | {
    "record": ["k"],
    "betas": {"list": ["0", "0.1", "1"]},
    "graph_analyses": [{"name": "10_measures", "kind": "graph_measures", "graphs": 4}],
}


def test_graph_measures_equal_the_definitions():
    from sparsegf2.study import graph_measures

    cfg = config.check(GM_RAW)
    for pt in points.points_of(cfg):
        graphs, ms = simulate.graphs(cfg, pt, N, 4), simulate.graph_ms(cfg, pt, N, 4)
        for e, m in zip(graphs, ms, strict=True):
            got = graph_measures.observe(N, e, m, (1, 2, 3))
            want = _reference(N, e, range(N))
            assert got["m"] == m and got["path_sources"] == N
            for key in ("connected", "shortcuts", "path"):
                assert got[key] == want[key]
            assert got["lambda2"] == pytest.approx(want["lambda2"], rel=1e-9)
            assert got["transitivity"] == pytest.approx(want["transitivity"], rel=1e-12)


def test_graph_measures_sample_the_sources_without_replacement_and_seeded():
    from sparsegf2.study import graph_measures

    cfg = config.check(GM_RAW)
    e = simulate.graphs(cfg, points.points_of(cfg)[1], N, 1)[0]
    kw = {"all_pairs_max": 4, "path_sources": 8, "measures": ["path"]}
    got = graph_measures.observe(N, e, 0, (5, 6), **kw)
    sources = np.sort(np.random.default_rng([5, 6]).choice(N, size=8, replace=False))
    assert got["path_sources"] == 8
    assert got["path"] == _reference(N, e, sources)["path"]
    assert graph_measures.observe(N, e, 0, (5, 6), **kw) == got
    every = graph_measures.observe(N, e, 0, (5, 6), **(kw | {"path_sources": N}))
    assert every["path"] == _reference(N, e, range(N))["path"]
    assert set(got) == {"connected", "path", "path_sources"}


def test_graph_measures_of_a_disconnected_graph():
    from sparsegf2.study import graph_measures

    ring = [(i, (i + 1) % 4) for i in range(4)]
    edges = np.array(sorted(ring[:3] + [(0, 3)] + [(a + 4, b + 4) for a, b in ring[:3]] + [(4, 7)]))
    got = graph_measures.observe(8, edges, 0, (1,))
    assert got["connected"] == 0 and math.isnan(got["path"])
    assert got["lambda2"] == pytest.approx(0, abs=1e-12)
    assert got["transitivity"] == 0.0
    assert got["shortcuts"] == _reference(8, edges, range(8))["shortcuts"]


def test_graph_measures_above_the_dense_limit_need_scipy_and_then_agree():
    from sparsegf2.study import graph_measures

    cfg = config.check(GM_RAW)
    e = simulate.graphs(cfg, points.points_of(cfg)[1], N, 1)[0]
    dense = graph_measures.observe(N, e, 7, (1,), measures=["lambda_2"])["lambda2"]
    try:
        import scipy  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="needs scipy"):
            graph_measures.observe(N, e, 7, (1,), dense_max=4, measures=["lambda_2"])
    else:
        for attempted in (7, 5000):  # shift-invert, then Lanczos on c I - L
            sparse = graph_measures.observe(
                N, e, attempted, (1,), dense_max=4, measures=["lambda_2"]
            )["lambda2"]
            assert sparse == pytest.approx(dense, rel=1e-8)


def test_graph_measures_run_status_and_settings(tmp_path, capsys):
    from sparsegf2.study import graph_measures

    raw = copy.deepcopy(GM_RAW) | {"location": {"data": str(tmp_path / "gm")}}
    cfg = config.check(raw)
    plan = planner.make(cfg)
    spec = cfg["graph_analyses"][0]
    assert graph_measures.status(plan, spec)["stored"] == 0
    done = graph_measures.run(plan, spec)
    assert done["measured"] == 3 and done["graphs"] == 12
    st = graph_measures.status(plan, spec)
    assert (st["sizes"], st["betas"], st["strata"], st["stored"]) == (
        [N],
        ["0", "0.1", "1"],
        3,
        3,
    )
    assert st["made"] and st["out"] == tmp_path / "gm" / "analysis" / "10_measures"
    assert graph_measures.run(plan, spec)["measured"] == 0  # nothing to redo
    folder = tmp_path / "gm" / "analysis" / "10_measures"
    meta = json.loads((folder / "measures.json").read_text(encoding="utf-8"))
    assert meta["graphs"] == 4 and set(meta["summary"]) == {"n16_0", "n16_0.1", "n16_1"}
    assert (folder / "README.md").exists()
    with np.load(folder / "n0016_b1.npz") as z:
        assert list(z["g"]) == [0, 1, 2, 3]
        assert set(z.files) >= {"m", "lambda2", "path", "transitivity"}
        circuits = z["lambda2"].copy()
    path = tmp_path / "gm.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    assert study("status", str(path)) == 0
    assert "graph analysis 10_measures" in capsys.readouterr().out
    # graphs of a master seed of their own: other graphs, other numbers
    own = copy.deepcopy(raw)
    own["graph_analyses"][0]["graphs_seed"] = 99
    cfg2 = config.check(own)
    plan2 = planner.make(cfg2)
    assert graph_measures.status(plan2, cfg2["graph_analyses"][0])["stored"] == 0
    assert graph_measures.run(plan2, cfg2["graph_analyses"][0])["measured"] == 3
    with np.load(folder / "n0016_b1.npz") as z:
        assert not np.array_equal(z["lambda2"], circuits)
    # the graphs of the config's sampling when the spec gives none
    default = copy.deepcopy(raw)
    default["graph_analyses"][0]["graphs"] = None
    cfg3 = config.check(default)
    assert graph_measures._count(cfg3, cfg3["graph_analyses"][0]) == 5


def test_graph_measures_options_are_checked():
    bad = copy.deepcopy(GM_RAW)
    bad["graph_analyses"][0] |= {"measures": ["lambda_3"], "dense_maxx": 5, "seed": -1}
    with pytest.raises(config.ConfigError) as e:
        config.check(bad)
    text = str(e.value)
    assert "measures" in text and 'did you mean "dense_max"' in text and "seed" in text
    text = analysis_options.text("graph_measures")
    assert "dense_max" in text and "path_sources" in text
    assert "graph_measures" in analysis_options.markdown()
