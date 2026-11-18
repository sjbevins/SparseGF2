"""Canonical digests: independent of how the rows were stored, and the survey framework reproduced bit for bit.

The two fixtures (tests/study/data/make_digest_fixtures.md) are small synthetic studies made by the original
framework copies: `next_fixture` by the NEXT copy (k, d_cont and N_log recorded) and `old_fixture` by the OLD copy
(its default records). Reproducing them is the port's bit-for-bit criterion."""

import copy
import json
import shutil
from pathlib import Path

import numpy as np

from sparsegf2 import cli
from sparsegf2.study import config as config_mod
from sparsegf2.study import digest, planner, store

DATA = Path(__file__).parent / "data"
ALL = [
    "k",
    "d_cont",
    "N_log",
    {"name": "site_information", "depths": [0, 3, 10]},
    "first_touch",
]
SMALL = {
    "study": "dg",
    "betas": {"list": ["1"]},
    "sampling": {"mode": "direct", "graphs_per_beta": 5},
    "sizes": [16],
    "rates": {"list": ["0.05", "0.2"]},
    "depth": 24,
    "record": ALL,
    "run": {"threads": 2},
}


def study(*args) -> int:
    return cli.main(["study", *map(str, args)])


def write(tmp_path, name: str, base: dict, data: str, **changes) -> str:
    raw = copy.deepcopy(base) | {"location": {"data": data}} | changes
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return str(path)


def run_config(path: str) -> Path:
    assert study("run", path) == 0
    return planner.make(config_mod.load(path)).data


def per_trajectory(data: Path) -> dict:
    """(condition, g, c) -> trajectory digest of every stored row."""
    out = {}
    for folder in digest.condition_folders(data):
        s = digest.read_condition(folder)
        for g, c, d in zip(s["g"], s["c"], digest.trajectory_digests(s), strict=True):
            out[folder.name, int(g), int(c)] = d
    return out


def copy_fixture(tmp_path, kind: str) -> str:
    """The fixture's data folder copied under tmp_path, and a config pointing at the copy."""
    shutil.copytree(DATA / f"{kind}_fixture", tmp_path / f"{kind}_data")
    raw = json.loads((DATA / f"{kind}_fixture_config.json").read_text(encoding="utf-8"))
    path = tmp_path / f"{kind}.json"
    path.write_text(json.dumps(raw | {"location": {"data": f"{kind}_data"}}), encoding="utf-8")
    return str(path)


def test_digest_independent_of_chunks(tmp_path):
    """Two chunk sizes, and a depth reached by an extension of every unpurified row: the same digests."""
    one = run_config(write(tmp_path, "one", SMALL, "one", run={"threads": 2, "chunk": 2}))
    two = run_config(
        write(tmp_path, "grown", SMALL, "grown", depth=10, run={"threads": 2, "chunk": 5})
    )
    assert all(len(store.segments(f)) == 1 for f in digest.condition_folders(two))
    two = run_config(write(tmp_path, "grown", SMALL, "grown", run={"threads": 2, "chunk": 5}))
    assert any(len(store.segments(f)) > 1 for f in digest.condition_folders(two))
    a, b = digest.digest_folder(one, 3), digest.digest_folder(two, 3)
    assert a == b and len(a["conditions"]) == 2
    assert per_trajectory(one) == per_trajectory(two)


def _flip_first_passage(x):
    x["first_passage"][0, 0] += 1


def _flip_final_layer(x):
    x["final_layer"][0] += 1


def _flip_dcont(x):
    x["dcont_value"][0] += 1


def _flip_nlog(x):
    x["nlog_value"][0] += 1


def _flip_touch(x):
    x["first_touch"][0, 0] += 1


def _flip_site(x):
    x["site_information"][0, 0, 0] += 1


def _flip_cap(x):
    x["dcont_cap"] = 3


def _flip_g(x):
    x["g"][0] += 100


def _flip_p(x):
    x["identity"]["p"] = "0.5"


def _flip_stratum(x):
    x["identity"]["stratum"]["key"] = "0.5"


def test_digest_sees_every_record_and_the_identity(tmp_path):
    data = run_config(write(tmp_path, "s", SMALL, "s"))
    s = digest.read_condition(digest.condition_folders(data)[0])
    base = digest.trajectory_digests(s)
    assert len(set(base)) == len(base)
    for change in (
        _flip_first_passage,
        _flip_final_layer,
        _flip_dcont,
        _flip_nlog,
        _flip_touch,
        _flip_site,
        _flip_cap,
        _flip_g,
        _flip_p,
        _flip_stratum,
    ):
        t = copy.deepcopy(s)
        change(t)
        got = digest.trajectory_digests(t)
        assert got[0] != base[0], change.__name__
    # equal adjacent runs are one run, and runs after a row's final layer are dropped
    rows, starts, values = (
        np.array([0, 0, 0, 1, 1]),
        np.array([0, 5, 9, 0, 3]),
        np.array([1, 1, 2, 4, 4]),
    )
    got = digest._runs(rows, starts, values, np.array([20, 20]), 2)
    assert [(a.tolist(), b.tolist()) for a, b in got] == [([0, 9], [1, 2]), ([0], [4])]
    got = digest._runs(rows, starts, values, np.array([8, 20]), 2)
    assert [(a.tolist(), b.tolist()) for a, b in got] == [([0], [1]), ([0], [4])]
    # a stop rule's flags are part of the digest only when a rule ran
    t = copy.deepcopy(s)
    t["stop"], t["stopped"] = {"at_least": 2, "not_before": 0}, np.zeros(len(s["g"]), bool)
    assert digest.trajectory_digests(t)[0] != base[0]


def test_digest_stop_rule_chunks(tmp_path):
    base = SMALL | {
        "circuit": {"stop_at_distance": {"at_least": 2, "not_before": 4}},
        "record": ["k", "d_cont"],
    }
    a = run_config(write(tmp_path, "a", base, "a", run={"threads": 2, "chunk": 2}))
    b = run_config(write(tmp_path, "b", base, "b", run={"threads": 2, "chunk": 7}))
    assert digest.digest_folder(a) == digest.digest_folder(b)
    assert any(digest.read_condition(f)["stopped"].any() for f in digest.condition_folders(a))


def test_digest_command(tmp_path, capsys):
    data = run_config(write(tmp_path, "s", SMALL, "s"))
    capsys.readouterr()
    assert study("digest", data, "--json", "--sample", 2) == 0
    j = json.loads(capsys.readouterr().out)
    assert j == digest.digest_folder(data, 2)
    assert all(len(c["sample"]) == 2 and c["trajectories"] == 5 for c in j["conditions"].values())
    assert study("digest", data, "--sample", 1) == 0
    out = capsys.readouterr().out
    assert j["digest"] in out and "g=" in out
    assert study("digest", tmp_path) == 2
    assert "not a study data folder" in capsys.readouterr().out
    assert digest.dataset_digest([]) != digest.dataset_digest([b"x" * 32])


def test_reproduces_next_fixture(tmp_path):
    """The NEXT copy's fixture, run again with sparsegf2.study: the same digests, condition by condition."""
    raw = json.loads((DATA / "next_fixture_config.json").read_text(encoding="utf-8"))
    path = tmp_path / "c.json"
    path.write_text(json.dumps(raw | {"location": {"data": "fresh"}}), encoding="utf-8")
    fresh = run_config(str(path))
    want, got = digest.digest_folder(DATA / "next_fixture"), digest.digest_folder(fresh)
    assert set(want["conditions"]) == set(got["conditions"]) and len(want["conditions"]) == 12
    for name, c in want["conditions"].items():
        assert got["conditions"][name]["digest"] == c["digest"], name
    assert got["digest"] == want["digest"]
    assert per_trajectory(fresh) == per_trajectory(DATA / "next_fixture")


def grow_and_compare(tmp_path, kind: str, graphs: int, capsys) -> None:
    path = copy_fixture(tmp_path, kind)
    data = tmp_path / f"{kind}_data"
    before = per_trajectory(data)
    assert len(before) == 72
    assert study("verify", path, "--samples", 24, "--seed", 1, "--threads", 2, "--adopt") == 0
    assert "all 24 identical" in capsys.readouterr().out
    assert per_trajectory(data) == before
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    raw["sampling"]["graphs_per_beta"] = graphs
    Path(path).write_text(json.dumps(raw), encoding="utf-8")
    assert study("run", path) == 0
    after = per_trajectory(data)
    assert len(after) == 12 * graphs and all(after[k] == v for k, v in before.items())
    full_path = tmp_path / "full.json"
    full_path.write_text(json.dumps(raw | {"location": {"data": "full"}}), encoding="utf-8")
    full = run_config(str(full_path))
    assert digest.digest_folder(full) == digest.digest_folder(data)


def test_grow_next_folder(tmp_path, capsys):
    """Copy, verify --adopt with this engine, grow with more graphs: stored rows unchanged, equal to a fresh run."""
    grow_and_compare(tmp_path, "next", 9, capsys)


def test_read_old_folder(tmp_path, capsys):
    """The OLD copy's fixture: read, digested, verified identical and grown."""
    s = store.read(DATA / "old_fixture" / "conditions" / "n0016_b1_p0.05")
    assert len(s["g"]) == 6 and not s["nlog"] and not s["touch"] and s["site_layers"] == []
    assert len(digest.digest_folder(DATA / "old_fixture")["conditions"]) == 12
    grow_and_compare(tmp_path, "old", 8, capsys)
