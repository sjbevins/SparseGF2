"""Canonical digests: independent of how the rows were stored, and the survey framework reproduced bit for bit.

The fixtures (tests/study/data/make_digest_fixtures.md) are small synthetic studies made by the original framework
copies: `next_fixture` by the NEXT copy (k, d_cont and N_log recorded), `old_fixture` by the OLD copy (its default
records), and `theta_fixture` and `mixture_fixture` by the NEXT copy (theta points; a mixture design with fixed-m
strata). Reproducing them is the port's bit-for-bit criterion."""

import copy
import hashlib
import json
import math
import shutil
import struct
from pathlib import Path

import numpy as np
import pytest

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
    assert set(j["graphs"]) == {"n0016_b1"} and j["graphs"]["n0016_b1"]["graphs"] == 5
    assert [t["g"] for t in j["graphs"]["n0016_b1"]["sample"]] == [0, 4]
    assert study("digest", data, "--sample", 1) == 0
    out = capsys.readouterr().out
    assert j["digest"] in out and "g=" in out
    assert f"graphs n0016_b1  {j['graphs']['n0016_b1']['digest']}  (5 graphs)" in out
    assert study("digest", tmp_path) == 2
    assert "not a study data folder" in capsys.readouterr().out
    assert digest.dataset_digest([]) != digest.dataset_digest([b"x" * 32])


def _graph_digest_by_hand(n: int, edges: np.ndarray) -> bytes:
    """The graph digest as digest.py's docstring specifies it (identity.edge_digest)."""
    payload = b"SGF2EDGES1\x00" + struct.pack("<I", n) + np.asarray(edges, "<i4").tobytes()
    return hashlib.sha256(payload).digest()


def test_graph_digests_follow_the_specification(tmp_path):
    data = run_config(write(tmp_path, "s", SMALL, "s"))
    cache = data / "graphs" / "n0016_b1.npz"
    with np.load(cache) as z:
        ptr, edges = z["ptr"], z["edges"]
    graphs = [edges[ptr[g] : ptr[g + 1]] for g in range(len(ptr) - 1)]
    n, tag, digs = digest.graph_digests(cache)
    assert (n, tag, len(digs)) == (16, "b1", 5)
    assert digs == [_graph_digest_by_hand(16, e) for e in graphs]
    head = b"".join(
        struct.pack("<I", len(s.encode())) + s.encode()
        for s in ("sparsegf2.study.digest/1 graphs", "16", "b1")
    )
    want = hashlib.sha256(head + struct.pack("<Q", 5) + b"".join(digs)).hexdigest()
    got = digest.digest_folder(data)["graphs"]["n0016_b1"]
    assert got == {"digest": want, "n": 16, "graphs": 5, "sample": []}
    # the graph index matters (the digests are in order), and so does every edge
    assert digest.graphs_digest(16, "b1", digs[::-1]).hex() != want
    shutil.copy(cache, data / "graphs" / "n0016_b1.npz.tmp.npz")  # a save in progress: skipped
    assert set(digest.digest_folder(data)["graphs"]) == {"n0016_b1"}
    other = [graphs[1], *graphs[1:]]  # graph 0 replaced by another graph
    np.savez_compressed(
        cache,
        edges=np.concatenate(other),
        ptr=np.concatenate([[0], np.cumsum([len(e) for e in other])]),
    )
    assert not np.array_equal(graphs[0], graphs[1])
    assert digest.digest_folder(data)["graphs"]["n0016_b1"]["digest"] != want
    unsorted = edges.copy()
    unsorted[[0, 1]] = unsorted[[1, 0]]
    np.savez_compressed(cache, edges=unsorted, ptr=ptr)
    with pytest.raises(ValueError, match="sorted"):
        digest.digest_folder(data)
    with pytest.raises(ValueError, match="not a graph cache"):
        digest.graph_digests(data / "graphs" / "other.npz")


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


@pytest.mark.parametrize("kind", ["theta", "mixture"])
def test_reproduces_the_theta_and_mixture_fixtures(tmp_path, kind):
    """The NEXT copy's fixtures of the strata that rational betas do not reach (make_digest_fixtures.md), run again:
    theta points (direct sampling of two angles of a theta grid) and a mixture design (theta-grid anchors and fixed-m
    strata): their seeds, graphs and trajectories, digest for digest, and the mixture design NEXT stored."""
    want_dir = DATA / f"{kind}_fixture"
    raw = json.loads((DATA / f"{kind}_fixture_config.json").read_text(encoding="utf-8"))
    path = tmp_path / "c.json"
    path.write_text(json.dumps(raw | {"location": {"data": "fresh"}}), encoding="utf-8")
    fresh = run_config(str(path))
    want, got = digest.digest_folder(want_dir), digest.digest_folder(fresh)
    assert got == want and want["graphs"]
    assert per_trajectory(fresh) == per_trajectory(want_dir)
    kinds = {store.read(f)["identity"]["stratum"]["kind"] for f in digest.condition_folders(fresh)}
    assert kinds == ({"theta"} if kind == "theta" else {"rational", "theta", "fixed_m"})
    if kind == "mixture":
        a = json.loads((want_dir / "resolved" / "mixture.json").read_text(encoding="utf-8"))
        b = json.loads((fresh / "resolved" / "mixture.json").read_text(encoding="utf-8"))
        (da,), (db,) = a["sizes"].values(), b["sizes"].values()
        assert {k: v for k, v in da.items() if not k.startswith("ess_")} == {
            k: v for k, v in db.items() if not k.startswith("ess_")
        }
        assert da["ess_min"] == pytest.approx(db["ess_min"], rel=1e-12)
        assert sum(da["fixed_m_graphs"]) > 0 and len(da["quotas"]) == 17


def _shift_theta(data: Path) -> None:
    """Every stored theta one ulp up, in condition.json and every segment header, as a folder written on an OS whose
    math.asin rounds the other way."""
    for path in (data / "conditions").glob("*/condition.json"):
        ident = json.loads(path.read_text(encoding="utf-8"))
        if "theta" not in ident["stratum"]:  # a fixed-m stratum
            continue
        ident["stratum"]["theta"] = math.nextafter(ident["stratum"]["theta"], math.inf)
        path.write_text(json.dumps(ident, indent=1, sort_keys=True), encoding="utf-8")
        for seg in store.segments(path.parent):
            with np.load(seg) as z:
                arrays = {k: z[k] for k in z.files}
            header = json.loads(bytes(arrays["header"]).decode("utf-8"))
            header["identity"] = ident
            arrays["header"] = np.frombuffer(
                json.dumps(header, sort_keys=True).encode("utf-8"), np.uint8
            )
            np.savez_compressed(seg, **arrays)


def test_a_folder_whose_theta_differs_in_the_last_digit_grows(tmp_path, capsys):
    """theta = asin(sqrt(beta)) is stored but not compared: a folder written where math.asin rounds otherwise (here
    every stored theta one ulp up) grows by rows and by depth, verifies, digests as a fresh run, and is the circuits of
    a study that names it in same_circuits_as."""
    from sparsegf2.study import simulate

    base = SMALL | {"betas": {"list": ["0.27"]}, "record": ["k", "d_cont"], "depth": 12}
    first = write(tmp_path, "a", base, "a")
    data = run_config(first)
    _shift_theta(data)
    cond = planner.make(config_mod.load(first)).conditions[0]
    stored = json.loads((cond.folder / "condition.json").read_text(encoding="utf-8"))
    computed = json.loads(
        json.dumps(simulate.identity(config_mod.load(first), cond.stratum, 16, cond.p))
    )
    assert stored != computed and store.same_identity(stored, computed)
    assert store.read(cond.folder)["identity"] == stored
    grown = base | {"sampling": {"mode": "direct", "graphs_per_beta": 8}, "depth": 24}
    path = write(tmp_path, "a", grown, "a")
    plan = planner.make(config_mod.load(path))
    assert not plan.problems and all("rows" in c.actions for c in plan.conditions)
    assert any("extend" in c.actions for c in plan.conditions)
    run_config(path)
    assert json.loads((cond.folder / "condition.json").read_text(encoding="utf-8")) == stored
    capsys.readouterr()
    assert study("verify", path, "--samples", 12, "--seed", 2) == 0
    assert "all 12 identical" in capsys.readouterr().out
    fresh = run_config(write(tmp_path, "fresh", grown, "fresh"))
    assert digest.digest_folder(data) == digest.digest_folder(fresh)
    same = write(tmp_path, "same", grown | {"same_circuits_as": "a"}, "same")
    assert planner.make(config_mod.load(same)).problems == []
    # another theta is still the same stratum; another beta string is not
    other = {**stored, "stratum": {**stored["stratum"], "beta": "0.28"}}
    assert not store.same_identity(stored, other)


def test_a_mixture_design_stored_on_another_platform_is_reused(tmp_path):
    """The stored design of a mixture study is reused when only its anchors' theta differ in the last digit."""
    path = copy_fixture(tmp_path, "mixture")
    data = tmp_path / "mixture_data"
    mix = data / "resolved" / "mixture.json"
    stored = json.loads(mix.read_text(encoding="utf-8"))
    for anchor in stored["inputs"]["anchors"]:
        anchor["theta"] = math.nextafter(anchor["theta"], math.inf)
    stored["sizes"]["8"]["allocation_from"] = (
        "stored here"  # a design worked out again would not say so
    )
    mix.write_text(json.dumps(stored, indent=1), encoding="utf-8")
    _shift_theta(data)
    plan = planner.make(config_mod.load(path))
    assert plan.designs[8]["allocation_from"] == "stored here"
    assert not plan.problems and all(c.done for c in plan.conditions)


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
