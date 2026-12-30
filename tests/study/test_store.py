"""The stored trajectories: change points, segments (base rows, extensions, stop-rule rows), the readers, the data
folder's lock and marker."""

import json
import os
import time

import numpy as np
import pytest

from sparsegf2.study import store

IDENT = {"format": "ws-survey/1", "n": 3}
ENG = {"id": "x"}
RULE = {"at_least": 2, "not_before": 0}


def test_change_points_are_exact():
    dense = np.array(
        [[3, 3, 2, 2, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0], [5, 4, 5, 4, 5, 4, 5]], np.uint16
    )
    s, v, ptr = store.encode_runs(dense, 4)
    assert s.dtype == np.int32 and v.dtype == np.uint16 and ptr.tolist() == [0, 3, 4, 11]
    assert s[:3].tolist() == [4, 6, 8]
    back = store.decode_runs(s, v, ptr, 4, 10)
    assert back.dtype == dense.dtype and np.array_equal(back, dense)
    empty = store.encode_runs(np.zeros((0, 5), np.uint16))
    assert empty[0].size == 0 and empty[2].tolist() == [0]
    rows, start = np.repeat(np.arange(3), np.diff(ptr)), s.astype(np.int64) - 4
    assert np.array_equal(store.runs_dense(rows, start, v, 3, 6), dense)
    assert np.array_equal(store.dcont_dense(rows, start, v, 3, 3), dense[:, :4])


def test_k_of_counts_the_thresholds_not_yet_crossed():
    fp = np.array([[2, 5, -1, -1], [0, 1, 1, 7]], np.int32)  # 4 thresholds
    k = store.k_of(fp, 5)
    assert (
        k.shape == (2, 6)
        and k[0].tolist() == [4, 4, 3, 3, 3, 2]
        and k[1].tolist() == [3, 1, 1, 1, 1, 1]
    )
    assert np.array_equal(store.truncate_touch(np.array([-1, 3, 9]), 5), [-1, 3, -1])
    assert store.k_of(np.array([[0, 0]], np.int32), 2).tolist() == [[0, 0, 0]]


def test_the_store_and_the_reader(tmp_path):
    fp = np.full((2, 4), -1, np.int32)
    fp[1, 0] = 5  # row 1 purified at layer 5
    sites = np.array([[[2, 1, 0], [255, 255, 255]], [[2, 2, 2], [0, 0, 0]]], np.uint8)
    nlog = store.encode_runs(
        np.array([[3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 1], [3] * 5 + [0] * 6], np.uint16)
    )
    touch = np.array([[1, 3, -1], [2, 2, 4]])
    store.write_segment(
        tmp_path / "a", IDENT, 0, 10, ENG, [0, 1], [0, 0], fp, [7, 5],
        stop=RULE, stopped=[True, False], nlog=nlog, sites=([2, 9], sites), first_touch=touch,
    )  # fmt: skip
    with pytest.raises(ValueError, match="outside the segment's layers"):
        store.write_segment(
            tmp_path / "b", IDENT, 0, 10, ENG, [0, 1], [0, 0], fp, [10, 5], sites=([11, 2], sites)
        )
    with pytest.raises(ValueError, match="rows x layers x n"):
        store.write_segment(
            tmp_path / "b", IDENT, 0, 10, ENG, [0, 1], [0, 0], fp, [10, 5], sites=([2], sites)
        )
    s = store.read(tmp_path / "a")
    assert (
        s["nlog"]
        and s["touch"]
        and s["site_layers"] == [2, 9]
        and "nlog_row" not in s
        and "first_touch" not in s
    )
    assert s["site_segments"] == [(0, 10, (2, 9))] and s["stop"] == RULE
    assert s["stopped"].tolist() == [True, False] and s["known"].tolist() == [7, store.ANY_DEPTH]
    s = store.read(tmp_path / "a", want_nlog=True, want_touch=True, want_sites=True)
    assert store.runs_dense(s["nlog_row"], s["nlog_start"], s["nlog_value"], 2, 10)[1, 5] == 0
    assert (
        s["first_touch"].tolist() == [[1, 3, -1], [2, 2, 4]] and s["first_touch"].dtype == np.int32
    )
    assert np.array_equal(s["site_information"], sites)
    assert (
        store.sites_cover(s, [2, 9])
        and not store.sites_cover(s, [3])
        and store.sites_cover(s, [11])
    )
    bare = store.bare_counts(s["first_touch"], 10)
    assert (
        bare[0].tolist() == [3, 2, 2, 1] + [1] * 7 and bare[1].tolist() == [3, 3, 1, 1, 0] + [0] * 6
    )
    assert store.bare_known(bare, [7, 5]).tolist() == [[True] * 8 + [False] * 3, [True] * 11]
    # the reader: a layer the row's segments do not hold is unknown, or 0 after its purification
    fp3 = np.full((3, 4), -1, np.int32)
    fp3[1, 0] = 3  # row 1 purified at layer 3
    first = np.concatenate([sites[:, :1], sites[:1, :1]])
    store.write_segment(
        tmp_path / "c", IDENT, 0, 4, ENG, [0, 1, 2], [0, 0, 0], fp3, [4, 3, 4], sites=([2], first)
    )
    store.write_segment(
        tmp_path / "c",
        IDENT,
        5,
        12,
        ENG,
        [0],
        [0],
        np.full((1, 4), -1, np.int32),
        [12],
        sites=([9], sites[:1, :1]),
    )
    s = store.read(tmp_path / "c", want_sites=True)
    assert s["site_layers"] == [2, 9] and not s["nlog"] and not s["touch"]
    # layer 9: row 0 extended (stored), row 1 purified (0), row 2 not simulated to 9 (unknown)
    assert s["site_information"][:, 1].tolist() == [[2, 1, 0], [0] * 3, [255] * 3]
    assert s["site_held"][:, 1].tolist() == [True, False, False]
    assert [p.name for p in store.segments(tmp_path / "c")] == [
        "seg-t000000000-000000004-00000.npz",
        "seg-t000000005-000000012-00001.npz",
    ]


def test_the_store_refuses_rows_that_end_without_a_reason(tmp_path):
    fp = np.full((1, 17), -1, np.int32)
    store.write_segment(
        tmp_path / "a", IDENT, 0, 20, ENG, [0], [0], fp, [9]
    )  # unpurified, ended at 9, no rule
    with pytest.raises(ValueError, match="neither purification nor the stop rule"):
        store.read(tmp_path / "a")
    with pytest.raises(ValueError, match="needs its rows' stopped flags"):
        store.write_segment(tmp_path / "b", IDENT, 0, 20, ENG, [0], [0], fp, [9], stop=RULE)
    both = np.vstack([fp, fp])
    store.write_segment(
        tmp_path / "c",
        IDENT,
        0,
        20,
        ENG,
        [0, 1],
        [0, 0],
        both,
        [9, 20],
        stop=RULE,
        stopped=[True, False],
    )
    s = store.read(tmp_path / "c")
    assert (
        s["stopped"].tolist() == [True, False]
        and s["known"].tolist() == [9, 20]
        and s["known_to"] == 9
    )
    with pytest.raises(FileNotFoundError):
        store.read(tmp_path / "nothing")


def test_segments_must_agree_and_extensions_must_continue(tmp_path):
    fp = np.full((2, 4), -1, np.int32)
    folder = tmp_path / "a"
    store.write_segment(folder, IDENT, 0, 5, ENG, [0, 1], [0, 0], fp, [5, 5])
    with pytest.raises(ValueError, match="identity differs"):
        store.write_segment(folder, IDENT | {"n": 4}, 0, 5, ENG, [2], [0], fp[:1], [5])
    store.write_segment(folder, IDENT, 0, 5, ENG, [0], [0], fp[:1], [5])  # the same row again
    with pytest.raises(ValueError, match="stored twice"):
        store.read(folder)
    folder = tmp_path / "b"
    store.write_segment(folder, IDENT, 0, 5, ENG, [0, 1], [0, 0], fp, [5, 5])
    fp2 = fp.copy()
    fp2[0, 0] = 8  # row 0 purifies at 8: its extension replaces the first passages
    store.write_segment(folder, IDENT, 6, 10, ENG, [0], [0], fp2[:1], [8])
    s = store.read(folder)
    assert (
        s["first_passage"][0, 0] == 8
        and s["to"].tolist() == [10, 5]
        and s["purified"].tolist() == [True, False]
    )
    assert s["final_layer"].tolist() == [8, 5] and s["known"].tolist() == [store.ANY_DEPTH, 5]
    store.write_segment(
        folder, IDENT, 11, 15, ENG, [0], [0], fp2[:1], [11]
    )  # row 0 is purified: no extension
    with pytest.raises(ValueError, match="does not continue"):
        store.read(folder)
    folder = tmp_path / "c"
    store.write_segment(folder, IDENT, 0, 5, ENG, [0], [0], fp[:1], [5])
    store.write_segment(
        folder, IDENT, 7, 9, ENG, [0], [0], fp[:1], [9]
    )  # a gap: layer 6 is missing
    with pytest.raises(ValueError, match="does not continue"):
        store.read(folder)
    folder = tmp_path / "d"
    store.write_segment(folder, IDENT, 0, 5, ENG, [0], [0], fp[:1], [5], stop=RULE, stopped=[False])
    store.write_segment(folder, IDENT, 6, 9, ENG, [0], [0], fp[:1], [9])
    with pytest.raises(ValueError, match="different stop rules"):
        store.read(folder)


def test_the_contiguous_distance_is_read_capped_at_the_smallest_cap(tmp_path):
    fp = np.full((1, 4), -1, np.int32)
    folder = tmp_path / "a"
    full = store.encode_runs(np.array([[1, 2, 3, 4, 5, 6]], np.uint16))
    store.write_segment(folder, IDENT, 0, 5, ENG, [0], [0], fp, [5], dcont=full, dcont_cap=4)
    s = store.read(folder, want_dcont=True)
    assert s["dcont"] and s["dcont_cap"] == 4
    assert store.dcont_dense(s["dcont_row"], s["dcont_start"], s["dcont_value"], 1, 5).tolist() == [
        [1, 2, 3, 4, 4, 4]
    ]
    store.require(s, folder, at_least=3)
    store.require(s, folder, at_least=4)
    with pytest.raises(store.Capped, match="stored capped at 4"):
        store.require(s, folder)
    with pytest.raises(store.Capped, match="d_cont >= 5 to be decidable"):
        store.require(s, folder, at_least=5)
    store.write_segment(tmp_path / "b", IDENT, 0, 5, ENG, [0], [0], fp, [5], dcont=full)
    full_read = store.read(tmp_path / "b", want_dcont=True)
    assert full_read["dcont_cap"] is None
    store.require(full_read, tmp_path / "b")
    plain = tmp_path / "c"
    store.write_segment(plain, IDENT, 0, 5, ENG, [0], [0], fp, [5])
    with pytest.raises(KeyError, match="d_cont was not recorded"):
        store.read(plain, want_dcont=True)
    assert store.read(plain)["dcont_cap"] is None and "dcont_row" not in store.read(plain)


def test_replace_condition_swaps_the_folder_whole(tmp_path):
    (tmp_path / "cond").mkdir()
    (tmp_path / "cond" / "old.txt").write_text("old")
    (tmp_path / "cond.new").mkdir()
    (tmp_path / "cond.new" / "new.txt").write_text("new")
    store.replace_condition(tmp_path / "cond", tmp_path / "cond.new")
    assert sorted(p.name for p in (tmp_path / "cond").iterdir()) == ["new.txt"]
    assert not (tmp_path / "cond.new").exists() and not (tmp_path / "cond.old").exists()
    (tmp_path / "cond.old").mkdir()  # a leftover of an interrupted swap
    (tmp_path / "cond.new").mkdir()
    store.replace_condition(tmp_path / "cond", tmp_path / "cond.new")
    assert not (tmp_path / "cond.old").exists()
    assert store.condition_dir(tmp_path, 64, "b0.1", "0.3").name == "n0064_b0.1_p0.3"
    assert store.p_float("0.25") == 0.25


# the data folder's lock and marker ---------------------------------------------------------------------------


def test_the_lock_admits_one_writer(tmp_path):
    with store.lock(tmp_path, {"command": "run"}):
        mark = store.marker(tmp_path)
        assert (
            mark["command"] == "run"
            and mark["this_machine"]
            and "token" not in mark
            and mark["age"] < 60
        )
        assert (
            store.foreign_writer(tmp_path) is None
        )  # this machine's marker never blocks: the OS lock does
        with pytest.raises(store.Busy, match="another command is writing"), store.lock(tmp_path):
            pass
    assert store.marker(tmp_path) is None
    with store.lock(tmp_path):  # no command: no marker
        assert store.marker(tmp_path) is None
    with store.lock(tmp_path):  # released on exit: free again
        pass


def _foreign(folder, age: float) -> None:
    mark = {
        "command": "run",
        "host": "elsewhere",
        "platform": "other",
        "pid": 7,
        "started_text": "then",
        "heartbeat": time.time() - age,
    }
    (folder / store.MARKER).write_text(json.dumps(mark), encoding="utf-8")


def test_another_machines_fresh_marker_refuses_the_lock(tmp_path):
    _foreign(tmp_path, 10)
    other = store.foreign_writer(tmp_path)
    assert other["host"] == "elsewhere" and not other["this_machine"]
    assert "`run` on elsewhere (other), process 7" in store.describe_writer(other)
    with (
        pytest.raises(store.Busy, match="Another machine's lock is not visible here"),
        store.lock(tmp_path),
    ):
        pass
    _foreign(tmp_path, store.STALE_SECONDS + 60)  # a writer that ended: ignored
    assert store.foreign_writer(tmp_path) is None
    with store.lock(tmp_path):
        pass
    (tmp_path / store.MARKER).write_text("[1]", encoding="utf-8")  # not a marker
    assert store.marker(tmp_path) is None
    (tmp_path / store.MARKER).write_text("{", encoding="utf-8")
    assert store.marker(tmp_path) is None


def test_the_marker_is_renewed_and_removed_only_by_its_writer(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "HEARTBEAT_SECONDS", 0.05)
    with store.lock(tmp_path, {"command": "run"}):
        deadline = time.time() + 20

        def read() -> dict:
            # marker() is None on any OSError, including a read while the heartbeat replaces the file: retry
            while time.time() < deadline:
                m = store.marker(tmp_path)
                if m is not None:
                    return m
                time.sleep(0.01)
            raise AssertionError("no readable marker before the deadline")

        first = read()
        while read()["heartbeat"] == first["heartbeat"] and time.time() < deadline:
            time.sleep(0.05)
        assert read()["heartbeat"] > first["heartbeat"]
    assert not (tmp_path / store.MARKER).exists()  # removed by its own writer

    monkeypatch.setattr(store, "HEARTBEAT_SECONDS", 60.0)
    with store.lock(tmp_path, {"command": "run"}):
        mine = json.loads((tmp_path / store.MARKER).read_text(encoding="utf-8"))
        (tmp_path / store.MARKER).write_text(
            json.dumps(mine | {"token": "another writer"}), encoding="utf-8"
        )
    assert (tmp_path / store.MARKER).exists()  # another writer's marker is left alone
    assert json.loads((tmp_path / store.MARKER).read_text(encoding="utf-8"))["token"] == (
        "another writer"
    )
    assert os.path.getsize(tmp_path / ".lock") > 0
