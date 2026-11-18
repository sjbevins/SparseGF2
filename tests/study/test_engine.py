"""The engine record: taken once, an id over what a trajectory depends on, provenance beside it."""

import hashlib
import inspect
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import sparsegf2
from sparsegf2.study import engine, simulate


def test_the_record_is_taken_once_and_names_everything_a_trajectory_depends_on():
    rec = engine.record()
    assert rec["id"] == engine.ENGINE_ID and re.fullmatch(r"[0-9a-f]{16}", rec["id"])
    assert set(engine.ID_KEYS) <= set(rec) and rec["zero_extension"] == engine.ZERO_EXTENSION
    assert rec["sparsegf2"] == sparsegf2.__version__
    assert (
        set(rec["libraries"]) == {"numpy", "llvmlite"}
        and rec["libraries"]["numpy"] == np.__version__
    )
    for key in ("kernel_fingerprint", "sources_sha256", "clifford_tables_sha256"):
        assert re.fullmatch(r"[0-9a-f]{64}", rec[key])
    # the id is the hash of the id keys, as the framework this was ported from defined it
    want = hashlib.sha256(
        json.dumps({k: rec[k] for k in engine.ID_KEYS}, sort_keys=True).encode()
    ).hexdigest()
    assert rec["id"] == want[:16]
    rec["id"] = "changed"  # a copy: the record itself is not touched
    assert engine.record()["id"] == engine.ENGINE_ID and engine.engine()["id"] == engine.ENGINE_ID
    assert engine.record() == engine.record()


def test_the_sources_hash_covers_the_engine_modules_and_the_circuit_builder():
    pkg = Path(sparsegf2.__file__).parent
    h = hashlib.sha256()
    for name in engine.ENGINE_MODULES:
        h.update(name.encode() + b"\n" + (pkg / name).read_bytes())
    h.update(
        b"simulate.build_circuit\n" + inspect.getsource(simulate.build_circuit).encode("utf-8")
    )
    assert engine.record()["sources_sha256"] == h.hexdigest()
    assert engine.ENGINE_MODULES == ("mipt.py", "graphs.py")


def test_the_provenance_names_the_checkout_and_never_enters_the_id():
    prov = engine.record()["provenance"]
    assert set(prov) == {"git_commit", "git_dirty", "git_repository", "numba", "python"}
    assert "provenance" not in engine.ID_KEYS
    root = Path(sparsegf2.__file__).resolve().parents[2]
    if (root / ".git").exists():  # a git checkout: the commit and the dirty flag are recorded
        assert re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", prov["git_commit"])
        assert isinstance(prov["git_dirty"], bool) and prov["git_repository"] == str(root)
    else:
        assert prov["git_commit"] == "unknown"


def test_git_of_a_directory_that_is_no_checkout_is_unknown(tmp_path):
    out = engine._git(tmp_path / "a" / "b")
    assert out == {"repository": None, "commit": "unknown", "dirty": "unknown"}


def test_git_of_a_checkout_names_its_commit_and_whether_it_is_dirty(tmp_path):
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.org"]
    root = tmp_path / "repo"
    (root / "src" / "pkg").mkdir(parents=True)
    subprocess.run([*git, "init", "-q", str(root)], check=True)
    (root / "src" / "pkg" / "a.py").write_text("x = 1\n")
    subprocess.run([*git, "-C", str(root), "add", "."], check=True)
    subprocess.run([*git, "-C", str(root), "commit", "-q", "-m", "m"], check=True)
    commit = subprocess.run(
        [*git, "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    clean = engine._git(root / "src" / "pkg")
    assert clean["commit"] == commit and clean["dirty"] is False
    assert Path(clean["repository"]).resolve() == root.resolve()
    (root / "src" / "pkg" / "a.py").write_text("x = 2\n")
    assert engine._git(root / "src" / "pkg")["dirty"] is True


def test_git_failures_leave_the_provenance_unknown(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    (root / "src" / "pkg").mkdir(parents=True)
    (root / ".git").mkdir()

    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(128, "git")

    monkeypatch.setattr(subprocess, "run", fail)
    out = engine._git(root / "src" / "pkg")
    assert (
        out["commit"] == "unknown"
        and out["dirty"] == "unknown"
        and out["repository"] == str(root.resolve())
    )
    monkeypatch.setattr("shutil.which", lambda name: None)
    assert engine._git(root / "src" / "pkg")["repository"] is None


def test_the_zero_extension_of_the_contiguous_distance():
    k = np.array([[2, 1, 0, 0]])
    d = np.array([[3.0, 2.0, np.nan, np.nan]])
    out = engine.to_d0(d, k, 5)
    assert out.dtype == np.uint16 and out.tolist() == [[3, 2, 0, 0]]
    with pytest.raises(ValueError, match="NaN must mark exactly the layers with k = 0"):
        engine.to_d0(np.array([[3.0, 2.0, 1.0, np.nan]]), k, 5)
    with pytest.raises(ValueError, match="integers in 1..n"):
        engine.to_d0(np.array([[3.0, 9.0, np.nan, np.nan]]), k, 5)
    with pytest.raises(ValueError, match="integers in 1..n"):
        engine.to_d0(np.array([[3.5, 2.0, np.nan, np.nan]]), k, 5)
    assert engine.to_d0(np.full((1, 2), np.nan), np.zeros((1, 2), int), 5).tolist() == [[0, 0]]


def test_importing_the_simulation_first_or_the_engine_first_both_work():
    code = "import sys; from sparsegf2.study import {0}; print({0}.__name__)"
    for first in ("simulate", "engine"):
        out = subprocess.run(
            [sys.executable, "-c", code.format(first)], capture_output=True, text=True, timeout=110
        )
        assert out.returncode == 0, out.stderr
        assert out.stdout.strip().endswith(first)
