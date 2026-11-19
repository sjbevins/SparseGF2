"""What names the simulator, and the contiguous distance's zero extension.

The record is taken once, when this module is imported, and ENGINE_ID is its id; record() (also called engine())
returns a copy of it. It holds everything a trajectory depends on besides its condition and graph: the sparsegf2
version, the fingerprint of the kernel sources, a hash of the engine modules (mipt.py, graphs.py) plus the source
text of ``simulate.build_circuit``, a hash of the Clifford tables the kernel is called with, and the NumPy and
llvmlite versions. ``id`` (16 hex digits) names it.

The id is provenance, not the criterion of equality. A data folder refuses segments written under a different id
until `verify --adopt` has replayed stored trajectories identically and recorded this engine in resolved/engines.json;
what says two folders hold the same trajectories is the canonical digest (digest.py). The id depends on the *source
text* of ``simulate.build_circuit`` (hashed as written): reformatting or re-commenting that function changes the id
without changing a trajectory, and `verify --adopt` is then how an existing folder keeps being extended. The git
commit and dirty flag of the SparseGF2 checkout (when the package is one), Numba and Python versions are recorded
beside the id and never change it.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

ENGINE_MODULES = (
    "mipt.py",
    "graphs.py",
)  # the sparsegf2 modules outside the kernels that define a trajectory
CLIFFORD_TABLES = (
    "_H_INDEX",
    "_CX_INDEX",
    "LIN1",
    "ANF1",
    "IDENTITY_SYM1",
    "LIN2",
    "ANF2",
    "IDENTITY_SYM2",
)
ID_KEYS = (
    "sparsegf2",
    "kernel_fingerprint",
    "sources_sha256",
    "clifford_tables_sha256",
    "libraries",
)
ZERO_EXTENSION = "d0-zero-after-purification/1"  # the bank's: d_cont = 0 wherever k = 0


def _clifford_tables_sha256() -> str:
    from sparsegf2 import mipt
    from sparsegf2.clifford import num_cliffords

    h = hashlib.sha256()
    for name in CLIFFORD_TABLES:
        arr = np.ascontiguousarray(getattr(mipt, name))
        h.update(f"{name} {arr.dtype.str} {arr.shape}\n".encode("ascii") + arr.tobytes())
    h.update(f"num_cliffords(2) {int(num_cliffords(2))}\n".encode("ascii"))
    return h.hexdigest()


def _git(package_dir: Path) -> dict:
    out: dict = {"repository": None, "commit": "unknown", "dirty": "unknown"}
    try:
        root = package_dir.resolve().parents[1]
        git = shutil.which("git")
        if git is None or not (root / ".git").exists():
            return out
        out["repository"] = str(root)
        kw: Any = dict(
            capture_output=True, encoding="utf-8", errors="replace", timeout=60, check=True
        )
        commit = subprocess.run([git, "-C", str(root), "rev-parse", "HEAD"], **kw).stdout.strip()
        if re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit):
            out["commit"] = commit
        status = subprocess.run(
            [git, "--no-optional-locks", "-C", str(root), "status", "--porcelain"], **kw
        )
        out["dirty"] = bool(status.stdout.strip())
    except (OSError, IndexError, subprocess.SubprocessError, ValueError):
        pass
    return out


def _take() -> dict:
    """Read the sources and the libraries once and build the record."""
    import llvmlite
    import numba

    import sparsegf2
    from sparsegf2._version import __version__
    from sparsegf2.study import simulate

    try:
        from sparsegf2._kernel import _cache

        fingerprint = _cache._KernelLocator.imported_fingerprint or _cache.fingerprint(
            _cache.kernel_sources()
        )
    except (ImportError, AttributeError):  # pragma: no cover - a build without the cache module
        h = hashlib.sha256()
        for path in sorted((Path(sparsegf2.__file__).parent / "_kernel").glob("*.py")):
            h.update(path.name.encode() + b"\n" + path.read_bytes())
        fingerprint = h.hexdigest()
    h = hashlib.sha256()
    for name in ENGINE_MODULES:
        h.update(name.encode() + b"\n" + (Path(sparsegf2.__file__).parent / name).read_bytes())
    h.update(
        b"simulate.build_circuit\n" + inspect.getsource(simulate.build_circuit).encode("utf-8")
    )
    rec: dict = {
        "sparsegf2": __version__,
        "kernel_fingerprint": fingerprint,
        "sources_sha256": h.hexdigest(),
        "clifford_tables_sha256": _clifford_tables_sha256(),
        "libraries": {"numpy": np.__version__, "llvmlite": llvmlite.__version__},
        "zero_extension": ZERO_EXTENSION,
    }
    rec["id"] = hashlib.sha256(
        json.dumps({k: rec[k] for k in ID_KEYS}, sort_keys=True).encode()
    ).hexdigest()[:16]
    git = _git(Path(sparsegf2.__file__).parent)
    rec["provenance"] = {
        "git_commit": git["commit"],
        "git_dirty": git["dirty"],
        "git_repository": git["repository"],
        "numba": numba.__version__,
        "python": sys.version.split()[0],
    }
    return rec


_RECORD: dict = _take()
ENGINE_ID: str = _RECORD["id"]


def record() -> dict:
    """The engine record (taken once, at import; a copy); "id" names it."""
    return json.loads(json.dumps(_RECORD))


engine = record  # NEXT's name for it


def to_d0(d: np.ndarray, k: np.ndarray, n: int) -> np.ndarray:
    """The contiguous distance as uint16 with 0 wherever k = 0, audited: where k > 0 the probe's value is an integer
    in 1..n, where k = 0 it is NaN (no code)."""
    live = k > 0
    if np.any(np.isnan(d) != ~live):
        raise ValueError("contiguous distance: NaN must mark exactly the layers with k = 0")
    vals = d[live]
    if vals.size and (np.any(vals != np.round(vals)) or vals.min() < 1 or vals.max() > n):
        raise ValueError("contiguous distance: expected integers in 1..n where k > 0")
    out = np.zeros(d.shape, dtype=np.uint16)
    out[live] = vals.astype(np.uint16)
    return out
