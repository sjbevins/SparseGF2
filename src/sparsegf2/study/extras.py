"""The extra records of a survey: observables taken at given depths only, by their own probes.

Beside "k" (the first passages), "d_cont", "N_log", "site_information" and "first_touch" of the survey, "record" can
hold three kinds that are recorded at the layers a "depths" list names (like site_information), not at every layer.
Each is a probe of the engine with its own checkpoints, so none changes a trajectory:

``at_depths``
    d_cont and/or N_log at the listed layers: ``{"name": "at_depths", "depths": [64], "observables": ["d_cont"]}``
    (``"cap": c`` records min(d_cont, c)); the observables are kept in the order d_cont, N_log whatever order the
    config lists them in (``canonical_params``). Arrays: ``dcont`` and ``nlog`` (uint16, rows x layers), 0 where k = 0.
    This is the zero-extension convention of the engine (``engine.ZERO_EXTENSION``, ``d0-zero-after-purification/1``:
    d_cont = 0 wherever k = 0, so a purified row has a defined value at every layer). It differs from the older
    per-layer script ``sim_rd.py`` of the Watts-Strogatz studies, which stored NaN there: a value read from an old
    file with NaN must be zero-extended before it is compared with these. k at the layers is read from the first
    passages, which every row stores.
``erasure``
    ``{"name": "erasure", "depths": [64], "max_size": 4, "orderings": 1000000, "logical_sites": false, "snapshots":
    false}``. Arrays, per layer: ``counts`` (int64, w = max_size values: the number of uncorrectable m-qubit regions
    for m = 1..w, every m-subset enumerated: ``mipt.uncorrectable_region_counts``), ``hist`` (uint32, n + 2 values:
    hist[d] = the number of the M orderings whose first failure has size d = 1..n + 1, ``mipt.erasure_first_failure``
    named "first_failure", whose name keys its random stream), ``hist_levels`` (uint32, levels x (n + 2): the same
    after the first 10, 100, ... orderings, as many levels as powers of ten up to M; the orderings of a run with more
    samples begin with those of a run with fewer, so a larger M extends a stored one), and with the options
    ``nlog`` (``logical_sites``: uint16) and ``words`` (``snapshots``: uint64, N x 2 ceil(N / 64) words of the
    canonical tableau of the joint state, N = 2n; ``held`` (uint8) is 0 where the row had stopped and saved nothing).
``prefix_information``
    ``{"name": "prefix_information", "depths": [8, 16]}``: I(A:R) of A = the first a qubits in the label order, for
    a = 0..n, at the listed layers: ``info`` (int16, rows x layers x (n + 1)), -1 where k = 0. It is
    S(A) + k - S(complement), with the complement's entropy read from a second pass of the same circuits with the
    system in the reverse order; k and the first passages of the two passes must be equal (else a RuntimeError).

A row purified (k = 0) before a layer holds the engine's own values there, which this module checks equal the
canonical ones (``canonical``): counts 0, every ordering failing at n + 1, N_log 0, d_cont 0, no information (-1),
no tableau. So a layer beyond the segments of a purified row is filled with them by ``store.read``.

Use: the config's entries are checked by config._record_extras, ``at(cfg, n)`` resolves them at a size,
``probes``/``collect`` run and convert a chunk (simulate.chunks), store.write_segment stores the arrays, and
``compare`` checks a rerun against stored ones. docs/STUDIES.md documents the config keys.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

KINDS = ("at_depths", "erasure", "prefix_information")
FIRST_FAILURE = (
    "first_failure"  # the probe name that keys the orderings' stream (the iid-erasure runs' name)
)
MAX_ORDERINGS = 2**32 - 1  # hist entries are uint32

DEFAULTS: dict[str, dict[str, Any]] = {
    "at_depths": {"observables": ["d_cont"], "cap": None},
    "erasure": {"max_size": 4, "orderings": 1000, "logical_sites": False, "snapshots": False},
    "prefix_information": {},
}
OBSERVABLES = ("d_cont", "N_log")


def levels_of(orderings: int) -> list[int]:
    """The prefix levels of the first-failure histogram: 10, 100, ... up to the orderings run."""
    out, x = [], 10
    while x <= orderings:
        out.append(x)
        x *= 10
    return out


def arrays(kind: str, params: dict, n: int) -> dict[str, tuple[str, tuple[int, ...]]]:
    """name -> (little-endian dtype code, shape beyond rows x layers) of the arrays a kind stores."""
    if kind == "at_depths":
        obs = params["observables"]
        return {
            **({"dcont": ("<u2", ())} if "d_cont" in obs else {}),
            **({"nlog": ("<u2", ())} if "N_log" in obs else {}),
        }
    if kind == "erasure":
        N = 2 * n
        out: dict[str, tuple[str, tuple[int, ...]]] = {
            "counts": ("<i8", (params["max_size"],)),
            "hist": ("<u4", (n + 2,)),
            "hist_levels": ("<u4", (len(levels_of(params["orderings"])), n + 2)),
        }
        if params["logical_sites"]:
            out["nlog"] = ("<u2", ())
        if params["snapshots"]:
            out["words"] = ("<u8", (N, 2 * -(-N // 64)))
            out["held"] = ("|u1", ())
        return out
    if kind == "prefix_information":
        return {"info": ("<i2", (n + 1,))}
    raise KeyError(kind)


def canonical(kind: str, name: str, params: dict, n: int) -> np.ndarray:
    """The cell of an array (shape beyond rows x layers) at a layer where the row has no code (k = 0)."""
    dtype, tail = arrays(kind, params, n)[name]
    cell = np.zeros(tail, dtype=np.dtype(dtype))
    if kind == "erasure" and name == "hist":
        cell[n + 1] = params["orderings"]
    if kind == "erasure" and name == "hist_levels":
        cell[:, n + 1] = levels_of(params["orderings"])
    if kind == "prefix_information":
        cell[:] = -1
    return cell


def resolve(spec: dict, n: int) -> list[int]:
    """The layers of a config entry's "depths" at size n, sorted."""
    d = spec["depths"]
    layers = (d.get(str(n)) or d.get("default") or []) if isinstance(d, dict) else d
    return sorted(int(x) for x in layers)


def canonical_params(kind: str, params: dict) -> dict:
    """A kind's settings in their one canonical form (a copy): at_depths lists its observables in the order of
    OBSERVABLES, whatever order a config or a stored segment wrote them in. Equal settings then compare equal (a
    grown folder stays readable) and digest equal (the settings are part of every trajectory digest)."""
    out = json.loads(json.dumps(params))
    if kind == "at_depths" and isinstance(out.get("observables"), list):
        out["observables"] = [o for o in OBSERVABLES if o in out["observables"]]
    return out


def at(cfg: dict, n: int) -> dict[str, dict]:
    """The extra records the config asks at size n: kind -> {"layers": (...), "params": {...}} (empty: none); the
    settings in canonical form (canonical_params)."""
    out = {}
    for kind, spec in (cfg.get("extras") or {}).items():
        layers = resolve(spec, n)
        if layers:
            out[kind] = {
                "layers": tuple(layers),
                "params": canonical_params(kind, {k: v for k, v in spec.items() if k != "depths"}),
            }
    return out


def upto(extras: dict | None, T: int) -> dict[str, dict]:
    """The records restricted to the layers <= T (a kind with none left is dropped)."""
    out = {}
    for kind, e in (extras or {}).items():
        layers = tuple(sorted(int(L) for L in e["layers"] if int(L) <= T))
        if layers:
            out[kind] = {"layers": layers, "params": e["params"]}
    return out


def covers(have: dict, want: dict) -> bool:
    """Whether stored settings answer the settings asked (a stored record is never shrunk): at_depths: the asked
    observables are stored, and d_cont is stored full or capped no lower than asked; erasure: at least the asked
    orderings and region size, and the options asked; prefix_information: always."""
    if "observables" in want and not set(want["observables"]) <= set(have["observables"]):
        return False
    if (
        "cap" in want
        and have["cap"] is not None
        and "d_cont" in want["observables"]
        and (want["cap"] is None or want["cap"] > have["cap"])
    ):
        return False
    for key in ("orderings", "max_size"):
        if want.get(key, 0) > have.get(key, 0):
            return False
    return all(have[key] or not want[key] for key in ("logical_sites", "snapshots") if key in want)


def merge(a: dict | None, b: dict | None) -> dict[str, dict]:
    """Two sets of records as one that covers both: the layers joined, and each setting the larger (a stored record
    is never shrunk)."""
    out: dict[str, dict] = {}
    for src in (a or {}, b or {}):
        for kind, e in src.items():
            if kind not in out:
                out[kind] = {
                    "layers": tuple(e["layers"]),
                    "params": canonical_params(kind, e["params"]),
                }
                continue
            mine = out[kind]
            mine["layers"] = tuple(sorted(set(mine["layers"]) | set(e["layers"])))
            q, r = mine["params"], e["params"]
            for key in ("orderings", "max_size"):
                if key in q:
                    q[key] = max(q[key], r[key])
            for key in ("logical_sites", "snapshots"):
                if key in q:
                    q[key] = q[key] or r[key]
            if kind == "at_depths":
                q["observables"] = [
                    o for o in OBSERVABLES if o in q["observables"] + r["observables"]
                ]
                q["cap"] = None if q["cap"] is None or r["cap"] is None else max(q["cap"], r["cap"])
    return out


def per_row_bytes(extras: dict, n: int, T: int) -> int:
    """About the bytes the probes of the records hold per row of a chunk."""
    total = 0
    for kind, e in extras.items():
        L = len([x for x in e["layers"] if x <= T])
        for _name, (dtype, tail) in arrays(kind, e["params"], n).items():
            total += L * int(np.prod(tail, dtype=np.int64)) * (np.dtype(dtype).itemsize + 8)
        if kind == "erasure":
            total += L * e["params"]["orderings"] * 8
        if kind == "prefix_information":
            total += 2 * L * (n + 1) * 8
    return int(total)


def names(kind: str) -> dict[str, str]:
    """The names of the probes a kind adds to the circuit (explicit, so they never meet the survey's own probes)."""
    if kind == "at_depths":
        return {"d_cont": "at_depths.d_cont", "N_log": "at_depths.N_log"}
    if kind == "erasure":
        return {
            "counts": "erasure.counts",
            "first_failure": FIRST_FAILURE,
            "N_log": "erasure.N_log",
            "snapshots": "erasure.snapshots",
        }
    return {"entropy_profile": "entropy_profile", "code_dimension": "code_dimension"}


def probes(extras: dict) -> list:
    """The engine probes of the records (each at its own checkpoints: the layers)."""
    from sparsegf2 import mipt

    out = []
    for kind, e in extras.items():
        layers, p, nm = list(e["layers"]), e["params"], names(kind)
        if kind == "at_depths":
            if "d_cont" in p["observables"]:
                out.append(
                    mipt.contiguous_distance(cap=p["cap"], name=nm["d_cont"], checkpoints=layers)
                )
            if "N_log" in p["observables"]:
                out.append(mipt.logical_sites(nm["N_log"], checkpoints=layers))
        elif kind == "erasure":
            out.append(
                mipt.uncorrectable_region_counts(
                    max_size=p["max_size"], name=nm["counts"], checkpoints=layers
                )
            )
            out.append(
                mipt.erasure_first_failure(
                    samples=p["orderings"], name=nm["first_failure"], checkpoints=layers
                )
            )
            if p["logical_sites"]:
                out.append(mipt.logical_sites(nm["N_log"], checkpoints=layers))
            if p["snapshots"]:
                out.append(mipt.tableau_snapshot(nm["snapshots"], checkpoints=layers))
        else:
            out.append(mipt.entropy_profile(checkpoints=layers))
            out.append(mipt.code_dimension(checkpoints=layers))
    return out


def _values(res, name: str, layers) -> np.ndarray:
    got = [int(x) for x in res.layers(name)]
    if got != list(layers):
        raise RuntimeError(f"probe {name!r} was evaluated at layers {got}, not {list(layers)}")
    return np.asarray(res.values[name], dtype=float)


def _integers(v: np.ndarray, what: str, low: int, high: int) -> np.ndarray:
    if np.isnan(v).any() or np.any(v != np.round(v)) or v.min(initial=low) < low:
        raise ValueError(f"{what}: expected integers >= {low}")
    if v.max(initial=low) > high:
        raise ValueError(f"{what}: expected integers <= {high}")
    return v.astype(np.int64)


def collect(
    res, rev, extras: dict, n: int, T: int, fp: np.ndarray, k: np.ndarray, threads=None
) -> dict[str, dict]:
    """The arrays of every record of a chunk (res: its EnsembleResult; rev: the second pass of prefix_information, or
    None; fp: the first passages, k: k at layers 0..T): kind -> {"layers", "params", "arrays": {name: rows x layers x
    ...}}. Every value is audited, and where k = 0 it must be the canonical one."""
    from sparsegf2.study import engine as engine_mod

    out = {}
    for kind, e in extras.items():
        layers, p, nm = list(e["layers"]), e["params"], names(kind)
        live = k[:, layers] > 0  # rows x layers: a code exists
        arr: dict[str, np.ndarray] = {}
        if kind == "at_depths":
            if "d_cont" in p["observables"]:
                d = _values(res, nm["d_cont"], layers)
                arr["dcont"] = engine_mod.to_d0(d, k[:, layers], n)
            if "N_log" in p["observables"]:
                v = _values(res, nm["N_log"], layers)
                arr["nlog"] = _to_nlog(v, k[:, layers], n)
        elif kind == "erasure":
            counts = _integers(_values(res, nm["counts"], layers), "region counts", 0, 2**62)
            ff = _integers(_values(res, nm["first_failure"], layers), "first failures", 1, n + 1)
            levels = levels_of(p["orderings"])
            rows = ff.shape[0]
            hist = np.zeros((rows, len(layers), n + 2), np.int64)
            hl = np.zeros((rows, len(layers), len(levels), n + 2), np.int64)
            for i in range(rows):
                for j in range(len(layers)):
                    hist[i, j] = np.bincount(ff[i, j], minlength=n + 2)
                    for a, lev in enumerate(levels):
                        hl[i, j, a] = np.bincount(ff[i, j, :lev], minlength=n + 2)
            arr = {"counts": counts, "hist": hist.astype(np.uint32)}
            arr["hist_levels"] = hl.astype(np.uint32)
            if p["logical_sites"]:
                arr["nlog"] = _to_nlog(_values(res, nm["N_log"], layers), k[:, layers], n)
            if p["snapshots"]:
                words, held = _snapshots(res, nm["snapshots"], len(layers), n, threads)
                arr["words"], arr["held"] = words, held
        else:
            if rev is None:
                raise RuntimeError("prefix_information needs the reversed pass")
            arr["info"] = _prefix(res, rev, nm, layers, n, fp, k)
        arr = {
            name: a.astype(np.dtype(arrays(kind, p, n)[name][0]), copy=False)
            for name, a in arr.items()
        }
        _check_canonical(kind, arr, p, n, live, layers)
        out[kind] = {"layers": tuple(layers), "params": p, "arrays": arr}
    return out


def _to_nlog(v: np.ndarray, k: np.ndarray, n: int) -> np.ndarray:
    from sparsegf2.study import simulate

    return simulate.to_nlog(v, k, n)


def _snapshots(res, name: str, nlayers: int, n: int, threads) -> tuple[np.ndarray, np.ndarray]:
    N = 2 * n
    width = 2 * -(-N // 64)
    rows = int(res.num_trajectories)
    words = np.zeros((rows, nlayers, N, width), np.uint64)
    held = np.zeros((rows, nlayers), np.uint8)
    for j in range(nlayers):
        for i, tab in enumerate(res.tableaux(j, name, num_threads=threads)):
            if tab is not None:
                words[i, j] = tab.words
                held[i, j] = 1
    return words, held


def _prefix(res, rev, nm: dict, layers, n: int, fp: np.ndarray, k: np.ndarray) -> np.ndarray:
    """I(A:R) of the first a qubits, a = 0..n (rows x layers x (n + 1), int16), -1 where k = 0."""
    kf = _values(res, nm["code_dimension"], layers)
    kr = _values(rev, nm["code_dimension"], layers)
    if not np.array_equal(kf, kr):
        raise RuntimeError(
            "prefix_information: k differs between the pass in the label order and the reversed one "
            f"(first row {int(np.flatnonzero((kf != kr).any(axis=1))[0])})"
        )
    if not np.array_equal(kf, k[:, layers].astype(float)):
        raise RuntimeError(
            "prefix_information: k of the probe differs from k of the first passages"
        )
    if not np.array_equal(np.asarray(res.first_passage), np.asarray(rev.first_passage)):
        raise RuntimeError("prefix_information: the reversed pass has other first passages")
    fwd = _values(res, nm["entropy_profile"], layers)
    bwd = _values(rev, nm["entropy_profile"], layers)
    info = fwd + kf[..., None] - bwd[..., ::-1]
    info = np.where(kf[..., None] > 0, info, -1)
    if np.any(info != np.rint(info)) or np.any(info < -1) or np.any(info > 2 * kf[..., None] + 1):
        raise ValueError("prefix_information: I(A:R) must be an integer in 0..2k where k > 0")
    return np.rint(info).astype(np.int16)


def _check_canonical(kind: str, arr: dict, p: dict, n: int, live: np.ndarray, layers) -> None:
    """Where k = 0 every array must hold the canonical cell (the engine's values for a purified row); the tableaux,
    which a row saves up to its last layer, are zero where it had stopped."""
    dead = ~live
    if not dead.any():
        return
    for name, a in arr.items():
        if kind == "erasure" and name == "words":
            # the state is saved up to the row's last layer (its purification included): none after it
            if np.any(a[arr["held"] == 0] != 0):
                raise ValueError("erasure: a tableau is stored where the row had stopped")
            continue
        if kind == "erasure" and name == "held":
            continue
        cell = canonical(kind, name, p, n)
        if np.any(a[dead] != cell):
            raise ValueError(f"{kind} {name}: a layer without a code (k = 0) holds other values")


def fill(kind: str, name: str, params: dict, n: int, shape: tuple[int, int]) -> np.ndarray:
    """An array (rows x layers x ...) of canonical cells, the value of every layer a purified row is not stored at."""
    cell = canonical(kind, name, params, n)
    return np.broadcast_to(cell, (*shape, *cell.shape)).copy()


def dtype_of(kind: str, name: str) -> str:
    """The little-endian dtype code of an array (the digest encodes it so)."""
    dummy: dict[str, dict[str, Any]] = {
        "at_depths": {"observables": list(OBSERVABLES), "cap": None},
        "erasure": {"max_size": 1, "orderings": 10, "logical_sites": True, "snapshots": True},
        "prefix_information": {},
    }
    return arrays(kind, dummy[kind], 16)[name][0]


def compare(
    stored: dict, ch: dict, mine: list[tuple[int, tuple[int, int], int]], upto_of: dict
) -> tuple[Any, str] | None:
    """The first row of the chunk (mine: (index in the chunk, (g, c), index in the stored rows)) whose extra records
    differ from the stored ones at the layers <= upto_of[row] that both hold (stored by read() with want_extras; held
    layers only), as ((g, c), what); None when every one agrees. Records with other parameters are compared where
    they overlap: the counts up to the smaller region size, the histogram only for equal orderings, its levels up to
    the smaller count."""
    got = ch.get("extras") or {}
    have = stored.get("extras") or {}
    for kind, s in have.items():
        c = got.get(kind)
        if c is None:
            continue
        at_c = {L: a for a, L in enumerate(c["layers"])}
        for b, L in enumerate(s["layers"]):
            a = at_c.get(L)
            if a is None:
                continue
            for j, r, i in mine:
                if upto_of[r] < L or not s["held"][i, b]:
                    continue
                for name, x in s["arrays"].items():
                    y = c["arrays"].get(name)
                    if y is None:
                        continue
                    u, v = x[i, b], y[j, a]
                    if name == "dcont":
                        caps = [
                            q for q in (s["params"]["cap"], c["params"]["cap"]) if q is not None
                        ]
                        if caps:  # compare what both hold: min(d_cont, the smaller cap)
                            u, v = np.minimum(u, min(caps)), np.minimum(v, min(caps))
                    if name == "counts":
                        m = min(len(u), len(v))
                        u, v = u[:m], v[:m]
                    elif name == "hist" and s["params"]["orderings"] != c["params"]["orderings"]:
                        continue
                    elif name == "hist_levels":
                        m = min(len(u), len(v))
                        u, v = u[:m], v[:m]
                    elif name in ("words", "held") and not (
                        s["arrays"].get("held") is not None
                        and c["arrays"].get("held") is not None
                        and s["arrays"]["held"][i, b]
                        and c["arrays"]["held"][j, a]
                    ):
                        continue
                    if not np.array_equal(u, v):
                        return r, f"{kind} {name} at layer {L}"
    return None


def slice_rows(extras: dict | None, j: int) -> dict | None:
    """The records of one row j of a chunk's extras (for one-row comparisons)."""
    if not extras:
        return None
    return {
        kind: {**e, "arrays": {name: a[j : j + 1] for name, a in e["arrays"].items()}}
        for kind, e in extras.items()
    }


def label(extras: dict | None) -> str:
    """The records in words, for status lines."""
    parts = []
    for kind, e in (extras or {}).items():
        parts.append(f"{kind} at T = {', '.join(map(str, e['layers']))}")
    return ", ".join(parts)
