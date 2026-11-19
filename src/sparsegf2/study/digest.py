"""Canonical digests of stored trajectories, conditions and data folders (the bit-for-bit criterion).

A digest says "these are exactly the numbers the simulation produced", independent of how they were stored: how the
rows were split into chunks and segments, how many threads wrote them, the file compression and the segment headers
(the engine id included). A row grown by extension digests the same as the same row run to the final depth in one go.
The digests are computed from what ``store.read`` returns, so they cover every record kind the store knows; a kind a
folder does not hold is simply not encoded, which lets old folders (first passages and d_cont only) digest too.

The encoding (version 1; a reader can reimplement it from this text)
--------------------------------------------------------------------
Primitives. All integers are little-endian. ``str(s)`` is the UTF-8 bytes of s preceded by its byte length as a
uint32. ``arr(name, a, dtype)`` is the byte ``0x41`` ("A"), ``str(name)``, ``str(dtype)`` where dtype is numpy's
little-endian code (``<i4``, ``<i8``, ``<u2``, ``|u1``), the ndim as a uint8, each dimension as an int64, then the
elements in C order as that dtype with nothing between them.

Trajectory digest = sha256 of, in this order,
    ``str("sparsegf2.study.digest/1")``
    ``str(n)`` (decimal), ``str(stratum key)``, ``str(p)`` (the decimal string of the condition), ``str(g)``,
    ``str(c)``                                         the identity (n, stratum key, p, graph, circuit)
    ``arr("first_passage", int32[n + 1])``             k's first passages, -1 where not reached; as of the row's last
                                                       segment, so an extension replaced the earlier ones
    ``arr("final_layer", int64[1])``                   the last layer simulated: the row's extent, or its purification
    ``arr("stopped", uint8[1])``                       only when a stop rule ran: 1 if the rule ended the row
    ``arr("dcont_cap", int64[1])``                     only when d_cont is recorded: its cap, or -1 (the full distance)
    ``arr("dcont_starts", int32[r])``, ``arr("dcont_values", uint16[r])``
                                                       only when d_cont is recorded: the row's runs (below)
    ``arr("nlog_starts", int32[r])``, ``arr("nlog_values", uint16[r])``      only when N_log is recorded: as d_cont
    ``arr("first_touch", int32[n])``                   only when first touches are recorded
    ``arr("site_layers", int32[L])``, ``arr("site_information", uint8[L, n])``
                                                       only when I(i:R) is recorded: the condition's diagnostic layers
                                                       and the row's values at them (255: not known)

Extra records (the same version 1: a folder without them digests as before, byte for byte). For each kind a folder
holds (``at_depths``, ``erasure``, ``prefix_information``; study/extras.py), in this order, after the lines above:
    ``str("<kind> settings")``, ``str(json)``         the kind's settings as compact JSON with sorted keys
                                                       (``{"cap": null, "observables": ["d_cont"]}``, ...)
    ``arr("<kind>_layers", int32[L])``                 the condition's layers of the kind (every stored one)
    ``arr("<kind>_<name>", dtype[L, ...])``            each array of the kind in name order, the row's slice: at_depths
                                                       dcont, nlog (uint16, L); erasure counts (int64, L x w), hist
                                                       (uint32, L x (n + 2)), hist_levels (uint32, L x levels x
                                                       (n + 2)), nlog (uint16, L), words (uint64, L x N x width),
                                                       held (uint8, L); prefix_information info (int16, L x (n + 1)).
                                                       A layer a purified row was not stored at holds the values of
                                                       a layer without a code (extras.canonical).
A folder that holds a record kind in some segments but not in all of those that must hold it (d_cont, N_log or first
touches in only some segments) is refused with a ValueError naming the condition and the kind, not digested without it.

Runs. A run list is the row's change points of d_cont (or N_log): the layers where its value changes, with the new
values, from the first layer 0. Segment boundaries are not change points: two consecutive runs with the same value
are one run. Runs that start after the row's ``final_layer`` are dropped (a stopped row's values after its stop are
unknown, and a purified row's are 0 and stay so). d_cont's values are those ``store.read`` returns: capped at the
smallest cap among the segments.

Condition digest = sha256 of ``str("sparsegf2.study.digest/1 condition")`` and the 32-byte trajectory digests sorted
ascending (as bytes) and concatenated. Dataset digest = the same over the condition digests, with ``str("... dataset")``.
Because the identity is inside every trajectory digest, equal digests mean the same trajectories of the same
conditions, whatever order the rows or conditions were stored in.
"""

from __future__ import annotations

import hashlib
import json
import struct
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from sparsegf2.study import extras, store

VERSION = "sparsegf2.study.digest/1"


def _str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<I", len(b)) + b


def _arr(name: str, a, dtype: str) -> bytes:
    x = np.ascontiguousarray(a, dtype=np.dtype(dtype).newbyteorder("<"))
    head = b"A" + _str(name) + _str(dtype) + struct.pack("<B", x.ndim)
    head += b"".join(struct.pack("<q", d) for d in x.shape)
    return head + x.tobytes()


def _runs(rows, starts, values, final_layer, n_rows: int):
    """Per row: (starts int32, values uint16) of the merged runs, dropping those after the row's final layer.
    rows, starts, values are read()'s flat arrays sorted by row then start."""
    first = np.ones(len(rows), dtype=bool)
    first[1:] = rows[1:] != rows[:-1]
    keep = first | (values != np.concatenate([values[:1], values[:-1]]))
    keep &= starts <= final_layer[rows]
    keep |= first  # a row always keeps its first run
    r, s, v = rows[keep], starts[keep], values[keep]
    bounds = np.searchsorted(r, np.arange(n_rows + 1))
    return [(s[bounds[i] : bounds[i + 1]], v[bounds[i] : bounds[i + 1]]) for i in range(n_rows)]


def read_condition(folder: Path) -> dict:
    """What store.read returns for every record kind the folder holds (its extra records included). A kind that only
    some segments hold is an error naming the condition and the kind (a digest must not silently leave it out)."""
    folder = Path(folder)
    held: dict[str, list[bool]] = {"d_cont": [], "N_log": [], "first touches": []}
    for path in store.segments(folder):
        with np.load(path, allow_pickle=False) as z:  # the names of the arrays only
            held["d_cont"].append("dcont_starts" in z.files)
            held["N_log"].append("nlog_starts" in z.files)
            held["first touches"].append("first_touch" in z.files)
    for kind, flags in held.items():
        if any(flags) and not all(flags):
            raise ValueError(
                f"{folder.name}: {kind} is recorded in {sum(flags)} of {len(flags)} segments, so a digest would "
                "leave it out of the rows of the others: record it again (`sparsegf2 study run` rerecords it)"
            )
    return store.read(folder, all(held["d_cont"]), True, True, True, want_extras=True)


def trajectory_digests(stored: dict) -> list[bytes]:
    """The digest (32 bytes) of every row of a condition read by read_condition, in row order."""
    ident = stored["identity"]
    head = (
        _str(VERSION)
        + _str(str(ident["n"]))
        + _str(str(ident["stratum"]["key"]))
        + _str(str(ident["p"]))
    )
    rows = len(stored["g"])
    final = np.asarray(stored["final_layer"], dtype=np.int64)
    dcont = (
        _runs(stored["dcont_row"], stored["dcont_start"], stored["dcont_value"], final, rows)
        if ("dcont_row" in stored)
        else None
    )
    nlog = (
        _runs(stored["nlog_row"], stored["nlog_start"], stored["nlog_value"], final, rows)
        if ("nlog_row" in stored)
        else None
    )
    cap = -1 if stored["dcont_cap"] is None else int(stored["dcont_cap"])
    out = []
    for i in range(rows):
        parts = [
            head,
            _str(str(int(stored["g"][i]))),
            _str(str(int(stored["c"][i]))),
            _arr("first_passage", stored["first_passage"][i], "<i4"),
            _arr("final_layer", [final[i]], "<i8"),
        ]
        if stored["stop"] is not None:
            parts.append(_arr("stopped", [int(stored["stopped"][i])], "|u1"))
        if dcont is not None:
            parts += [
                _arr("dcont_cap", [cap], "<i8"),
                _arr("dcont_starts", dcont[i][0], "<i4"),
                _arr("dcont_values", dcont[i][1], "<u2"),
            ]
        if nlog is not None:
            parts += [
                _arr("nlog_starts", nlog[i][0], "<i4"),
                _arr("nlog_values", nlog[i][1], "<u2"),
            ]
        if "first_touch" in stored:
            parts.append(_arr("first_touch", stored["first_touch"][i], "<i4"))
        if "site_information" in stored:
            parts += [
                _arr("site_layers", stored["site_layers"], "<i4"),
                _arr("site_information", stored["site_information"][i], "|u1"),
            ]
        for kind in sorted(stored.get("extras", {})):
            e = stored["extras"][kind]
            parts += [
                _str(f"{kind} settings"),
                _str(json.dumps(e["params"], sort_keys=True, separators=(",", ":"))),
                _arr(f"{kind}_layers", e["layers"], "<i4"),
            ]
            parts += [
                _arr(f"{kind}_{name}", e["arrays"][name][i], extras.dtype_of(kind, name))
                for name in sorted(e["arrays"])
            ]
        out.append(hashlib.sha256(b"".join(parts)).digest())
    return out


def combine(kind: str, digests: Iterable[bytes]) -> bytes:
    """The digest of a set: sha256 of the kind's label and the sorted member digests."""
    h = hashlib.sha256(_str(f"{VERSION} {kind}"))
    for d in sorted(digests):
        h.update(d)
    return h.digest()


def condition_digest(trajectories: Iterable[bytes]) -> bytes:
    return combine("condition", trajectories)


def dataset_digest(conditions: Iterable[bytes]) -> bytes:
    return combine("dataset", conditions)


def condition_folders(data: Path) -> list[Path]:
    """The condition folders of a data folder that hold at least one segment, sorted by name."""
    return sorted(p for p in (Path(data) / "conditions").glob("*") if store.segments(p))


def digest_folder(data: Path, sample: int = 0) -> dict:
    """{"digest": dataset digest, "conditions": {name: {"digest", "trajectories", "sample": [{"g", "c", "digest"}]}}}
    (hex strings). The sample is `sample` rows spread evenly over the condition's rows sorted by (g, c)."""
    conditions: dict[str, dict] = {}
    heads: list[bytes] = []
    for folder in condition_folders(data):
        s = read_condition(folder)
        digs = trajectory_digests(s)
        order = np.lexsort((s["c"], s["g"]))
        pick = (
            order[np.unique(np.linspace(0, len(order) - 1, min(sample, len(order))).astype(int))]
            if sample > 0
            else []
        )
        heads.append(condition_digest(digs))
        conditions[folder.name] = {
            "digest": heads[-1].hex(),
            "trajectories": len(digs),
            "sample": [
                {"g": int(s["g"][i]), "c": int(s["c"][i]), "digest": digs[i].hex()} for i in pick
            ],
        }
    return {
        "digest": dataset_digest(heads).hex(),
        "conditions": conditions,
    }
