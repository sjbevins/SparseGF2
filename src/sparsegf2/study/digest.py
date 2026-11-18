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
import struct
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from sparsegf2.study import store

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
    """What store.read returns for every record kind the folder holds."""
    folder = Path(folder)
    try:
        return store.read(folder, True, True, True, True)
    except KeyError:  # d_cont was not recorded in every segment: not encoded
        return store.read(folder, False, True, True, True)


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
