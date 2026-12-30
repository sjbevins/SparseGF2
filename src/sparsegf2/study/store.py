"""Stored trajectories: one folder per condition (n, beta, p), one file per segment.

<data>/conditions/n<nnnn>_<stratum tag>_p<p>/      (tag b<beta key>, or m<mmmm> for a fixed-m stratum)
    seg-t<t_from>-<t_to>-<part>.npz   one segment: some rows simulated over layers t_from..t_to
    condition.json                    the condition's identity (what every segment must agree with; compared
                                      without the stratum's derived theta, same_identity)

A segment holds, for each of its rows (one trajectory, graph g and circuit c):
    g, c (int64)              the trajectory (its engine index is u = g * 2^32 + c)
    first_passage (int32)     rows x (n + 1): the first layer t <= t_to with k(t) <= l, or -1 (not by t_to)
    final_layer (int64)       the last layer simulated: t_to, or the layer where the row stopped (its purification,
                              or under a stop rule the layer the rule ended it)
    stopped (bool)            under a stop rule only: the rule ended the row (below)
    dcont_starts (int32), dcont_values (uint16), dcont_ptr (int64)   when d_cont is recorded: row i's contiguous
        distance over t_from..t_to as runs, starting at layers dcont_starts[ptr[i]:ptr[i+1]] with the values beside
        them; 0 wherever k = 0 (no code)
    nlog_starts (int32), nlog_values (uint16), nlog_ptr (int64)   when N_log is recorded: row i's N_log =
        #{q : I(q:R) > 0} over t_from..t_to as runs, as d_cont's; 0 wherever k = 0
    first_touch (int32)       when first touches are recorded: rows x n, the first layer in which qubit q took part in
                              a gate or a measurement, or -1 if not by the row's final_layer (it replaces the row's
                              earlier value, as first_passage does)
    site_layers (int32), site_information (uint8)   when I(i:R) is recorded: the diagnostic layers L of the segment
                              (t_from <= L <= t_to), and rows x layers x n values I(q:R) in {0, 1, 2}, UNKNOWN_SITE
                              (255) at a layer after the row's stop by the rule (0 after its purification: no code)
    x_<kind>_<name>           when an extra record (study/extras.py: at_depths, erasure, prefix_information) is
                              recorded: rows x layers x ... arrays of the kind at its layers L of the segment
                              (t_from <= L <= t_to; the layers and the kind's settings are in the header's
                              "extras": {kind: {"layers": [...], "params": {...}}}; no key without them)
    header                    JSON: the identity, t_from, t_to, the engine, "dcont_cap": c when d_cont was
                              recorded capped (the values are then min(d_cont, c); no key: the full distance), and
                              "stop": {"at_least": c, "not_before": H1} when the stop rule ran (no key: no rule)
A base segment (t_from = 0) holds new rows. An extension (t_from > 0) continues rows that were not purified by
t_from - 1 (the end of their previous segment) over t_from..t_to, and replaces their first passages. Once purified a
row is known at every later layer (k = 0 and d_cont = 0 for good), so only unpurified rows are ever extended. read()
merges the segments row by row.

Change points are exact (encode then decode returns the same array, values and dtype); tests/storage_check.py measured
them.

A stop rule (circuit.stop_at_distance) ends a row at the first layer t >= H1 by which d_cont >= c was seen (k > 0
there), and the segment marks it "stopped": its final_layer is that layer, below t_to, or t_to itself when the rule's
condition first held there (the engine then simply reaches its last layer). Such a row is known only over
0..final_layer: k and d_cont after it are unknown (its first passages hold -1 beyond it, and its stored runs of d_cont
hold the value of the stop layer to t_to, which no reader may use). A stopped row is complete and never extended.
Each row's known extent is read()'s "known": final_layer, or ANY_DEPTH for a purified row (k = 0 and d_cont = 0 for
good, so known at every depth).

A capped segment answers only "is d_cont >= q?" for q <= c. read() caps every segment of a condition at the smallest
cap among them, so a condition's d_cont is either the full distance at every layer or min(d_cont, c) at every layer;
require() refuses it to a reader that needs more.

N_log, the first touches and I(i:R) ("N_log", "first_touch" and "site_information" in "record") are read by read() with
want_nlog, want_touch and want_sites; "nlog" and "touch" say whether every segment holds them, "site_layers" lists the
diagnostic layers any segment holds. What is known of each, row by row:
    N_log      as d_cont: over 0..known (0 for good after purification; after a rule stop the stored runs hold the
               stop layer's value, which no reader may use)
    I(i:R)     read()'s site_information (rows x site_layers x n): the stored value, or 0 at a layer after the row's
               purification; UNKNOWN_SITE wherever it is not known (after a rule stop, beyond the layers simulated
               for a row, or at a layer not recorded for it)
    N_bare(t)  from the first touches, over 0..final_layer only, also for a purified row (its gates go on but are not
               simulated), and at every later layer once it is 0 (it never rises): bare_counts(), bare_known()
The extra records are read by read() with want_extras (below). A segment that holds none has no "extras" in its header
and no x_ arrays, so folders written before them read as before.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import sys
import threading
import time
import uuid
from contextlib import contextmanager, nullcontext
from fractions import Fraction
from pathlib import Path
from typing import Any, cast

import numpy as np

STRIDE = 2**32  # u = g * STRIDE + c, the bank's trajectory index
ANY_DEPTH = 2**62  # read()'s "known" of a purified row: it is known at every depth
UNKNOWN_SITE = (
    255  # an I(i:R) entry that is not known (after a rule stop, or not recorded for the row)
)


def condition_dir(data: Path, n: int, tag: str, p: str) -> Path:
    return Path(data) / "conditions" / f"n{n:04d}_{tag}_p{p}"


# the stratum fields of an identity derived from the others: theta = arcsin(sqrt(beta)) is a float from math.asin,
# which is not correctly rounded on every platform, so its last digit can differ between the OS that wrote a folder
# and the one that grows it. The stratum's exact key and beta string identify it; theta is stored, never compared.
DERIVED = ("theta",)


def identity_key(identity: dict) -> dict:
    """A condition's identity as it is compared (a copy, JSON types): without the derived stratum fields (DERIVED)."""
    out = json.loads(json.dumps(identity))
    stratum = out.get("stratum")
    if isinstance(stratum, dict):
        for key in DERIVED:
            stratum.pop(key, None)
    return out


def same_identity(a: dict, b: dict) -> bool:
    """Whether two identities are the same condition (identity_key: every field but the derived theta)."""
    return identity_key(a) == identity_key(b)


# change points ----------------------------------------------------------------------------------


def encode_runs(dense: np.ndarray, t_from: int = 0):
    """Rows of per-layer values (layers t_from, t_from + 1, ...) -> (starts, values, ptr): row i's runs begin at the
    absolute layers starts[ptr[i]:ptr[i+1]] and hold values[ptr[i]:ptr[i+1]]."""
    starts, values, ptr = [], [], [0]
    for row in dense:
        s = np.concatenate([[0], np.flatnonzero(np.diff(row)) + 1])
        starts.append((s + t_from).astype(np.int32))
        values.append(row[s])
        ptr.append(ptr[-1] + len(s))
    if not starts:
        return np.zeros(0, np.int32), np.zeros(0, dense.dtype), np.zeros(1, np.int64)
    return (
        np.concatenate(starts),
        np.concatenate(values).astype(dense.dtype),
        np.array(ptr, dtype=np.int64),
    )


def decode_runs(starts, values, ptr, t_from: int, t_to: int) -> np.ndarray:
    """The rows' values at layers t_from..t_to from their runs."""
    rows = len(ptr) - 1
    out = np.empty((rows, t_to - t_from + 1), dtype=values.dtype)
    for i in range(rows):
        s = starts[ptr[i] : ptr[i + 1]].astype(np.int64) - t_from
        v = values[ptr[i] : ptr[i + 1]]
        out[i] = np.repeat(v, np.diff(np.append(s, t_to - t_from + 1)))
    return out


def k_of(first_passage: np.ndarray, t_to: int) -> np.ndarray:
    """k(t) at layers 0..t_to from the first passages, exactly: the number of thresholds l not yet crossed by t."""
    fp = np.asarray(first_passage)
    rows, thresholds = fp.shape
    k = np.zeros((rows, t_to + 1), dtype=np.int32)
    r, ell = np.nonzero((fp >= 0) & (fp <= t_to))
    np.add.at(k, (r, fp[r, ell]), 1)
    np.cumsum(k, axis=1, out=k)
    return thresholds - k


def truncate_touch(touch: np.ndarray, t: int) -> np.ndarray:
    """First touches as stored by a segment ending at layer t (a touch after t is not yet seen: -1)."""
    return np.where(np.asarray(touch) > t, -1, touch).astype(np.int32)


def bare_counts(touch: np.ndarray, T: int) -> np.ndarray:
    """N_bare(t) at t = 0..T (rows x (T + 1), int64): the qubits with no first touch by layer t (touch -1 or > t). It is
    exact over 0..final_layer of each row and, past it, exact only where it is 0 (bare_known)."""
    touch = np.atleast_2d(np.asarray(touch, dtype=np.int64))
    rows, n = touch.shape
    ordered = np.sort(np.where(touch < 0, np.iinfo(np.int64).max, touch), axis=1)
    t = np.arange(T + 1)
    out = np.empty((rows, T + 1), dtype=np.int64)
    for i in range(rows):
        out[i] = n - np.searchsorted(ordered[i], t, side="right")
    return out


def bare_known(counts: np.ndarray, final_layer) -> np.ndarray:
    """Where bare_counts() is known: at t <= final_layer, and wherever the count is 0 (it never rises)."""
    t = np.arange(counts.shape[1])
    return (t[None, :] <= np.asarray(final_layer)[:, None]) | (counts == 0)


def runs_dense(row, start, value, rows: int, T: int) -> np.ndarray:
    """Per-layer values (rows x (T + 1), uint16) from read()'s flat runs of d_cont or N_log (dcont_dense)."""
    return dcont_dense(row, start, value, rows, T)


def sites_cover(stored: dict, layers) -> bool:
    """Whether the stored segments (read()'s "site_segments") hold I(i:R) at each of `layers` that they cover: a
    segment over t_from..t_to must hold every one of them in t_from..t_to. Rows whose segments end before a layer
    are continued (extend) or known there (purified: 0), so only a missing layer inside a segment needs a rerecord."""
    for t_from, t_to, held in stored["site_segments"]:
        if not {L for L in layers if t_from <= L <= t_to} <= set(held):
            return False
    return True


# segments ---------------------------------------------------------------------------------------


def write_segment(
    folder: Path,
    identity: dict,
    t_from: int,
    t_to: int,
    engine: dict,
    g,
    c,
    first_passage,
    final_layer,
    dcont=None,
    dcont_cap: int | None = None,
    stop: dict | None = None,
    stopped=None,
    nlog=None,
    sites=None,
    first_touch=None,
    extras=None,
) -> Path:
    """Write one segment atomically (a temporary file, then a rename): a crash never leaves a partial segment.
    dcont_cap: the cap the contiguous distance was recorded with (None: the full distance); stop: the stop rule the
    rows ran under, {"at_least": c, "not_before": H1} (None: none), and stopped (one bool per row, with stop only):
    the rows it ended. nlog: N_log's runs (starts, values, ptr) as dcont's; sites: (layers, rows x layers x n uint8)
    of I(i:R); first_touch: rows x n; extras: the extra records, kind -> {"layers", "params", "arrays": {name: rows x
    layers x ...}} (extras.collect), layers within t_from..t_to."""
    folder.mkdir(parents=True, exist_ok=True)
    ident_path = folder / "condition.json"
    text = json.dumps(identity, indent=1, sort_keys=True)
    if ident_path.exists():  # kept as written; compared without the derived theta (same_identity)
        if not same_identity(json.loads(ident_path.read_text(encoding="utf-8")), identity):
            raise ValueError(f"{folder}: identity differs from the stored condition.json")
    else:
        _atomic_write(ident_path, text.encode("utf-8"))
    arrays = {
        "g": np.asarray(g, np.int64),
        "c": np.asarray(c, np.int64),
        "first_passage": np.asarray(first_passage, np.int32),
        "final_layer": np.asarray(final_layer, np.int64),
    }
    if dcont is not None:
        arrays["dcont_starts"], arrays["dcont_values"], arrays["dcont_ptr"] = dcont
    if nlog is not None:
        arrays["nlog_starts"], arrays["nlog_values"], arrays["nlog_ptr"] = nlog
    if sites is not None:
        layers, values = sites
        values = np.asarray(values, dtype=np.uint8)
        if values.ndim != 3 or values.shape[:2] != (len(arrays["g"]), len(layers)):
            raise ValueError("site_information must be rows x layers x n")
        if any(not t_from <= L <= t_to for L in layers):
            raise ValueError(
                f"site layers {list(layers)} outside the segment's layers {t_from}..{t_to}"
            )
        arrays["site_layers"], arrays["site_information"] = np.asarray(layers, np.int32), values
    if first_touch is not None:
        arrays["first_touch"] = np.asarray(first_touch, np.int32)
    held_extras = {}
    for kind, e in (extras or {}).items():
        layers = [int(L) for L in e["layers"]]
        if any(not t_from <= L <= t_to for L in layers):
            raise ValueError(
                f"{kind} layers {layers} outside the segment's layers {t_from}..{t_to}"
            )
        for name, a in e["arrays"].items():
            a = np.asarray(a)
            if a.ndim < 2 or a.shape[:2] != (len(arrays["g"]), len(layers)):
                raise ValueError(f"{kind} {name} must be rows x layers x ...")
            arrays[f"x_{kind}_{name}"] = a
        held_extras[kind] = {"layers": layers, "params": e["params"]}
    if (stop is None) != (stopped is None):
        raise ValueError(
            "a segment written under a stop rule needs its rows' stopped flags, and only then"
        )
    if stopped is not None:
        arrays["stopped"] = np.asarray(stopped, dtype=bool)
    header = {
        "identity": identity,
        "t_from": t_from,
        "t_to": t_to,
        "engine": engine,
        "rows": int(len(arrays["g"])),
    }
    if dcont is not None and dcont_cap is not None:
        header["dcont_cap"] = int(dcont_cap)
    if held_extras:
        header["extras"] = held_extras
    if stop is not None:
        header["stop"] = {"at_least": int(stop["at_least"]), "not_before": int(stop["not_before"])}
    arrays["header"] = np.frombuffer(
        json.dumps(header, sort_keys=True).encode("utf-8"), dtype=np.uint8
    )
    part = 1 + max((int(q.stem.split("-")[3]) for q in segments(folder)), default=-1)
    path = folder / f"seg-t{t_from:09d}-{t_to:09d}-{part:05d}.npz"
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **cast(Any, arrays))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return path


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def segments(folder: Path) -> list[Path]:
    """The segment files in the order they were written (by depth, then part)."""
    return sorted(
        Path(folder).glob("seg-t*.npz"),
        key=lambda q: (int(q.stem.split("-")[1][1:]), int(q.stem.split("-")[3])),
    )


_SITE_ARRAYS = ("site_information",)


def read_segment(
    path: Path,
    want_dcont: bool = True,
    want_nlog: bool | None = None,
    want_touch: bool | None = None,
    want_sites: bool | None = None,
    want_extras: bool = False,
) -> tuple[dict, dict]:
    """A segment's arrays (without the contiguous distance unless want_dcont; without N_log's runs, the first touches
    and I(i:R) unless want_nlog, want_touch, want_sites, which default to want_dcont; without the extra records
    unless want_extras) and its header, with has_dcont, has_nlog, has_touch, site_layers (the diagnostic layers it
    holds) and extras ({kind: {"layers", "params"}} of the extra records it holds)."""
    want_nlog = want_dcont if want_nlog is None else want_nlog
    want_touch = want_dcont if want_touch is None else want_touch
    want_sites = want_dcont if want_sites is None else want_sites
    with np.load(path, allow_pickle=False) as z:
        keep = [
            k
            for k in z.files
            if k not in ("header", "site_layers")
            and (want_dcont or not k.startswith("dcont_"))
            and (want_nlog or not k.startswith("nlog_"))
            and (want_touch or k != "first_touch")
            and (want_sites or k not in _SITE_ARRAYS)
            and (want_extras or not k.startswith("x_"))
        ]
        arrays = {k: z[k] for k in keep}
        header = json.loads(bytes(z["header"]).decode("utf-8"))
        header["has_dcont"] = "dcont_starts" in z.files
        header["has_nlog"] = "nlog_starts" in z.files
        header["has_touch"] = "first_touch" in z.files
        header["site_layers"] = (
            [int(x) for x in z["site_layers"]] if "site_layers" in z.files else []
        )
        header.setdefault("dcont_cap", None)
        header.setdefault("stop", None)
        header["extras"] = _canonical_extras(header.get("extras") or {})
    return arrays, header


def _canonical_extras(held: dict) -> dict:
    """A segment header's extra records with their settings in canonical form (extras.canonical_params), so segments
    written with the same settings listed in another order read as one record."""
    from sparsegf2.study import extras as extras_mod

    return {
        kind: {**e, "params": extras_mod.canonical_params(kind, e["params"])}
        for kind, e in held.items()
    }


def read(
    folder: Path,
    want_dcont: bool = False,
    want_nlog: bool = False,
    want_touch: bool = False,
    want_sites: bool = False,
    want_extras: bool = False,
) -> dict:
    """A condition's trajectories over every stored segment, one entry per row:
        g, c, first_passage (as of the row's last segment), final_layer, to (the last layer the row's segments cover),
        purified (k = 0 by `to`), stopped (ended by the stop rule at final_layer), known (the deepest layer the row
        is known at: final_layer, or ANY_DEPTH when purified).
    With want_dcont, the runs of every row as flat arrays sorted by row then layer: dcont_row (the row's index),
    dcont_start, dcont_value. Also: identity, engines (the engine ids of the segments), dcont (recorded in every
    segment), dcont_cap (the smallest cap among the segments, None when every one holds the full distance; the values
    are then capped at it in every segment), stop (the stop rule of the segments, None without one), and known_to,
    the deepest layer at which every row is known (None when every row is purified, so known at any depth).

    The other observables (module docstring): nlog and touch (N_log, the first touches: recorded in every segment),
    site_layers (the diagnostic layers any segment holds, sorted) and site_segments ((t_from, t_to, layers) of each
    segment, for sites_cover). With want_nlog (when nlog), N_log's runs as nlog_row, nlog_start, nlog_value; with
    want_touch (when touch), first_touch (int32, rows x n, as of the row's last segment); with want_sites (when some
    segment holds a layer), site_information (uint8, rows x site_layers x n; UNKNOWN_SITE where not known) and
    site_held (bool, rows x site_layers: whether the row's segment stored the layer; there even an UNKNOWN_SITE entry
    is what was recorded, after a rule stop, and a rerun must give it too). A want
    whose observable is not stored adds nothing (no error, unlike want_dcont).

    The extra records: "extras_segments" ((t_from, t_to, {kind: {"layers", "params"}}) of each segment, for
    extras_cover) and "any" ({"d_cont", "N_log", "first_touch": whether some segment holds it, for a reader that
    must refuse a folder where only some do}); with want_extras, "extras": kind -> {"layers" (sorted union),
    "params", "arrays" ({name: rows x layers x ...}), "held" (bool, rows x layers: the row's segment stored the
    layer)}, where a layer that was not stored for a row holds the canonical value of a layer without a code
    (extras.canonical): right for a row purified by then, which no extension continues, and held says which are
    stored."""
    paths = segments(folder)
    if not paths:
        raise FileNotFoundError(f"{folder}: no stored segment")
    index: dict[tuple[int, int], int] = {}
    g: list = []
    c: list = []
    fp: list = []
    final: list = []
    to: list = []
    halted: list = []
    touches: list = []
    rids, starts, values = [], [], []
    nrids, nstarts, nvalues = [], [], []
    site_parts, site_segments = [], []  # (rows, layers, values) per segment holding I(i:R)
    identity, engines, dcont, caps, stops = None, set(), True, [], set()
    nlog, touch = True, True
    some = {"d_cont": False, "N_log": False, "first_touch": False}
    extra_parts: dict = {}  # kind -> [(rows, layers, params, arrays)]
    extras_segments = []
    for path in paths:
        a, h = read_segment(path, want_dcont, want_nlog, want_touch, want_sites, want_extras)
        if identity is None:
            identity = h["identity"]
        elif not same_identity(h["identity"], identity):
            raise ValueError(f"{path}: identity differs from the condition's other segments")
        engines.add(h["engine"]["id"])
        dcont &= h["has_dcont"]
        nlog &= h["has_nlog"]
        touch &= h["has_touch"]
        some["d_cont"] |= h["has_dcont"]
        some["N_log"] |= h["has_nlog"]
        some["first_touch"] |= h["has_touch"]
        extras_segments.append((int(h["t_from"]), int(h["t_to"]), h["extras"]))
        site_segments.append((int(h["t_from"]), int(h["t_to"]), tuple(h["site_layers"])))
        if h["has_dcont"] and h["dcont_cap"] is not None:
            caps.append(int(h["dcont_cap"]))
        stops.add(json.dumps(h["stop"], sort_keys=True))
        rows = np.empty(len(a["g"]), np.int64)
        for j in range(len(a["g"])):
            key = (int(a["g"][j]), int(a["c"][j]))
            if h["t_from"] == 0:
                if key in index:
                    raise ValueError(f"{folder}: trajectory (g, c) = {key} is stored twice")
                index[key] = rows[j] = len(g)
                g.append(key[0])
                c.append(key[1])
                fp.append(a["first_passage"][j])
                final.append(int(a["final_layer"][j]))
                to.append(h["t_to"])
                halted.append(bool(a["stopped"][j]) if "stopped" in a else False)
                touches.append(a["first_touch"][j] if "first_touch" in a else None)
                continue
            i = index.get(key)
            if i is None or to[i] != h["t_from"] - 1 or fp[i][0] >= 0 or halted[i]:
                raise ValueError(
                    f"{path}: row (g, c) = {key} does not continue an unpurified, unstopped row ending at "
                    f"layer {h['t_from'] - 1}"
                )
            rows[j] = i
            fp[i], final[i], to[i] = a["first_passage"][j], int(a["final_layer"][j]), h["t_to"]
            halted[i] = bool(a["stopped"][j]) if "stopped" in a else False
            touches[i] = a["first_touch"][j] if "first_touch" in a else None
        if want_dcont and h["has_dcont"]:
            rids.append(np.repeat(rows, np.diff(a["dcont_ptr"])))
            starts.append(a["dcont_starts"].astype(np.int64))
            values.append(a["dcont_values"])
        if want_nlog and h["has_nlog"]:
            nrids.append(np.repeat(rows, np.diff(a["nlog_ptr"])))
            nstarts.append(a["nlog_starts"].astype(np.int64))
            nvalues.append(a["nlog_values"])
        if want_sites and h["site_layers"]:
            site_parts.append((rows, h["site_layers"], a["site_information"]))
        if want_extras:
            for kind, e in h["extras"].items():
                pre = f"x_{kind}_"
                got = {k[len(pre) :]: v for k, v in a.items() if k.startswith(pre)}
                extra_parts.setdefault(kind, []).append((rows, e["layers"], e["params"], got))
    if len(stops) > 1:
        raise ValueError(
            f"{folder}: its segments were written under different stop rules: {sorted(stops)}"
        )
    fp_arr = np.array(fp, dtype=np.int32)
    to_arr = np.array(to, dtype=np.int64)
    final_arr = np.array(final, dtype=np.int64)
    purified = fp_arr[:, 0] >= 0
    stopped = np.array(halted, dtype=bool)
    odd = (~purified & ~stopped & (final_arr < to_arr)) | (stopped & purified)
    if odd.any():
        raise ValueError(
            f"{folder}: {int(odd.sum())} rows end where neither purification nor the stop rule ended "
            "them (unpurified, not stopped, final_layer below their last segment's layer; or stopped and "
            "purified)"
        )
    known = np.where(purified, ANY_DEPTH, final_arr)
    out = {
        "g": np.array(g, np.int64),
        "c": np.array(c, np.int64),
        "first_passage": fp_arr,
        "final_layer": final_arr,
        "to": to_arr,
        "purified": purified,
        "stopped": stopped,
        "known": known,
        "identity": identity,
        "engines": engines,
        "dcont": dcont,
        "dcont_cap": min(caps) if caps else None,
        "stop": json.loads(next(iter(stops))),
        "known_to": int(known[~purified].min()) if (~purified).any() else None,
        "nlog": nlog,
        "touch": touch,
        "site_segments": site_segments,
        "site_layers": sorted({L for _, _, held in site_segments for L in held}),
        "extras_segments": extras_segments,
        "any": some,
    }
    if want_extras and extra_parts:
        out["extras"] = _merge_extras(extra_parts, len(g), int((identity or {})["n"]), folder)
    if want_nlog and nlog:
        rid, st, val = np.concatenate(nrids), np.concatenate(nstarts), np.concatenate(nvalues)
        order = np.lexsort((st, rid))
        out["nlog_row"], out["nlog_start"], out["nlog_value"] = rid[order], st[order], val[order]
    if want_touch and touch:
        out["first_touch"] = np.array(touches, dtype=np.int32).reshape(len(g), -1)
    if want_sites and out["site_layers"]:
        layers = out["site_layers"]
        n = site_parts[0][2].shape[2]
        sites = np.full((len(g), len(layers), n), UNKNOWN_SITE, dtype=np.uint8)
        stored_at = np.zeros((len(g), len(layers)), dtype=bool)
        at = {L: b for b, L in enumerate(layers)}
        for rows, held, vals in site_parts:
            for j, L in enumerate(held):
                sites[rows, at[L]] = vals[:, j]
                stored_at[rows, at[L]] = True
        t0 = fp_arr[:, 0]
        for b, L in enumerate(
            layers
        ):  # no code after purification: I(i:R) = 0 at every later layer
            sites[(t0 >= 0) & (t0 <= L), b] = 0
        out["site_information"], out["site_held"] = sites, stored_at
    if want_dcont:
        if not dcont:
            raise KeyError(f"{folder}: d_cont was not recorded")
        rid, st, val = np.concatenate(rids), np.concatenate(starts), np.concatenate(values)
        if caps:  # one meaning for the whole condition: min(d_cont, the smallest cap)
            val = np.minimum(val, np.asarray(min(caps), dtype=val.dtype))
        order = np.lexsort((st, rid))
        out["dcont_row"], out["dcont_start"], out["dcont_value"] = rid[order], st[order], val[order]
    return out


def _merge_extras(parts: dict, rows: int, n: int, folder) -> dict:
    """read()'s "extras": the segments' arrays of each kind joined over the union of their layers (see read)."""
    from sparsegf2.study import extras as extras_mod

    out = {}
    for kind, segs in parts.items():
        params = segs[0][2]
        if any(q[2] != params for q in segs):
            raise ValueError(
                f"{folder}: the segments hold {kind} records with different settings "
                f"({json.dumps([q[2] for q in segs], sort_keys=True)})"
            )
        layers = sorted({L for _, ls, _, _ in segs for L in ls})
        at = {L: b for b, L in enumerate(layers)}
        held = np.zeros((rows, len(layers)), dtype=bool)
        arrays = {
            name: extras_mod.fill(kind, name, params, n, (rows, len(layers)))
            for name in extras_mod.arrays(kind, params, n)
        }
        for ridx, ls, _, got in segs:
            for j, L in enumerate(ls):
                held[ridx, at[L]] = True
                for name, a in got.items():
                    arrays[name][ridx, at[L]] = a[:, j]
        out[kind] = {"layers": layers, "params": params, "arrays": arrays, "held": held}
    return out


def extras_cover(stored: dict, extras: dict) -> str | None:
    """Why the stored segments (read()'s "extras_segments") do not hold the extra records asked (extras: kind ->
    {"layers", "params"}, as extras.at gives them), or None when they do: a segment over t_from..t_to must hold, for
    every kind asked, each of the asked layers within t_from..t_to, with settings that cover the ones asked (extras.covers)
    (larger ordering counts and region sizes than asked are kept (a stored record is never shrunk)."""
    from sparsegf2.study import extras as extras_mod

    for kind, want in extras.items():
        for t_from, t_to, have in stored["extras_segments"]:
            need = {L for L in want["layers"] if t_from <= L <= t_to}
            got = have.get(kind)
            if got is None:
                if need:
                    return f"{kind} at layer(s) {sorted(need)}"
                continue
            if not need <= set(got["layers"]):
                return f"{kind} at layer(s) {sorted(need - set(got['layers']))}"
            if not extras_mod.covers(got["params"], want["params"]):
                return f"{kind} with more orderings, a larger region size or other settings"
    return None


class Capped(ValueError):
    """A condition's contiguous distance is stored capped below what a reader needs."""


def require(stored: dict, folder: Path, at_least: int | None = None) -> None:
    """Refuse a condition whose d_cont is stored capped (stored: read()'s result) unless the reader only asks whether
    d_cont >= q for q <= at_least (the cap c answers exactly those: min(d_cont, c) >= q iff d_cont >= q)."""
    cap = stored.get("dcont_cap")
    if cap is not None and (at_least is None or cap < at_least):
        need = (
            "the full contiguous distance"
            if at_least is None
            else f"d_cont >= {at_least} to be decidable"
        )
        raise Capped(
            f"{folder}: d_cont is stored capped at {cap} (min(d_cont, {cap}) at every layer); this needs "
            f'{need}: record "d_cont" without a cap (or with a larger one) and run `run` to rerecord it'
        )


def dcont_dense(row, start, value, rows: int, T: int) -> np.ndarray:
    """Per-layer contiguous distance (rows x (T + 1), uint16) from read()'s flat runs; a run lasts to the row's next
    start, its last run to T (a row that stopped at purification holds its last value, 0, to T; a row the stop rule
    ended holds its stop layer's value, which is not its d_cont after that layer: read()'s "known")."""
    out = np.zeros((rows, T + 1), dtype=np.uint16)
    nxt = np.append(start[1:], T + 1)
    last = np.append(row[1:] != row[:-1], True)
    nxt[last] = T + 1
    for r, s, e, v in zip(row, start, np.minimum(nxt, T + 1), value, strict=False):
        if s <= T:
            out[r, s:e] = v
    return out


def replace_condition(folder: Path, fresh: Path) -> None:
    """Put the condition folder `fresh` (complete, written beside it) in place of `folder`."""
    old = folder.with_name(folder.name + ".old")
    if old.exists():
        shutil.rmtree(old)
    if folder.exists():
        os.replace(folder, old)
    os.replace(fresh, folder)
    if old.exists():
        shutil.rmtree(old)


MARKER = ".writing.json"  # <data>/: the command writing the folder now, readable from every machine that shares it
HEARTBEAT_SECONDS = 15.0  # the writer renews its marker this often
STALE_SECONDS = 300.0  # a marker not renewed for this long was left by a writer that ended (a crash, a machine asleep)


class Busy(RuntimeError):
    """Another command is writing the data folder."""


def machine() -> dict:
    """This machine, as a marker names it. Windows and a Linux sandbox on the same computer are two machines: neither
    sees the other's OS lock."""
    return {"host": socket.gethostname(), "platform": sys.platform}


def marker(folder: Path) -> dict | None:
    """The data folder's marker (None without one), with "age", the seconds since its writer last renewed it, and
    "this_machine"."""
    try:
        m = json.loads((Path(folder) / MARKER).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(m, dict):
        return None
    m.pop("token", None)
    return m | {
        "age": round(time.time() - float(m.get("heartbeat", 0.0)), 1),
        "this_machine": {k: m.get(k) for k in ("host", "platform")} == machine(),
    }


def foreign_writer(folder: Path) -> dict | None:
    """The marker of a command writing the folder from another machine now (renewed within STALE_SECONDS), or None.
    A marker of this machine never is: here the OS lock decides, and a marker found while that lock is free was left
    by a crash."""
    m = marker(folder)
    return m if m and not m["this_machine"] and m["age"] <= STALE_SECONDS else None


def describe_writer(m: dict) -> str:
    return (
        f"`{m.get('command', '?')}` on {m.get('host', '?')} ({m.get('platform', '?')}), process "
        f"{m.get('pid', '?')}, since {m.get('started_text', '?')}, renewed {max(m['age'], 0.0):.0f} s ago"
    )


def _write_marker(path: Path, mark: dict, tries: int = 1) -> None:
    """The marker with a fresh heartbeat, replaced whole (a reader never sees half of one). A write that fails (the
    file held open by a reader, on Windows) is tried again at the next renewal."""
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    for attempt in range(tries):
        try:
            tmp.write_text(
                json.dumps(mark | {"heartbeat": time.time()}, indent=1) + "\n", encoding="utf-8"
            )
            os.replace(tmp, path)
            return
        except OSError:
            if attempt + 1 < tries:
                time.sleep(0.2)


@contextmanager
def _marked(folder: Path, command: dict):
    """This writer's marker: written now, renewed by a thread every HEARTBEAT_SECONDS, removed on exit if it is still
    this writer's."""
    started = time.time()
    mark = {
        **command,
        **machine(),
        "pid": os.getpid(),
        "token": uuid.uuid4().hex,
        "started": started,
        "started_text": time.strftime("%Y-%m-%d %H:%M:%S %z", time.localtime(started)),
    }
    path = folder / MARKER
    stop = threading.Event()

    def renew() -> None:
        while not stop.wait(HEARTBEAT_SECONDS):
            try:
                cur = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(cur, dict) and cur.get("token") != mark["token"]:
                    return
            except FileNotFoundError:
                pass
            except (OSError, ValueError):
                continue
            _write_marker(path, mark)

    _write_marker(path, mark, tries=5)
    beat = threading.Thread(target=renew, name="data-folder-marker", daemon=True)
    beat.start()
    try:
        yield
    finally:
        stop.set()
        beat.join(timeout=10)
        for _attempt in range(5):
            try:
                if json.loads(path.read_text(encoding="utf-8")).get("token") == mark["token"]:
                    path.unlink()
                break
            except FileNotFoundError:
                break
            except (OSError, ValueError):
                time.sleep(0.2)
        path.with_name(f"{path.name}.tmp-{os.getpid()}").unlink(missing_ok=True)


@contextmanager
def lock(folder: Path, command: dict | None = None):
    """An OS-held lock on the data folder (.lock), released on exit or termination: one writer at a time (the bank's
    run_lock). Another machine that shares the folder (Clank's sandbox and Windows) does not see the OS lock, so a
    writer (`command`: what it runs) also keeps a marker (MARKER), renewed every HEARTBEAT_SECONDS and removed on exit,
    and the lock is refused while another machine's marker is fresh."""
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a+b") as fh:
        fh.seek(0, 2)
        if fh.tell() == 0:
            fh.write(b"0")
            fh.flush()
        fh.seek(0)
        try:
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise Busy(f"another command is writing {folder}") from None
        try:
            other = foreign_writer(folder)
            if other:
                raise Busy(
                    f"another command is writing {folder}: {describe_writer(other)}. Another machine's lock is "
                    f"not visible here, but its marker {MARKER} is; a marker not renewed for "
                    f"{STALE_SECONDS / 60:.0f} minutes (its machine slept or crashed) is ignored"
                )
            with _marked(folder, command) if command is not None else nullcontext():
                yield
        finally:
            fh.seek(0)
            if sys.platform == "win32":
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(fh, fcntl.LOCK_UN)


def p_float(p: str) -> float:
    return float(Fraction(p))
