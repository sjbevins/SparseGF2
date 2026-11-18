"""(The graph law of the Watts-Strogatz bank, kept verbatim: the bank's sampler. tests/study/test_laws.py checks that
it draws the bank's graphs bit for bit, against recorded edge digests. Do not edit the law here.)

Canonical graph laws of the ws-beta study: ``ws-range2-vertex-major/2`` (the bank's: Olfati-Saber's
rewiring operator in vertex-major order, the protocol's ``olfati-range2-vertexmajor-v1``) and
``ws-range2-offset-major/1``.

Owned-slot, degree-four ring model (``notes/WS_Olfati_Saber_study.pdf``, section 1; D32):

* the ring of initial degree 4 has 2n owned slots: slot ``(u, r)`` owns the original edge
  ``(u, (u + r) % n)``, for ``u = 0, ..., n-1`` and ``r in (1, 2)``;
* the law fixes the order the slots are visited in (``slot_order``):
  - vertex-major (``VERTEX_MAJOR``, the default): ``u = 0, ..., n-1``, and for each ``u`` the
    slots ``r = 1`` then ``r = 2``; the protocol's order (Olfati-Saber's operator fixes no order);
  - offset-major (``OFFSET_MAJOR``): ``r = 1`` for ``u = 0, ..., n-1``, then ``r = 2`` for
    ``u = 0, ..., n-1``; the order of Watts and Strogatz (1998), networkx and
    ``sparsegf2.graphs.watts_strogatz``, kept for comparisons with the offset-major survey;
* in ``sample_beta`` each of the 2n slots makes an independent Bernoulli(beta) attempt;
  in ``sample_fixed_m`` a uniform m-subset of the 2n slots is the set of attempted slots;
* upon an attempted slot, the replacement endpoint is chosen uniformly from the *current*
  nonneighbors of the owned source ``u`` (the original edge is still present, so the
  source itself and its current neighbors are excluded), and only then is the original
  edge deleted and the new edge ``(u, w)`` added;
* ``attempted_m`` counts every attempted slot, including blocked attempts (a source with
  no current nonneighbors, which can only happen at extreme m for small n).

The two orders give different laws at fixed m (protocol Prop. 2.4), and every statement of
the protocol holds for either. The result is always a simple graph with exactly 2n edges and
degree at least 2 at every vertex. ``m = 0`` reproduces the ring exactly.

All randomness comes from the package's xoshiro256** streams
(``sparsegf2._kernel.rng``): the seed is a tuple of 32-bit words, the Bernoulli draw is
``next_double(rng) < beta`` (the double of the exact rational), and uniform integer draws
are ``next_below(rng, bound)``. Fixed-m slot subsets are the first m entries of a
Fisher--Yates shuffle driven by ``next_below``: exactly uniform over the C(2n, m) subsets.
The offset-major law is the law of ``sparsegf2.graphs.watts_strogatz(n, 4, beta)``, which
draws the same endpoint by rejection, so the two give different graphs from one seed.

Changing any rule above requires a new law version; records saved under different
versions must not be mixed.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np

from sparsegf2._kernel.rng import next_below, next_double, seed_state
from sparsegf2.study.identity import (  # the shared conventions of the v1.4 sweeps
    _WORD_MASK,
    CIRCUIT_SEED_TAG,
    SEED_LIMIT,
    token_words,
)

__all__ = [
    "ANCHOR_GRAPH_SEED_TAG",
    "EDGE_BYTES_MAGIC",
    "FIXEDM_GRAPH_SEED_TAG",
    "GENERATOR_VERSION",
    "LAWS",
    "MEASUREMENT_SEED_TAG",
    "OFFSET_MAJOR",
    "RUN_SEED_RULE",
    "GraphSample",
    "anchor_graph_seed",
    "canonical_edge_bytes",
    "circuit_seed",
    "edge_sha256",
    "fixed_m_graph_seed",
    "measurement_words",
    "sample_beta",
    "sample_fixed_m",
    "slot_order",
    "stratum_words",
    "validate_graph",
    "VERTEX_MAJOR",
]

#: The two laws (see the module docstring); a graph record names its law.
OFFSET_MAJOR = "ws-range2-offset-major/1"
VERTEX_MAJOR = "ws-range2-vertex-major/2"
LAWS = (OFFSET_MAJOR, VERTEX_MAJOR)
#: The default law: the bank's (D32).
GENERATOR_VERSION = VERTEX_MAJOR

#: The 7-word run-seed rule of the bank: (CIRCUIT_SEED_TAG, master_circuit_seed, n,
#: stratum_lo, stratum_hi, meas_lo, meas_hi); the measurement master seed enters through
#: its own domain words, and the phase-free engine draws no outcome stream.
RUN_SEED_RULE = "ws-bank-stratum-local-stride/2"

#: Domain tags (32-bit words, ``b".."`` read big-endian), disjoint from the v1.4 tags.
ANCHOR_GRAPH_SEED_TAG = int.from_bytes(b"WSB1", "big")
FIXEDM_GRAPH_SEED_TAG = int.from_bytes(b"WSB2", "big")
MEASUREMENT_SEED_TAG = int.from_bytes(b"WSMS", "big")

#: Magic prefix of the bytes whose SHA-256 is an edge digest.
EDGE_BYTES_MAGIC = b"WSB2EDGES1\x00"


def _seed_word(value: int, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < SEED_LIMIT:
        raise ValueError(f"{what}: use an unsigned 32-bit integer, got {value!r}")
    return value


def _words(seed: Any) -> tuple[int, ...]:
    """A seed given as one 32-bit word or a tuple of them."""
    if isinstance(seed, (list, tuple)):
        return tuple(_seed_word(w, "seed word") for w in seed)
    return (_seed_word(seed, "seed"),)


def slot_order(n: int, law: str = GENERATOR_VERSION) -> list[tuple[int, int]]:
    """The 2n owned slots ``(u, (u + r) % n)`` in the law's order: offset-major (r outer, u inner)
    or vertex-major (u outer, r inner)."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 5:
        raise ValueError(f"n: use an integer size >= 5, got {n!r}")
    if law == OFFSET_MAJOR:
        return [(u, (u + r) % n) for r in (1, 2) for u in range(n)]
    if law == VERTEX_MAJOR:
        return [(u, (u + r) % n) for u in range(n) for r in (1, 2)]
    raise ValueError(f"law: use one of {LAWS}, got {law!r}")


def canonical_edge_bytes(edges: Any) -> bytes:
    """The canonical bytes of a simple graph's edge list (sorted, ``a < b``)."""
    pairs = sorted((int(a), int(b)) for a, b in edges)
    out = bytearray(EDGE_BYTES_MAGIC)
    for a, b in pairs:
        out += a.to_bytes(8, "little")
        out += b.to_bytes(8, "little")
    return bytes(out)


def edge_sha256(edges: Any) -> str:
    return hashlib.sha256(canonical_edge_bytes(edges)).hexdigest()


def validate_graph(n: int, edges: Any, attempted_m: int) -> None:
    """The invariants of the law: 2n distinct edges, no loops, degree >= 2, m in range."""
    pairs = sorted((int(a), int(b)) for a, b in edges)
    if len(pairs) != 2 * n:
        raise AssertionError(f"expected 2n = {2 * n} edges, got {len(pairs)}")
    if len(set(pairs)) != len(pairs) or any(a >= b for a, b in pairs):
        raise AssertionError("edges must be unique canonical pairs a < b")
    degree = [0] * n
    for a, b in pairs:
        if not (0 <= a < n and 0 <= b < n) or a == b:
            raise AssertionError(f"loop or out-of-range edge ({a}, {b})")
        degree[a] += 1
        degree[b] += 1
    if min(degree) < 2:
        raise AssertionError(f"degree below 2: {min(degree)}")
    if not 0 <= attempted_m <= 2 * n:
        raise AssertionError(f"attempted_m out of range: {attempted_m}")


@dataclass(frozen=True)
class GraphSample:
    """One generated graph and everything needed to reproduce it."""

    n: int
    edges: tuple[tuple[int, int], ...]
    attempted_m: int
    seed: tuple[int, ...]
    generator_version: str
    edge_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "edges": [list(p) for p in self.edges],
            "attempted_m": self.attempted_m,
            "seed": list(self.seed),
            "generator_version": self.generator_version,
            "edge_sha256": self.edge_sha256,
        }


def _build(
    n: int, seed: tuple[int, ...], attempts: set[int], attempted_m: int, law: str
) -> GraphSample:
    """The sequential endpoint rule on the given attempted slots (both samplers share it)."""
    order = slot_order(n, law)
    if len(attempts) != attempted_m:
        raise ValueError("attempted_m does not match the attempted slots")
    adj = [set((u + r) % n for r in (1, 2, n - 1, n - 2)) for u in range(n)]
    # Endpoints have their own domain, independent of the attempt/subset stream.
    rng = seed_state((int.from_bytes(b"WSEP", "big"), *seed))
    for s, (u, v0) in enumerate(order):
        if s not in attempts:
            continue
        nonneighbors = [w for w in range(n) if w != u and w not in adj[u]]
        if not nonneighbors:
            continue  # blocked: the attempt is recorded, no edge moves
        w = nonneighbors[int(next_below(rng, len(nonneighbors)))]
        adj[u].discard(v0)
        adj[v0].discard(u)
        adj[u].add(w)
        adj[w].add(u)
    edge_set = set()
    for u in range(n):
        for v in adj[u]:
            edge_set.add((min(u, v), max(u, v)))
    edges = tuple(sorted(edge_set))
    validate_graph(n, edges, attempted_m)
    return GraphSample(n, edges, attempted_m, seed, law, edge_sha256(edges))


def sample_beta(
    n: int, beta: Fraction | str, seed: tuple[int, ...], law: str = GENERATOR_VERSION
) -> GraphSample:
    """The ring with each of the 2n owned slots attempted independently, Bernoulli(beta)."""
    beta = Fraction(beta)
    if not 0 <= beta <= 1:
        raise ValueError(f"beta: use a rational in [0, 1], got {beta!r}")
    _seed_word(n, "n")
    seed = _words(seed)
    beta_float = float(beta)
    rng = seed_state(seed)
    attempts = set()
    for s in range(2 * n):
        if next_double(rng) < beta_float:
            attempts.add(s)
    return _build(n, seed, attempts, len(attempts), law)


def sample_fixed_m(
    n: int, m: int, seed: tuple[int, ...], law: str = GENERATOR_VERSION
) -> GraphSample:
    """The ring with a uniform m-subset of the 2n owned slots attempted (same endpoint rule)."""
    if isinstance(m, bool) or not isinstance(m, int) or not 0 <= m <= 2 * n:
        raise ValueError(f"m: use an integer in [0, 2n] = [0, {2 * n}], got {m!r}")
    seed = _words(seed)
    rng = seed_state(seed)
    perm = np.arange(2 * n, dtype=np.int64)
    for i in range(2 * n - 1, 0, -1):  # Fisher--Yates: exactly uniform
        j = int(next_below(rng, i + 1))
        perm[i], perm[j] = perm[j], perm[i]
    attempts = set(int(v) for v in perm[:m])
    return _build(n, seed, attempts, m, law)


# ---------------------------------------------------------------------------
# seeds of the bank
# ---------------------------------------------------------------------------


def stratum_words(kind: str, key: Any) -> tuple[int, int]:
    """The two 32-bit words that name a stratum inside a seed.

    ``("anchor", beta)`` gives the beta's token words (the v1.4 convention);
    ``("fixed_m", m)`` gives the 8 bytes of ``blake2b(b"WSBM:<m>")`` split little-endian.
    """
    if kind == "anchor":
        return token_words(Fraction(key))  # type: ignore[arg-type]
    if kind == "fixed_m":
        h = int.from_bytes(
            hashlib.blake2b(f"WSBM:{int(key)}".encode("ascii"), digest_size=8).digest(),
            "little",
        )
        return h & _WORD_MASK, h >> 32
    raise ValueError(f"unknown stratum kind {kind!r}; use 'anchor' or 'fixed_m'")


def measurement_words(master_measurement_seed: int) -> tuple[int, int]:
    """The domain words of the measurement master seed (its own namespace)."""
    _seed_word(master_measurement_seed, "master_measurement_seed")
    h = int.from_bytes(
        hashlib.blake2b(
            f"WSMS:{MEASUREMENT_SEED_TAG}:{master_measurement_seed}".encode("ascii"),
            digest_size=8,
        ).digest(),
        "little",
    )
    return h & _WORD_MASK, h >> 32


def anchor_graph_seed(
    master_graph_seed: int, n: int, beta: Fraction | str, g: int
) -> tuple[int, ...]:
    """Seed of graph ``g`` of the anchor stratum ``(n, beta)``: six words, WSB1 tag."""
    _seed_word(master_graph_seed, "master_graph_seed")
    _seed_word(n, "n")
    _seed_word(g, "g")
    lo, hi = stratum_words("anchor", beta)
    return (ANCHOR_GRAPH_SEED_TAG, master_graph_seed, n, lo, hi, g)


def fixed_m_graph_seed(master_graph_seed: int, n: int, m: int, g: int) -> tuple[int, ...]:
    """Seed of graph ``g`` of the fixed-m stratum ``(n, m)``: six words, WSB2 tag."""
    _seed_word(master_graph_seed, "master_graph_seed")
    _seed_word(n, "n")
    _seed_word(g, "g")
    lo, hi = stratum_words("fixed_m", m)
    return (FIXEDM_GRAPH_SEED_TAG, master_graph_seed, n, lo, hi, g)


def circuit_seed(
    master_circuit_seed: int,
    n: int,
    stratum: tuple[str, Any],
    master_measurement_seed: int,
) -> tuple[int, ...]:
    """The 7-word run seed of a trajectory on the stratum (``("anchor", beta)`` or
    ``("fixed_m", m)``); same at every rate (masks are nested), per ``RUN_SEED_RULE``."""
    _seed_word(master_circuit_seed, "master_circuit_seed")
    _seed_word(n, "n")
    _seed_word(master_measurement_seed, "master_measurement_seed")
    kind, key = stratum
    lo, hi = stratum_words(kind, key)
    mlo, mhi = measurement_words(master_measurement_seed)
    return (CIRCUIT_SEED_TAG, master_circuit_seed, n, lo, hi, mlo, mhi)


def stream_index(g: int, c: int, stride: int) -> int:
    """u = g * stride + c, the engine's int64 trajectory index."""
    if isinstance(g, bool) or not isinstance(g, int) or g < 0:
        raise ValueError(f"g: use a non-negative integer, got {g!r}")
    if isinstance(c, bool) or not isinstance(c, int) or c < 0:
        raise ValueError(f"c: use a non-negative integer, got {c!r}")
    if isinstance(stride, bool) or not isinstance(stride, int) or stride < 1:
        raise ValueError(f"stride: use a positive integer, got {stride!r}")
    u = g * stride + c
    if u > 2**63 - 1:
        raise ValueError(f"trajectory index {u} does not fit the engine's int64 indices")
    return u
