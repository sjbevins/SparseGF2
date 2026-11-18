"""Fast, exact draws of the graph laws of laws.py (the bank's law, a verbatim copy that is not edited).

laws._build chooses each replacement endpoint as nonneighbors[next_below(rng, len(nonneighbors))], where
nonneighbors, the source's current non-neighbors in increasing order, is built by scanning all n vertices: O(n) per
attempted slot, O(n^2) per graph at beta = 1 (one core: 0.08 s at n = 1024, 0.29 s at 2048, 1.15 s at 4096, 97% of it
in that scan). build() finds the same k-th smallest non-neighbor from the source's neighbors alone (about four), with
the same draws in the same order, so every graph is the same bit for bit (tests/study/test_fastgraph.py compares them with
laws's samplers and points.sample_irrational over sizes, betas, theta points, fixed m and blocked attempts).

draw(stratum, n, g, master_graph_seed) is what simulate draws graphs with; stratum.graph(...) stays the reference
(`survey verify` compares stored graphs with it).
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np

from sparsegf2.study import laws as wgs
from sparsegf2.study import points as points_mod

_ENDPOINT_TAG = int.from_bytes(b"WSEP", "big")  # laws._build's endpoint stream


def build(
    n: int, seed: tuple[int, ...], attempts: set[int], law: str = wgs.GENERATOR_VERSION
) -> np.ndarray:
    """laws._build's graph on the attempted slots: its edges (a < b, sorted) as an int64 array (2n x 2)."""
    adj = [{(u + 1) % n, (u + 2) % n, (u - 1) % n, (u - 2) % n} for u in range(n)]
    rng = wgs.seed_state((_ENDPOINT_TAG, *seed))
    for s, (u, v0) in enumerate(wgs.slot_order(n, law)):
        if s not in attempts:
            continue
        nb = adj[u]
        bound = n - 1 - len(nb)  # how many non-neighbors u has (u is never its own neighbor)
        if bound <= 0:
            continue  # blocked: the attempt counts, no edge moves
        w = int(wgs.next_below(rng, bound))
        for e in sorted(
            nb | {u}
        ):  # the w-th integer of [0, n) that is neither u nor a neighbor of u
            if e > w:
                break
            w += 1
        nb.discard(v0)
        adj[v0].discard(u)
        nb.add(w)
        adj[w].add(u)
    edges = np.array(
        sorted((u, v) for u in range(n) for v in adj[u] if u < v), dtype=np.int64
    ).reshape(-1, 2)
    _validate(n, edges, len(attempts))
    return edges


def _validate(n: int, edges: np.ndarray, attempted_m: int) -> None:
    """laws.validate_graph's invariants: 2n distinct edges a < b in range, every degree at least 2."""
    if len(edges) != 2 * n:
        raise AssertionError(f"expected 2n = {2 * n} edges, got {len(edges)}")
    a, b = edges[:, 0], edges[:, 1]
    if not ((a < b).all() and (a >= 0).all() and (b < n).all()):
        raise AssertionError("edges must be pairs a < b in [0, n)")
    if (np.diff(a * n + b) <= 0).any():
        raise AssertionError("edges must be distinct and sorted")
    if np.min(np.bincount(edges.ravel(), minlength=n)) < 2:
        raise AssertionError("degree below 2")
    if not 0 <= attempted_m <= 2 * n:
        raise AssertionError(f"attempted_m out of range: {attempted_m}")


def _beta_attempts(n: int, beta: Fraction, words: tuple[int, ...]) -> set[int]:
    """laws.sample_beta's attempted slots: slot s when the s-th draw is below the double of beta."""
    beta_float = float(beta)
    rng = wgs.seed_state(words)
    return {s for s in range(2 * n) if wgs.next_double(rng) < beta_float}


def _fixed_m_attempts(n: int, m: int, words: tuple[int, ...]) -> set[int]:
    """laws.sample_fixed_m's attempted slots: the first m of its Fisher-Yates shuffle."""
    rng = wgs.seed_state(words)
    perm = list(range(2 * n))
    for i in range(2 * n - 1, 0, -1):
        j = int(wgs.next_below(rng, i + 1))
        perm[i], perm[j] = perm[j], perm[i]
    return set(perm[:m])


def draw(
    stratum, n: int, g: int, master_graph_seed: int
) -> tuple[np.ndarray, int, tuple[int, ...]]:
    """Graph g of the stratum at size n, as stratum.graph(n, g, master_graph_seed) draws it: (edges, attempted m,
    seed)."""
    seed = wgs._words(stratum.graph_seed(n, g, master_graph_seed))
    if stratum.kind == "rational":
        attempts = _beta_attempts(n, Fraction(stratum.value), seed)
    elif stratum.kind == "theta":
        attempts = points_mod.irrational_attempts(n, stratum.value, seed)
    elif stratum.kind == "fixed_m":
        attempts = _fixed_m_attempts(n, stratum.m, seed)
    else:
        raise ValueError(f"unknown stratum kind {stratum.kind!r}")
    return build(n, seed, attempts), len(attempts), seed
