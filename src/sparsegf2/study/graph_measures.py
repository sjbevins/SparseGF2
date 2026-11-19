"""The graph analysis "graph_measures": per graph, lambda_2, the mean path length, the transitivity, the attempted rewires and
the shortcuts of the Watts-Strogatz graphs of each (n, beta).

An entry of ``"graph_analyses"`` with ``"kind": "graph_measures"`` (options: analysis_options.GRAPH_MEASURES). For each
size and beta it measures graphs 0..G-1, the circuits' own graphs (``"graphs_seed": null``: the graphs the survey draws
and caches, so the measures belong to the trajectories) or graphs drawn with the config's graph law and a master seed
of their own (``"graphs_seed": <int>``: no study's circuits use them), and writes ``<data>/analysis/<name>/``:

``n<NNNN>_<tag>.npz``   one row per graph: ``g``, ``m`` (attempted rewires), ``shortcuts`` (edges of ring distance
                        above 2), ``connected`` (1/0), ``lambda2``, ``path``, ``path_sources`` (the sources the mean
                        path length averages over), ``transitivity`` (each only when asked: the "measures" option).
``measures.json``       the settings and, per (n, beta), the mean and the standard error over the graphs of each measure.
``README.md``           what was measured.

The measures, per graph (the definitions of the graph study this analysis reproduces bit for bit):

``lambda_2``       the second-smallest eigenvalue of the Laplacian L = D - A: dense (numpy eigvalsh) up to
                   ``dense_max`` vertices; above, sparse (needs scipy): Lanczos on P (L + s I)^-1 P (shift-invert,
                   s = 1e-12, P the projector off the constant vector, SuperLU in a symmetric minimum-degree order) when
                   the graph has at most ``shift_invert_max`` attempted rewires, else Lanczos on P (c I - L) P with
                   c = 2 max degree; each falls back on the other if it fails.
``path``           the mean shortest-path length over ordered pairs of distinct vertices: breadth-first search from every
                   vertex up to ``all_pairs_max`` vertices, above from ``path_sources`` random sources (without
                   replacement, an unbiased estimate of the graph's own mean; the generator is seeded with
                   (SWPS, ``seed``, n, g, the stratum's key words), so a rerun gives the same sources). NaN when the
                   graph is disconnected (``connected`` = 0).
``transitivity``   3 T / sum_v C(deg v, 2), T the number of triangles (not the average local clustering).
``m``, ``shortcuts``   the rewiring attempts of the graph's draw, and the edges of ring distance above 2.

Use: ``run(plan, spec)`` measures what is missing and returns what it did; ``status(plan, spec)`` says what is stored;
``observe(n, edges, m, source_seed, ...)`` measures one graph.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, cast

import numpy as np

from sparsegf2.study import fastgraph, simulate
from sparsegf2.study import points as points_mod

MEASURES = ("lambda_2", "path", "transitivity", "attempts", "shortcuts")
SOURCES_TAG = int.from_bytes(
    b"SWPS", "big"
)  # the tag of the generator that picks the path-length sources
SHIFT = 1e-12  # the shift of the shift-invert Lanczos


def _bfs(indptr, indices, n: int, sources: np.ndarray) -> tuple[int, bool]:
    """The sum of the distances from the sources to every vertex, and whether the searches reached all n. Breadth-first
    search level by level in numpy (no compiled code: the engine's kernels are the only ones SparseGF2 compiles)."""
    deg = np.diff(indptr)
    total, connected = 0, True
    for s in sources:
        dist = np.full(n, -1, np.int64)
        dist[s] = 0
        frontier = np.array([s], dtype=np.int64)
        level, reached = 0, 1
        while frontier.size:
            level += 1
            counts = deg[frontier]
            first = np.repeat(indptr[frontier] - (np.cumsum(counts) - counts), counts)
            nb = indices[first + np.arange(int(counts.sum()))]
            nb = np.unique(nb[dist[nb] < 0])
            dist[nb] = level
            total += level * len(nb)
            reached += len(nb)
            frontier = nb
        connected &= reached == n
    return total, connected


def _triangles(indptr, indices, n: int) -> int:
    """The number of triangles of the graph (adjacency lists sorted): the adjacent pairs among the neighbors of each
    vertex, found by degree class, each triangle counted at its three corners."""
    deg = np.diff(indptr)
    edge_keys = (
        np.repeat(np.arange(n, dtype=np.int64), deg) * n + indices
    )  # sorted: rows, then columns
    corners = 0
    for d in np.unique(deg[deg >= 2]):
        who = np.flatnonzero(deg == d)
        nbrs = indices[
            indptr[who][:, None] + np.arange(d)
        ]  # vertices of degree d x their d neighbors
        i, j = np.triu_indices(int(d), 1)
        keys = (nbrs[:, i] * n + nbrs[:, j]).ravel()  # sorted lists: nbrs[i] < nbrs[j]
        at = np.minimum(np.searchsorted(edge_keys, keys), len(edge_keys) - 1)
        corners += int(np.sum(edge_keys[at] == keys))
    return corners // 3


def _adjacency(n: int, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The symmetric adjacency lists of the graph as (indptr, indices), each row sorted."""
    src = np.concatenate([a, b])
    dst = np.concatenate([b, a])
    order = np.lexsort((dst, src))
    indptr = np.concatenate([[0], np.cumsum(np.bincount(src, minlength=n))]).astype(np.int64)
    return indptr, dst[order].astype(np.int64)


def _start(n: int, one: np.ndarray) -> np.ndarray:
    v = np.random.default_rng(12345).standard_normal(n)
    return v - one * (one @ v)


def _scipy():
    try:
        import scipy.sparse as sp
        import scipy.sparse.linalg as spla
    except ImportError:
        raise ImportError(
            "graph_measures: lambda_2 above dense_max vertices needs scipy (pip install scipy), or raise "
            '"dense_max" to the largest size'
        ) from None
    return sp, spla


def _lambda2_shift_invert(lap, n: int) -> float:  # pragma: no cover (needs scipy)
    sp, spla = _scipy()
    lu = spla.splu(
        (lap + SHIFT * sp.identity(n, format="csr")).tocsc(),
        permc_spec="MMD_AT_PLUS_A",
        diag_pivot_thresh=0.0,
        options={"SymmetricMode": True},
    )
    one = np.full(n, 1.0 / math.sqrt(n))

    def mv(v):
        v = np.ravel(v)
        w = lu.solve(v - one * (one @ v))
        return w - one * (one @ w)

    op = spla.LinearOperator((n, n), matvec=mv, dtype=np.float64)
    vals = spla.eigsh(
        op, k=2, which="LA", tol=1e-12, v0=_start(n, one), ncv=24, return_eigenvectors=False
    )
    return float(1.0 / vals.max() - SHIFT)


def _lambda2_lanczos(lap, n: int) -> float:  # pragma: no cover (needs scipy)
    _, spla = _scipy()
    c = 2.0 * float(lap.diagonal().max())
    one = np.full(n, 1.0 / math.sqrt(n))

    def mv(v):
        v = np.ravel(v)
        v = v - one * (one @ v)
        w = c * v - lap @ v
        return w - one * (one @ w)

    op = spla.LinearOperator((n, n), matvec=mv, dtype=np.float64)
    vals = spla.eigsh(
        op,
        k=2,
        which="LA",
        tol=1e-12,
        v0=_start(n, one),
        ncv=40,
        maxiter=50000,
        return_eigenvectors=False,
    )
    return float(c - vals.max())


def _lambda2_sparse(
    lap, n: int, m: int, shift_invert_max: int
) -> float:  # pragma: no cover (needs scipy)
    order = [_lambda2_shift_invert, _lambda2_lanczos]
    if m > shift_invert_max:
        order.reverse()
    try:
        return order[0](lap, n)
    except ImportError:
        raise
    except Exception:  # no convergence or a failed factorization: the other method
        return order[1](lap, n)


def _lambda2_large(
    n: int, a: np.ndarray, b: np.ndarray, deg: np.ndarray, m: int, shift_invert_max: int
) -> float:  # pragma: no cover (needs scipy; test_graph_measures_above_the_dense_limit... runs it where installed)
    sp, _ = _scipy()
    adj = sp.csr_matrix(
        (np.ones(2 * len(a)), (np.concatenate([a, b]), np.concatenate([b, a]))), shape=(n, n)
    )
    lap = (sp.diags(deg) - adj).tocsr()
    return _lambda2_sparse(lap, n, m, shift_invert_max)


def observe(
    n: int,
    edges,
    m: int,
    source_seed: tuple[int, ...],
    *,
    dense_max: int = 512,
    all_pairs_max: int = 2048,
    path_sources: int = 512,
    shift_invert_max: int = 4000,
    measures=MEASURES,
) -> dict:
    """The measures of one graph (module docstring): a dict of m, shortcuts, connected, lambda2, path, path_sources and
    transitivity, those of `measures` ("attempts", "shortcuts", "lambda_2", "path" with connected and path_sources,
    "transitivity")."""
    e = np.asarray(edges, dtype=np.int64)
    a, b = e[:, 0], e[:, 1]
    out: dict = {}
    if "attempts" in measures:
        out["m"] = int(m)
    if "shortcuts" in measures:
        ring = np.minimum(np.abs(a - b), n - np.abs(a - b))
        out["shortcuts"] = int(np.sum(ring > 2))
    indptr, indices = _adjacency(n, a, b)
    deg = np.diff(indptr).astype(np.float64)
    if "transitivity" in measures:
        closed = float(6 * _triangles(indptr, indices, n))  # trace(A^3) = 6 T
        out["transitivity"] = (closed / 2.0) / float(np.sum(deg * (deg - 1) / 2))
    if "path" in measures:
        if n <= all_pairs_max:
            sources = np.arange(n, dtype=np.int64)
        else:
            rng = np.random.default_rng(list(source_seed))
            sources = np.sort(rng.choice(n, size=path_sources, replace=False)).astype(np.int64)
        total, connected = _bfs(indptr, indices, n, sources)
        out["connected"] = int(connected)
        out["path"] = total / (len(sources) * (n - 1)) if connected else math.nan
        out["path_sources"] = len(sources)
    if "lambda_2" in measures:
        if n <= dense_max:
            lap = np.zeros((n, n))
            lap[a, b] = -1.0
            lap[b, a] = -1.0
            lap[np.arange(n), np.arange(n)] = deg
            out["lambda2"] = float(np.linalg.eigvalsh(lap)[1])
        else:
            out["lambda2"] = _lambda2_large(n, a, b, deg, m, shift_invert_max)
    return out


# ---------------------------------------------------------------------------
# the analysis
# ---------------------------------------------------------------------------


def _selection(plan, spec: dict) -> tuple[list[int], list]:
    cfg = plan.cfg
    sizes = [n for n in sorted(cfg["sizes"]) if spec["sizes"] is None or n in spec["sizes"]]
    pts = [p for p in plan.points if spec["betas"] is None or p.key in spec["betas"]]
    return sizes, pts


def _count(cfg: dict, spec: dict) -> int:
    """The graphs measured per (n, beta): the spec's, else the config's (a graph analysis needs direct sampling)."""
    return int(spec["graphs"] if spec["graphs"] is not None else cfg["sampling"]["graphs_per_beta"])


def _settings(spec: dict) -> dict:
    keys = (
        "measures",
        "graphs_seed",
        "seed",
        "dense_max",
        "all_pairs_max",
        "path_sources",
        "shift_invert_max",
    )
    return {k: spec[k] for k in keys}


def _file(plan, spec: dict, n: int, point) -> Path:
    return plan.data / "analysis" / spec["name"] / f"n{n:04d}_{point.tag}.npz"


def _stored(path: Path, settings: dict) -> int:
    """How many graphs a stored file holds measured with these settings (0: none, or other settings)."""
    if not path.exists():
        return 0
    with np.load(path) as z:
        if json.loads(str(z["settings"])) != json.loads(json.dumps(settings)):
            return 0
        return len(z["g"])


def status(plan, spec: dict) -> dict:
    """{"sizes", "betas", "strata" (the (n, beta) pairs), "stored" (those with every graph measured), "out" (the
    analysis folder), "made" (its README exists)}."""
    sizes, pts = _selection(plan, spec)
    count, settings = _count(plan.cfg, spec), _settings(spec)
    stored = sum(_stored(_file(plan, spec, n, p), settings) >= count for n in sizes for p in pts)
    folder = plan.data / "analysis" / spec["name"]
    return {
        "sizes": sizes,
        "betas": [p.key for p in pts],
        "strata": len(sizes) * len(pts),
        "stored": stored,
        "out": folder,
        "made": (folder / "README.md").exists(),
    }


def _graphs(plan, spec: dict, n: int, point, count: int) -> tuple[list, list[int]]:
    """The graphs to measure and their attempted rewires: the circuits' own or drawn with the spec's own master seed."""
    cfg = plan.cfg
    if spec["graphs_seed"] is None:
        return simulate.graphs(cfg, point, n, count), simulate.graph_ms(cfg, point, n, count)
    drawn = [fastgraph.draw(point, n, g, int(spec["graphs_seed"])) for g in range(count)]
    return [d[0] for d in drawn], [d[1] for d in drawn]


def run(plan, spec: dict) -> dict:
    """Measure the graphs of every (n, beta) of the spec that are not stored yet; returns {"measured": the strata
    done, "graphs": the graphs measured, "folder"} and writes the files of the module docstring."""
    sizes, pts = _selection(plan, spec)
    count, settings = _count(plan.cfg, spec), _settings(spec)
    folder = plan.data / "analysis" / spec["name"]
    folder.mkdir(parents=True, exist_ok=True)
    done = graphs_done = 0
    summary: dict = {}
    for n in sizes:
        for pt in pts:
            path = _file(plan, spec, n, pt)
            if _stored(path, settings) < count:
                graphs, ms = _graphs(plan, spec, n, pt, count)
                words = points_mod._words(pt.key)
                rows = [
                    observe(
                        n,
                        e,
                        m,
                        (SOURCES_TAG, int(spec["seed"]), n, g, *words),
                        dense_max=spec["dense_max"],
                        all_pairs_max=spec["all_pairs_max"],
                        path_sources=spec["path_sources"],
                        shift_invert_max=spec["shift_invert_max"],
                        measures=spec["measures"],
                    )
                    for g, (e, m) in enumerate(zip(graphs, ms, strict=True))
                ]
                cols = {k: np.array([r[k] for r in rows]) for k in rows[0]}
                tmp = path.with_name(path.name + ".tmp.npz")
                np.savez_compressed(
                    tmp,
                    g=np.arange(count),
                    settings=json.dumps(settings, sort_keys=True),
                    **cast(Any, cols),
                )
                tmp.replace(path)
                done += 1
                graphs_done += count
            with np.load(path) as z:
                summary[f"n{n}_{pt.key}"] = {
                    k: {
                        "mean": float(np.nanmean(z[k])),
                        "se": float(
                            np.nanstd(z[k], ddof=1)
                            / math.sqrt(max(int(np.sum(~np.isnan(z[k]))), 1))
                        )
                        if len(z[k]) > 1
                        else None,
                    }
                    for k in z.files
                    if k not in ("g", "settings", "path_sources")
                }
    (folder / "measures.json").write_text(
        json.dumps({"settings": settings, "graphs": count, "summary": summary}, indent=1),
        encoding="utf-8",
    )
    source = (
        "the circuits' graphs"
        if spec["graphs_seed"] is None
        else f"graphs of master seed {spec['graphs_seed']}"
    )
    (folder / "README.md").write_text(
        f"# {spec['name']}: graph_measures\n\nMeasures {', '.join(spec['measures'])} of graphs "
        f"0..{count - 1} of each (n, beta) ({source}). One file per (n, beta): see "
        "sparsegf2.study.graph_measures for the columns.\n",
        encoding="utf-8",
    )
    return {"measured": done, "graphs": graphs_done, "folder": str(folder)}
