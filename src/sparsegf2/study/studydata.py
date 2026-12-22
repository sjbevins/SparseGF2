"""A study's stored trajectories for scripts, notebooks and local models: read any condition at any stored depth, compute
the quantities the figures are made of, and save figures the way the study's own analyses do.

    from sparsegf2.study import studydata as sd
    st = sd.open("config.json")              # the study of a config (its data folder, sizes, betas, rates)
    st.stored()                                     # every condition in the data folder: n, beta, p, rows, depth, d_cont
    tr = st.trajectories(n=1024, p="0.01")          # one condition at the config's depth (beta: the only one)
    tr.k, tr.d, tr.alive                            # rows x (T + 1): k(t), d_cont(t) (0 where k = 0), k(t) > 0
    G, se = tr.good_fraction(q=2)                   # G(T) = P(k(T) > 0 and d_cont(T) >= 2) at every depth
    tex = tr.first_passage(q=2)                     # T_ex = min{t >= 1 : k(t) > 0, d_cont(t) >= 2}, censored
    sd.km_quantiles(tex, (0.25, 0.5, 0.75))         # Kaplan-Meier quartiles with bootstrap errors
    sd.crossing_with_error(tr, 0.5)                 # T_1/2: the first depth with G >= 1/2, and its error
    sd.front(tr)                                    # every coding-front depth at this rate, as the curves figures
                                                    #   compute them: med T_ex, T_1/2 given a code, T_1/2, min T_ex
    sd.front_table(st, n=512, beta="1")             # the same at every rate, with p_min(T): a curves figure's data

    out = st.analysis_folder("17_my_figures")       # <data>/analysis/17_my_figures/
    with sd.style():
        fig, ax = plt.subplots(...)
        ...
        sd.save(fig, out, "01_G_curves", "G_of_T")  # 01_G_curves/G_of_T.pdf and .png at 300 dpi
    sd.readme(out, "My figures", ["what is plotted, with its definition"], {"01_G_curves": [...]})

Every function is a thin layer over the code the study's analyses use (store, derive, planner), so the numbers agree
with theirs (tests/study/test_studydata.py checks this). The figure helpers (front, front_table, style, size_colors,
label, legend, save) need the optional plotting and analysis layer (curves_figure, onset_fss, plots); without it they
raise an ImportError that names it. Everything that reads and computes needs only numpy. Direct-sampling studies only (one stratum per beta);
for a mixture design, derive.mixture_load gives the weighted sums.

Conventions: d_cont is the contiguous distance (never "the code distance"); a condition recorded with a capped d_cont
holds min(d_cont, c) and answers only questions about d_cont >= q for q <= c (functions that need more refuse it);
purification times of -1 are censored, never averaged; errors come from resampling trajectories.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np

from sparsegf2.study import config as config_mod
from sparsegf2.study import planner, store

__all__ = [
    "Study",
    "Trajectories",
    "FirstPassage",
    "open",
    "km_curve",
    "km_quantiles",
    "crossing",
    "crossing_with_error",
    "front",
    "front_table",
    "FRONT_MEASURES",
    "bootstrap",
    "style",
    "size_colors",
    "rate_colors",
    "label",
    "legend",
    "save",
    "readme",
]


def _optional(module: str, what: str):
    """An optional-layer module (curves_figure, onset_fss, plots: the plotting and analysis layer, which comes after the
    study core), or an ImportError that says what is missing."""
    import importlib

    try:
        return importlib.import_module(f"sparsegf2.study.{module}")
    except ImportError as exc:
        raise ImportError(
            f"studydata.{what} needs sparsegf2.study.{module}, which belongs to the optional plotting and analysis "
            "layer of the study framework; that layer is not installed in this SparseGF2"
        ) from exc


def _km_curve(times: np.ndarray, observed: np.ndarray, T: int) -> np.ndarray:
    """F(t) = 1 - S(t) at t = 0..T, S the Kaplan-Meier estimate (censored at their times stay at risk through them)."""
    S = np.ones(T + 1)
    at_risk = len(times)
    s = 1.0
    order = np.argsort(times, kind="stable")
    t, o = times[order], observed[order]
    i = 0
    for layer in range(T + 1):
        while i < len(t) and t[i] == layer:
            j = i
            while j < len(t) and t[j] == layer:
                j += 1
            d = int(o[i:j].sum())
            if d and at_risk:
                s *= 1 - d / at_risk
            at_risk -= j - i
            i = j
        S[layer] = s
    return 1 - S


def _quantile_of(F: np.ndarray, q: float) -> float:
    """The first depth where F reaches q, interpolated linearly from the layer before (NaN if never)."""
    i = np.flatnonzero(q <= F)
    if not len(i):
        return float("nan")
    t = int(i[0])
    return float(t) if t == 0 or F[t] == F[t - 1] else (t - 1) + (q - F[t - 1]) / (F[t] - F[t - 1])


def _crossings_of(G: np.ndarray, q: float) -> np.ndarray:
    """For each row of G (draws x layers): the first depth t >= 1 with G >= q, linear within the layer; nan if none."""
    G = np.atleast_2d(G)
    hit = G[:, 1:] >= q
    out = np.full(len(G), np.nan)
    rows = np.flatnonzero(hit.any(axis=1))
    t = np.argmax(hit[rows], axis=1) + 1
    g0, g1 = G[rows, t - 1], G[rows, t]
    out[rows] = np.where(g1 > g0, t - 1 + (q - g0) / np.where(g1 > g0, g1 - g0, 1.0), t)
    return out


# ---------------------------------------------------------------------------
# the study and its conditions
# ---------------------------------------------------------------------------


def open(config, data=None) -> Study:  # noqa: A001 - the module reads as sd.open(...)
    """The study of a config file (any config of the study: they share its data folder). data: read this data folder
    instead of the config's location.data (a copy of the data, or the same study regenerated elsewhere)."""
    cfg = config_mod.load(config)
    if data is not None:
        cfg["location"]["data"] = str(Path(data).resolve())
    if cfg["sampling"]["mode"] != "direct":
        raise ValueError(
            "studydata reads direct-sampling studies; for a mixture design use derive.mixture_load"
        )
    # no scan of the stored conditions: the readers read the store themselves, and conditions() scans on demand
    return Study(cfg, planner.make(cfg, scan=False))


@dataclass
class Study:
    cfg: dict
    plan: planner.Plan
    _scanned: planner.Plan | None = field(default=None, repr=False)

    @property
    def name(self) -> str:
        return self.cfg["study"]

    @property
    def data(self) -> Path:
        return self.plan.data

    @property
    def sizes(self) -> list[int]:
        return sorted(self.cfg["sizes"])

    @property
    def betas(self) -> list[str]:
        """The betas' keys ("1", "0.3", or "t7-29" for a theta point)."""
        return [p.key for p in self.plan.points]

    def rates(self, n: int, beta: str | None = None) -> list[str]:
        """The config's rates at (n, beta)."""
        return list(self.plan.rates[(n, self._point(beta).key)])

    def depth(self, n: int, beta: str | None = None) -> int:
        """The config's depth T at size n (and beta, where the depth depends on it: a depth table)."""
        if beta is None and self.plan.depth.uniform(n):
            return self.plan.depth[n]
        return self.plan.horizon(n, self._point(beta).key)

    def conditions(self) -> list[dict]:
        """The config's conditions: n, beta, p, depth T, rows asked, rows stored, done (stored to T), d_cont recorded
        and its cap. The first call reads every stored condition (a large study takes a while); later calls reuse it."""
        if self._scanned is None:
            self._scanned = planner.make(self.cfg)
        out = []
        for c in self._scanned.conditions:
            out.append(
                {
                    "n": c.n,
                    "beta": c.stratum.key,
                    "p": c.p,
                    "T": c.T,
                    "rows": len(c.target),
                    "stored": c.stored,
                    "done": c.done,
                    "dcont_cap": c.dcont_cap,
                }
            )
        return out

    def stored(
        self, n: int | None = None, beta: str | None = None, detail: bool = False
    ) -> list[dict]:
        """Every condition in the data folder (whichever config made it), optionally of one size n or beta (its key):
        n, beta key, p, rows, deepest (the deepest stored layer), d_cont (recorded), dcont_cap, segments. From the
        segment headers alone (fast); detail=True also reads every row for known_to, the depth every row is known to
        (None: every row purified, so known at any depth)."""
        out = []
        root = self.data / "conditions"
        pattern = f"n{n:04d}_*_p*" if n is not None else "n*_*_p*"
        for folder in sorted(root.glob(pattern)) if root.exists() else []:
            segs = store.segments(folder)
            if not segs:
                continue
            n_part, rest = folder.name.split("_", 1)
            tag, p = rest.rsplit("_p", 1)
            key = tag[1:] if tag.startswith("b") else tag
            if beta is not None and key != beta:
                continue
            heads = [_header(q) for q in segs]
            caps = [h["dcont_cap"] for h in heads if h.get("dcont_cap") is not None]
            row = {
                "n": int(n_part[1:]),
                "beta": key,
                "p": p,
                "rows": sum(h["rows"] for h in heads if h["t_from"] == 0),
                "deepest": max(h["t_to"] for h in heads),
                "d_cont": all(h["has_dcont"] for h in heads),
                "dcont_cap": min(caps) if caps else None,
                "segments": len(heads),
                "N_log": all(h["has_nlog"] for h in heads),
                "first_touch": all(h["has_touch"] for h in heads),
                "site_layers": sorted({L for h in heads for L in h["site_layers"]}),
            }
            if detail:
                row["known_to"] = store.read(folder)["known_to"]
            out.append(row)
        return sorted(out, key=lambda r: (r["beta"], r["n"], Fraction(r["p"])))

    def trajectories(
        self, n: int, p: str, beta: str | None = None, depth: int | None = None, rows="config"
    ) -> Trajectories:
        """One condition's trajectories over layers 0..depth (default: the config's depth at n).

        rows: "config" (the config's rows, every one of which must be known to depth), "known" (every stored row known
        to depth: a row is known there if it reaches it or purified before), or a number G (the rows on graphs
        0..G-1). The condition need not be one of the config's rates: any stored (n, beta, p) is read. Under a stop
        rule a row the rule ended is known only to its final layer (store.read's "known"), so it counts as
        known to depth only when it stopped at or after depth."""
        pt = self._point(beta)
        p = _token(p)
        folder = store.condition_dir(self.data, n, pt.tag, p)
        if not store.segments(folder):
            raise FileNotFoundError(
                f"n={n} {pt.key_label} p={p}: nothing stored in {folder}; `sparsegf2 study run` simulates "
                "it once a config lists it"
            )
        T = int(depth if depth is not None else self.depth(n, pt.key))
        s = store.read(
            folder, want_dcont=_has_dcont(folder), want_nlog=True, want_touch=True, want_sites=True
        )
        known = s["known"] >= T
        C = self.cfg["circuit"]["circuits_per_graph"]
        if rows == "known":
            keep = known
        else:
            G = planner.graphs_for(self.cfg, n) if rows == "config" else int(rows)
            keep = (s["g"] < G) & (s["c"] < C)
            if int(keep.sum()) < G * C:
                raise ValueError(
                    f"n={n} p={p}: {int(keep.sum())} of the {G * C} rows asked are stored; run "
                    "`sparsegf2 study run`, or read rows='known'"
                )
            short = keep & ~known
            if short.any():
                raise ValueError(
                    f"n={n} p={p}: {int(short.sum())} of the rows asked are stored only to layer "
                    f"{int(s['known'][short].min())} < {T} (a row the stop rule ended is known only to "
                    f"its stop); read a smaller depth, or rows='known' (the "
                    f"{int(known.sum())} rows known to {T})"
                )
        idx = np.flatnonzero(keep)
        fp = np.where(s["first_passage"][idx] > T, -1, s["first_passage"][idx]).astype(np.int32)
        d = None
        if s["dcont"]:
            sel = np.isin(s["dcont_row"], idx)
            remap = np.full(len(s["g"]), -1, np.int64)
            remap[idx] = np.arange(len(idx))
            d = store.dcont_dense(
                remap[s["dcont_row"][sel]],
                s["dcont_start"][sel],
                s["dcont_value"][sel],
                len(idx),
                T,
            ).astype(np.int64)
        nlog = None
        if s["nlog"]:
            sel = np.isin(s["nlog_row"], idx)
            remap = np.full(len(s["g"]), -1, np.int64)
            remap[idx] = np.arange(len(idx))
            nlog = store.runs_dense(
                remap[s["nlog_row"][sel]], s["nlog_start"][sel], s["nlog_value"][sel], len(idx), T
            ).astype(np.int64)
        layers = [L for L in s["site_layers"] if L <= T]
        sites = (
            s["site_information"][idx][:, : len(layers)] if layers else None
        )  # site_layers are sorted
        touch = store.truncate_touch(s["first_touch"][idx], T) if s["touch"] else None
        return Trajectories(
            n=n,
            beta=pt.key,
            p=p,
            T=T,
            k=store.k_of(fp, T),
            d=d,
            dcont_cap=s["dcont_cap"],
            first_passages=fp,
            graph=s["g"][idx],
            circuit=s["c"][idx],
            nlog=nlog,
            final_layer=np.minimum(s["final_layer"][idx], T),
            first_touch=touch,
            site_layers=tuple(layers),
            sites=sites,
        )

    def _read(self, n: int, p: str, beta, **want) -> tuple[dict, str]:
        """store.read of one condition (the keyword arguments say what to read), and p as its folder names it."""
        pt = self._point(beta)
        p = _token(p)
        folder = store.condition_dir(self.data, n, pt.tag, p)
        if not store.segments(folder):
            raise FileNotFoundError(
                f"n={n} {pt.key_label} p={p}: nothing stored in {folder}; `sparsegf2 study run` simulates "
                "it once a config lists it"
            )
        return store.read(folder, **want), p

    def _rows(self, s: dict, n: int, p: str, rows) -> np.ndarray:
        """The rows asked ("config": graphs 0..G-1 of the config, or a number G) in (graph, circuit) order, so that
        row g * C + c is graph g, circuit c; refuses a condition that does not store them all."""
        C = self.cfg["circuit"]["circuits_per_graph"]
        G = planner.graphs_for(self.cfg, n) if rows == "config" else int(rows)
        keep = np.flatnonzero((s["g"] < G) & (s["c"] < C))
        if len(keep) < G * C:
            raise ValueError(
                f"n={n} p={p}: {len(keep)} of the {G * C} rows asked are stored; run `sparsegf2 study run`"
            )
        return keep[np.lexsort((s["c"][keep], s["g"][keep]))]

    def first_passage(
        self,
        n: int,
        p: str,
        q: int = 2,
        beta: str | None = None,
        depth: int | None = None,
        rows="config",
    ) -> FirstPassage:
        """T_ex = min{t >= 1 : k(t) > 0, d_cont(t) >= q} of one condition, as Trajectories.first_passage(q) gives it,
        but read from the stored change points, so that it also reads the rows a stop rule (circuit.stop_at_distance)
        ended at their first passage. Censored at the depth T (default: the config's) when a row still holds a code;
        never when it purified first. Rows as _rows gives them."""
        s, p = self._read(n, p, beta, want_dcont=True)
        if not s["dcont"]:
            raise ValueError(f"n={n} p={p}: d_cont is not recorded")
        if s["dcont_cap"] is not None and q > int(s["dcont_cap"]):
            raise ValueError(
                f"n={n} p={p}: d_cont is recorded capped at {s['dcont_cap']}, so d_cont >= {q} is unknown"
            )
        T = int(depth if depth is not None else self.depth(n, self._point(beta).key))
        idx = self._rows(s, n, p, rows)
        # d_cont is stored as runs (row, first layer, value), sorted by row and layer; a run holds its value until the
        # row's next run starts, so a run of value >= q holds layer max(start, 1) when that comes before the next run
        row, start, value = s["dcont_row"], s["dcont_start"].astype(np.int64), s["dcont_value"]
        nxt = np.full(len(row), np.iinfo(np.int64).max)
        same = row[1:] == row[:-1]
        nxt[:-1][same] = start[1:][same]
        at = np.maximum(start, 1)
        hit = (value >= q) & (at < nxt)
        first = np.full(len(s["g"]), -1, np.int64)
        r, i = np.unique(row[hit], return_index=True)
        first[r] = at[hit][i]
        purified = s["first_passage"][:, 0].astype(
            np.int64
        )  # the first layer with k = 0; -1: never
        reached = (first >= 1) & (first <= T) & ((purified < 0) | (first < purified))
        held = ((purified < 0) | (purified > T)) & ~reached
        if (~reached[idx] & (s["known"][idx] < T)).any():
            raise ValueError(
                f"n={n} p={p}: some rows are stored only to a layer before {T}; read a smaller depth"
            )
        return FirstPassage(
            np.where(reached, first, T).astype(float)[idx], reached[idx], ~(reached | held)[idx], T
        )

    def k_passage(
        self,
        n: int,
        p: str,
        level: int = 0,
        beta: str | None = None,
        depth: int | None = None,
        rows="config",
    ) -> FirstPassage:
        """tau_l = the first layer with k <= level (level 0: purification) of one condition, censored at the depth T
        (default: the config's). Reads only the first passages, so it also reads rows a stop rule ended after their
        tau_l. Rows as _rows gives them."""
        s, p = self._read(n, p, beta, want_dcont=False)
        T = int(depth if depth is not None else self.depth(n, self._point(beta).key))
        idx = self._rows(s, n, p, rows)
        fp = s["first_passage"][idx, level].astype(np.int64)
        reached = (fp >= 0) & (fp <= T)
        if (~reached & (s["known"][idx] < T)).any():
            raise ValueError(
                f"n={n} p={p}: some rows are stored only to a layer before {T}; read a smaller depth"
            )
        return FirstPassage(
            np.where(reached, fp, T).astype(float), reached, np.zeros(len(idx), bool), T
        )

    def records_at(self, n: int, p: str, T, beta: str | None = None, rows="config") -> dict:
        """k and the records taken at given depths (at_depths, erasure, prefix_information) of one condition at layer T:
        {"graph", "circuit", "k", kind: {array: rows x ...}} with the rows as _rows gives them. T may be a list of
        layers: then {T: that dict}. A row that purified before T holds the values of a layer without a code."""
        s, p = self._read(n, p, beta, want_extras=True)
        idx = self._rows(s, n, p, rows)
        layers = [int(t) for t in np.atleast_1d(T)]
        out = {}
        for t in layers:
            if (s["known"][idx] < t).any():
                raise ValueError(f"n={n} p={p}: some rows are stored only to a layer before {t}")
            out[t] = {
                "graph": s["g"][idx].astype(np.int64),
                "circuit": s["c"][idx].astype(np.int64),
                "k": store.k_of(s["first_passage"][idx], t)[:, t].astype(np.int64),
            }
            for kind, e in (s.get("extras") or {}).items():
                if t in e["layers"]:
                    i = e["layers"].index(t)
                    out[t][kind] = {name: a[idx, i] for name, a in e["arrays"].items()}
        return out if np.ndim(T) else out[layers[0]]

    def analysis_folder(self, name: str) -> Path:
        """<data>/analysis/NAME (created): where a set of figures goes, one numbered folder per figure and a README."""
        out = self.data / "analysis" / name
        out.mkdir(parents=True, exist_ok=True)
        return out

    def _point(self, beta):
        pts = self.plan.points
        if beta is None:
            if len(pts) > 1:
                raise ValueError(f"the study has several betas {self.betas}: give beta=")
            return pts[0]
        for pt in pts:
            if beta in (pt.key, pt.key_label, pt.label) or (
                pt.kind == "rational" and _same(beta, pt.value)
            ):
                return pt
        raise ValueError(f"beta {beta!r} is not one of the config's betas {self.betas}")


def _same(beta, value) -> bool:
    try:
        return Fraction(str(beta)) == value
    except (ValueError, ZeroDivisionError):
        return False


def _token(p) -> str:
    """A rate as the store names it, the decimal string ("0.01"); a float is written the shortest way that reads back
    the same (0.0075 -> "0.0075", 1.0 -> "1")."""
    if isinstance(p, str):
        return p
    s = repr(float(p))
    return s[:-2] if s.endswith(".0") else s


def _header(path: Path) -> dict:
    """A segment's header alone (its rows, t_from, t_to, engine, d_cont cap; what it records) without reading its
    arrays (the small site_layers aside)."""
    import json

    with np.load(path, allow_pickle=False) as z:
        h = json.loads(bytes(z["header"]).decode("utf-8"))
        h["has_dcont"] = "dcont_starts" in z.files
        h["has_nlog"] = "nlog_starts" in z.files
        h["has_touch"] = "first_touch" in z.files
        h["site_layers"] = [int(x) for x in z["site_layers"]] if "site_layers" in z.files else []
    h.setdefault("dcont_cap", None)
    return h


def _has_dcont(folder: Path) -> bool:
    return all(
        store.read_segment(q, want_dcont=False)[1]["has_dcont"] for q in store.segments(folder)
    )


# ---------------------------------------------------------------------------
# one condition's trajectories
# ---------------------------------------------------------------------------


@dataclass
class FirstPassage:
    """First-passage depths per trajectory, as Kaplan-Meier takes them: times (the depth reached, or the horizon T where
    the trajectory still waits there: censored), observed (reached), never (the trajectory can no longer reach it, e.g.
    purified first; left out of the estimate), and the horizon T."""

    times: np.ndarray
    observed: np.ndarray
    never: np.ndarray
    T: int

    def kept(self) -> tuple[np.ndarray, np.ndarray]:
        use = ~self.never
        return self.times[use], self.observed[use]


@dataclass
class Trajectories:
    """Layers 0..T of one condition's trajectories (rows): k (int32), d (int64: d_cont, 0 where k = 0; None when d_cont
    was not recorded), dcont_cap (None: the full distance; c: d holds min(d_cont, c)), first_passages (the first layer
    with k <= l, for l = 0..n; -1: not by T), graph and circuit of each row. Where recorded: nlog (int64, N_log(t),
    0 where k = 0), first_touch (int32, rows x n: each qubit's first layer in a gate or a measurement, -1 if not by
    min(final_layer, T)), final_layer (min(the row's last simulated layer, T)), site_layers and sites (uint8, rows x
    site_layers x n: I(i:R) at those layers, store.UNKNOWN_SITE where not known); None (or ()) otherwise."""

    n: int
    beta: str
    p: str
    T: int
    k: np.ndarray
    d: np.ndarray | None
    dcont_cap: int | None
    first_passages: np.ndarray
    graph: np.ndarray
    circuit: np.ndarray
    nlog: np.ndarray | None = None
    final_layer: np.ndarray | None = None
    first_touch: np.ndarray | None = None
    site_layers: tuple = ()
    sites: np.ndarray | None = None
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def rows(self) -> int:
        return len(self.k)

    @property
    def alive(self) -> np.ndarray:
        """k(t) > 0: the trajectory still holds a code at t."""
        return self.k > 0

    def require(self, at_least: int | None = None) -> np.ndarray:
        """d, or a clear error when d_cont was not recorded or is capped below what is asked (None: the full value)."""
        if self.d is None:
            raise ValueError(
                f"n={self.n} p={self.p}: d_cont was not recorded (add it to the config's record)"
            )
        cap = self.dcont_cap
        if cap is not None and (at_least is None or cap < at_least):
            raise store.Capped(
                f"n={self.n} p={self.p}: d_cont is stored capped at {cap}; this needs "
                + ("the full distance" if at_least is None else f"d_cont >= {at_least} decidable")
            )
        return self.d

    def good(self, q: int = 2) -> np.ndarray:
        """k(t) > 0 and d_cont(t) >= q, per row and layer."""
        return self.alive & (self.require(q) >= q)

    def good_fraction(self, q: int = 2) -> tuple[np.ndarray, np.ndarray]:
        """G(t) = P(k(t) > 0 and d_cont(t) >= q) at t = 0..T, and its error sqrt(G (1 - G) / rows)."""
        g = self.good(q).mean(axis=0)
        return g, np.sqrt(g * (1 - g) / self.rows)

    def first_passage(self, q: int = 2) -> FirstPassage:
        """T_ex = min{t >= 1 : k(t) > 0, d_cont(t) >= q} per row; censored at T when the row still holds a code there
        without having reached it; never when it purified first (as the onset analysis reads it)."""
        hit = self.good(q)[:, 1:]
        reached = hit.any(axis=1)
        held = self.alive[:, -1] & ~reached
        times = np.where(reached, np.argmax(hit, axis=1) + 1, self.T).astype(float)
        return FirstPassage(times, reached, ~(reached | held), self.T)

    def purification(self) -> FirstPassage:
        """tau_0 = the first layer with k = 0 per row (censored at T when the code survives)."""
        t0 = self.first_passages[:, 0]
        done = t0 >= 0
        return FirstPassage(
            np.where(done, t0, self.T).astype(float), done, np.zeros(self.rows, bool), self.T
        )

    def mean_k(self) -> tuple[np.ndarray, np.ndarray]:
        """<k(t)>/n at t = 0..T and its standard error."""
        x = self.k / self.n
        return x.mean(axis=0), x.std(axis=0, ddof=1) / np.sqrt(self.rows)

    def mean_dcont(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """<d_cont(t) | k(t) > 0> at t = 0..T, its standard error and the rows holding a code (needs the full d_cont)."""
        d = self.require(None).astype(float)
        a = self.alive
        cnt = a.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            m = np.where(cnt > 0, (d * a).sum(axis=0) / cnt, np.nan)
            v = np.where(cnt > 1, ((d - m) ** 2 * a).sum(axis=0) / (cnt - 1), np.nan)
            return m, np.sqrt(v / cnt), cnt

    def subset(self, rows: np.ndarray) -> Trajectories:
        """The trajectories at the given row indices (with repeats: a bootstrap resample)."""

        def take(a):
            return None if a is None else a[rows]

        return Trajectories(
            self.n,
            self.beta,
            self.p,
            self.T,
            self.k[rows],
            take(self.d),
            self.dcont_cap,
            self.first_passages[rows],
            self.graph[rows],
            self.circuit[rows],
            take(self.nlog),
            take(self.final_layer),
            take(self.first_touch),
            self.site_layers,
            take(self.sites),
        )

    # N_log, I(i:R) and the first touches (recorded with "N_log", "site_information", "first_touch") --------------

    def require_nlog(self) -> np.ndarray:
        """nlog, or a clear error when N_log was not recorded."""
        if self.nlog is None:
            raise ValueError(
                f'n={self.n} p={self.p}: N_log was not recorded (add "N_log" to the config\'s record)'
            )
        return self.nlog

    def distance_two(self) -> np.ndarray:
        """k(t) > 0 and N_log(t) = 0 per row and layer: exactly d_cont(t) >= 2 (good(2)), read from N_log."""
        return self.alive & (self.require_nlog() == 0)

    def bare(self) -> np.ndarray:
        """N_bare(t), the qubits no gate or measurement had reached by layer t, at t = 0..T (float: NaN where unknown,
        past a row's last simulated layer while some qubit was still untouched there)."""
        if self.first_touch is None:
            raise ValueError(
                f'n={self.n} p={self.p}: the first touches were not recorded (add "first_touch" to the '
                "config's record)"
            )
        counts = store.bare_counts(self.first_touch, self.T).astype(float)
        counts[~store.bare_known(counts, self._final())] = np.nan
        return counts

    def bare_time(self) -> FirstPassage:
        """tau_bare = the first layer with N_bare = 0 per row (the last first touch), censored at the row's last
        simulated layer (its purification or stop, or T) while some qubit is untouched there."""
        b = self.bare()
        done = b[:, -1] == 0
        times = np.where(done, np.argmax(b == 0, axis=1), self._final()).astype(float)
        return FirstPassage(times, done, np.zeros(self.rows, bool), self.T)

    def _final(self) -> np.ndarray:
        """Each row's last simulated layer (T where not given)."""
        return self.final_layer if self.final_layer is not None else np.full(self.rows, self.T)

    def sites_at(self, layer: int) -> np.ndarray:
        """I(i:R) of every qubit at a site layer (uint8, rows x n; store.UNKNOWN_SITE where not known)."""
        if self.sites is None or layer not in self.site_layers:
            raise ValueError(
                f"n={self.n} p={self.p}: I(i:R) is stored at layers {list(self.site_layers)} up to "
                f"T = {self.T}, not at {layer}"
            )
        return self.sites[:, self.site_layers.index(layer)]


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------


def km_curve(fp: FirstPassage) -> np.ndarray:
    """F(t) = P(first passage <= t) at t = 0..T, Kaplan-Meier."""
    t, o = fp.kept()
    return _km_curve(t, o, fp.T) if len(t) else np.full(fp.T + 1, np.nan)


def km_quantiles(fp: FirstPassage, qs=(0.25, 0.5, 0.75), B: int = 200, seed=0) -> dict:
    """The Kaplan-Meier quantiles (first depth where F reaches q, linear within the layer; NaN if never) with the standard
    deviation over B resamples of the trajectories: {q: (value, error)}."""
    t, o = fp.kept()
    F = _km_curve(t, o, fp.T)
    rng = np.random.default_rng(seed)
    draws: dict[float, list] = {q: [] for q in qs}
    for _ in range(B if len(t) else 0):
        i = rng.integers(0, len(t), len(t))
        Fb = _km_curve(t[i], o[i], fp.T)
        for q in qs:
            draws[q].append(_quantile_of(Fb, q))
    return {
        q: (
            float(_quantile_of(F, q)),
            float(np.nanstd(draws[q], ddof=1)) if len(draws[q]) > 2 else float("nan"),
        )
        for q in qs
    }


def crossing(curve: np.ndarray, q: float) -> float:
    """The first depth t >= 1 where curve(t) >= q, linear within the layer; NaN if never (the crossing of a G curve)."""
    return float(_crossings_of(np.asarray(curve, float), q)[0])


def crossing_with_error(
    tr: Trajectories, level: float = 0.5, q: int = 2, B: int = 200, seed=0
) -> tuple[float, float]:
    """T_level: the first depth with G(T) >= level (G with d_cont >= q), and its standard deviation over B resamples of
    the trajectories (the half-time analysis does the same)."""
    ind = tr.good(q).astype(float)
    N = len(ind)
    W = np.random.default_rng(seed).multinomial(N, np.full(N, 1 / N), size=B) / N
    boot = _crossings_of(W @ ind, level)
    return crossing(ind.mean(axis=0), level), (
        float(np.nanstd(boot, ddof=1)) if np.isfinite(boot).sum() > 2 else float("nan")
    )


FRONT_MEASURES = ("first_passage", "crossing", "G")


def front(
    tr: Trajectories,
    measures=FRONT_MEASURES,
    level: float = 0.5,
    q: int = 2,
    mean: str = "median",
    min_codes: int = 10,
    B: int = 200,
    seed=0,
) -> dict:
    """The coding-front depths of one condition, computed by the functions the curves figures use (curves_figure.ONSETS;
    notes/coding_front_methods.pdf defines each):

        first_passage  med T_ex, the Kaplan-Meier median of T_ex = min{t >= 1 : k(t) > 0, d_cont(t) >= q} over the
                       trajectories that do not purify first (mean="geometric" or "arithmetic": that mean at a rate
                       where none is censored)
        crossing       T_level given a code: the first depth at which P(d_cont >= q | k > 0) reaches level
        G              T_level: the first depth at which G = P(k > 0, d_cont >= q) reaches level (T_1/2 at 0.5)

    Each is {"value", "low", "high", "kind", ...}, low and high the 16th and 84th percentiles of B resamples of the
    graphs (widened to hold the value), or None (never reached, or fewer than min_codes trajectories). Also "min_T_ex",
    the earliest first passage, and with first_passage the counts "reached", "censored" and "never" (purified first).
    The seed of a curves figure, [errors.seed, n, the rate's index], gives its error bars exactly (front_table does)."""
    curves_figure = _optional("curves_figure", "front")
    unknown = [m for m in measures if m not in curves_figure.ONSETS]
    if unknown:
        raise ValueError(
            f"unknown front measure(s) {unknown}; the measures are {list(curves_figure.ONSETS)}"
        )
    alive = tr.alive
    good = alive & (tr.require(q) >= q)
    units, unit_of = np.unique(tr.graph, return_inverse=True)
    W = (
        np.random.default_rng(seed)
        .multinomial(len(units), np.full(len(units), 1 / len(units)), size=B)[:, unit_of]
        .astype(float)
    )
    counts: dict = {}
    out = {
        m: curves_figure.ONSETS[m](
            counts, good, alive, W, {"level": level, "mean": mean, "min_codes": min_codes}
        )
        for m in measures
    }
    hit = good[:, 1:]
    out["min_T_ex"] = int(np.argmax(hit.any(axis=0)) + 1) if hit.any() else None
    for key, name in (
        ("onset_rows", "reached"),
        ("onset_censored", "censored"),
        ("onset_never", "never"),
    ):
        if key in counts:
            out[name] = counts[key]
    return out


def front_table(
    st: Study,
    n: int,
    beta: str | None = None,
    rates=None,
    measures=FRONT_MEASURES,
    level: float = 0.5,
    q: int = 2,
    mean: str = "median",
    min_codes: int = 10,
    B: int = 200,
    seed: int = 0,
    on_rate=None,
) -> dict:
    """front() at every rate of (n, beta) (default: the config's rates, as a curves figure draws them), seeded as that
    figure with "errors.seed" = seed, so the values and error bars are the figure's; and p_min(T), at each layer
    0..T the smallest of these rates at which some trajectory holds a code with d_cont >= q (NaN: none). Returns
    {"n", "beta", "T", "rates": [{"p": ..., **front}], "p_min": array}. on_rate(p) is called after each rate."""
    pt = st._point(beta)
    every = st.rates(n, pt.key)
    rows, p_min = [], np.full(st.depth(n, pt.key) + 1, np.nan)
    for p in every if rates is None else [_token(r) for r in rates]:
        tr = st.trajectories(n, p, beta=pt.key)
        i = every.index(p) if p in every else len(every)
        rows.append({"p": p, **front(tr, measures, level, q, mean, min_codes, B, [seed, n, i])})
        p_min = np.fmin(p_min, np.where(tr.good(q).any(axis=0), float(Fraction(p)), np.nan))
        if on_rate is not None:
            on_rate(p)
    return {"n": n, "beta": pt.key, "T": st.depth(n, pt.key), "rates": rows, "p_min": p_min}


def bootstrap(tr: Trajectories, fn, B: int = 200, seed=0):
    """fn(tr) and its standard deviation over B resamples of the trajectories (fn returns a number or an array)."""
    rng = np.random.default_rng(seed)
    value = fn(tr)
    draws = [fn(tr.subset(rng.integers(0, tr.rows, tr.rows))) for _ in range(B)]
    return value, np.nanstd(np.array(draws, float), axis=0, ddof=1)


# ---------------------------------------------------------------------------
# figures, as the study's analyses make them
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def style(latex: bool | str = "auto"):
    """The analyses' figure style (PRL-like, serif): LaTeX text where latex is installed, matplotlib's Computer Modern
    math otherwise ("auto"); True demands LaTeX, False never uses it."""
    of, plots = _optional("onset_fss", "style"), _optional("plots", "style")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    spec = dict(of.STYLE, text=dict(of.STYLE["text"], latex=latex))
    with plt.rc_context(plots.text_style(spec)):
        yield


def size_colors(sizes) -> dict:
    """One color per size (viridis, small to large: light to dark), as every size legend of the study."""
    return _optional("onset_fss", "size_colors")._colors(sorted(sizes))


def rate_colors(rates) -> dict:
    """One color per rate (plasma, low to high)."""
    import matplotlib

    cm = matplotlib.colormaps["plasma"]
    rates = sorted(rates, key=Fraction)
    return {p: cm(i / max(len(rates) - 1, 1) * 0.85) for i, p in enumerate(rates)}


def label(ax, letter: str) -> None:
    """The panel label (a), (b), ... above the axes' top-left corner."""
    _optional("onset_fss", "label")._label(ax, letter)


def legend(ax, **kw):
    """ax.legend(**kw) when something is labeled (no empty box)."""
    return _optional("onset_fss", "legend").legend(ax, **kw)


def save(
    fig, out: Path, folder: str, stem: str, formats=("pdf", "png"), dpi: int = 300
) -> list[str]:
    """Save fig as out/folder/stem.<format> (one numbered folder per figure, e.g. "01_G_curves") and close it."""
    return _optional("onset_fss", "save")._save(
        fig, Path(out) / folder, stem, {"formats": list(formats), "dpi": dpi}
    )


def readme(out: Path, title: str, text: list[str], figures: dict) -> Path:
    """out/README.md: the title, the text (definitions of what is plotted, with the math written out), and the index
    of the figure folders ({folder: [files]}; none for a folder of tables only)."""
    lines = [f"# {title}", "", *text]
    if figures:
        lines += ["", "## Figures", ""] + [f"- `{k}/`: " + ", ".join(v) for k, v in figures.items()]
    path = Path(out) / "README.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
