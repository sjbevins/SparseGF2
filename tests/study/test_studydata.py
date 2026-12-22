"""studydata, the reader library for scripts and local models: on a small study it reads what the store holds at any
stored depth and row set, computes the quantities the figures are made of (checked against independent
computations), refuses what a capped or short record cannot answer, writes a README, and names the optional layer
when a figure helper needs it."""

import json
import shutil

import numpy as np
import pytest

from sparsegf2 import cli
from sparsegf2.study import config as config_mod
from sparsegf2.study import derive, planner, store
from sparsegf2.study import studydata as sd

BASE = {
    "study": "sd",
    "location": {"data": "data"},
    "betas": {"list": ["1"]},
    "sampling": {"mode": "direct", "graphs_per_beta": 24},
    "sizes": [16, 24],
    "rates": {"list": ["0.05", "0.2"]},
    "depth": {"scaling": "const", "coefficient": 40},
    "record": ["k", "d_cont"],
    "run": {"threads": 2},
}


def study(*args) -> int:
    return cli.main(["study", *map(str, args)])


def _cfg(tmp_path, name="c", **changes) -> str:
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(json.loads(json.dumps(BASE)) | changes), encoding="utf-8")
    return str(path)


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("studydata")
    cfg = _cfg(tmp)
    assert study("run", cfg) == 0
    # a deeper run of half the graphs at one condition: rows known to different depths
    deep = _cfg(
        tmp,
        "deep",
        sizes=[16],
        rates={"list": ["0.05"]},
        depth={"scaling": "const", "coefficient": 80},
        sampling={"mode": "direct", "graphs_per_beta": 12},
    )
    assert study("run", deep) == 0
    return tmp, cfg


def _read(plan, n, p):
    """k(t), d_cont(t) per row over 0..T straight from the store, the way the analyses read a condition."""
    c = plan.condition(n, plan.points[0].key, p)
    s = store.read(c.folder, want_dcont=True)
    k = store.k_of(s["first_passage"], c.T)
    d = store.dcont_dense(s["dcont_row"], s["dcont_start"], s["dcont_value"], len(s["g"]), c.T)
    return k, d, s["first_passage"], s["g"]


def test_the_study_and_its_conditions(stored):
    tmp, cfg = stored
    st = sd.open(cfg)
    assert st.name == "sd" and st.sizes == [16, 24] and st.betas == ["1"]
    assert st.rates(16) == ["0.05", "0.2"]
    assert st.depth(24) == 40 and all(c["done"] for c in st.conditions())
    rows = st.stored()
    assert {(r["n"], r["p"]) for r in rows} == {
        (16, "0.05"),
        (16, "0.2"),
        (24, "0.05"),
        (24, "0.2"),
    }
    r = next(r for r in rows if (r["n"], r["p"]) == (16, "0.05"))
    assert r["rows"] == 24 and r["deepest"] == 80 and r["d_cont"] and r["dcont_cap"] is None
    assert st.stored(n=24, detail=True)[0]["known_to"] in (
        40,
        None,
    )  # None: every row purified by 40
    assert st.stored(beta="0.5") == []


def test_trajectories_are_what_the_store_holds(stored):
    tmp, cfg = stored
    st = sd.open(cfg)
    plan = planner.make(config_mod.load(cfg))
    for n in (16, 24):
        for p in ("0.05", "0.2"):
            tr = st.trajectories(n, p)
            k, d, fp, g = _read(plan, n, p)
            assert np.array_equal(tr.k, k[:, : tr.T + 1]) and np.array_equal(tr.d, d[:, : tr.T + 1])
            assert np.array_equal(tr.graph, g) and tr.T == 40 and tr.rows == 24
            assert np.all(tr.d[tr.k == 0] == 0)  # d_cont is zero wherever k = 0
    assert np.array_equal(
        st.trajectories(16, 0.05).k, st.trajectories(16, "0.05").k
    )  # a float rate


def test_g_t_half_and_t_ex_are_what_their_definitions_say(stored):
    tmp, cfg = stored
    st = sd.open(cfg)
    tr = st.trajectories(24, "0.2")
    G, se = tr.good_fraction()
    ind = (tr.k > 0) & (tr.d >= 2)
    assert np.array_equal(G, ind.mean(axis=0)) and np.all(se >= 0)
    first = next((t for t in range(1, tr.T + 1) if G[t] >= 0.5), None)
    value, err = sd.crossing_with_error(tr, 0.5, B=50, seed=1)
    if first is None:
        assert np.isnan(value) and np.isnan(sd.crossing(G, 0.5))
    else:
        want = (
            first - 1 + (0.5 - G[first - 1]) / (G[first] - G[first - 1])
            if G[first] > G[first - 1]
            else first
        )
        assert value == pytest.approx(want) == pytest.approx(sd.crossing(G, 0.5))
    assert err >= 0 or np.isnan(err)
    fpass = tr.first_passage()
    hit = ind[:, 1:]
    reached = hit.any(axis=1)
    assert np.array_equal(fpass.observed, reached)
    assert np.array_equal(fpass.times[reached], np.argmax(hit, axis=1)[reached] + 1)
    held = (tr.k[:, -1] > 0) & ~reached
    assert np.array_equal(fpass.never, ~(reached | held))
    t, o = fpass.kept()
    assert len(t) == int((reached | held).sum())
    # the Kaplan-Meier curve against a brute-force product over the distinct event times
    F = sd.km_curve(fpass)
    S = np.ones(tr.T + 1)
    for layer in range(tr.T + 1):
        s = 1.0
        for u in sorted(set(t[o].tolist())):
            if u <= layer:
                s *= 1 - ((t == u) & o).sum() / (t >= u).sum()
        S[layer] = s
    assert np.allclose(F, 1 - S)
    q = sd.km_quantiles(fpass, (0.25, 0.5, 0.75), B=20)
    for qq, (v, e) in q.items():
        i = np.flatnonzero(qq <= F)
        assert (np.isnan(v) and not len(i)) or (len(i) and v <= i[0] and v >= i[0] - 1)
        assert np.isnan(e) or e >= 0
    pur = tr.purification()
    assert np.array_equal(pur.observed, tr.first_passages[:, 0] >= 0)


def test_the_km_helpers_on_a_tiny_censored_sample():
    t = np.array([1.0, 2.0, 2.0, 3.0, 3.0])
    o = np.array([True, True, False, True, False])
    F = sd._km_curve(t, o, 4)
    # at risk 5: S(1) = 4/5; at risk 4 at layer 2, one event: S(2) = 4/5 * 3/4; two leave, at risk 2 at layer 3, one
    # event: S(3) = 3/5 * 1/2
    assert np.allclose(1 - F, [1, 0.8, 0.6, 0.3, 0.3])
    assert sd._quantile_of(F, 0.0) == 0.0 and np.isnan(sd._quantile_of(F, 0.9))
    assert sd._quantile_of(np.array([0.0, 0.0, 0.5, 1.0]), 0.25) == pytest.approx(1.5)
    G = np.array([[0.0, 0.2, 0.6, 0.6], [0.0, 0.0, 0.0, 0.1]])
    c = sd._crossings_of(G, 0.5)
    assert c[0] == pytest.approx(1 + (0.5 - 0.2) / (0.6 - 0.2)) and np.isnan(c[1])
    assert sd._crossings_of(np.array([0.0, 0.5, 0.5]), 0.5)[0] == 1  # a step lands on the layer


def test_means_are_the_derived_sums(stored):
    tmp, cfg = stored
    st = sd.open(cfg)
    plan = planner.make(config_mod.load(cfg))
    c = plan.condition(24, plan.points[0].key, "0.05")
    sums = derive.load(plan.data, c.folder, 24, len(c.target), 1)
    tr = st.trajectories(24, "0.05")
    m, se, cnt = tr.mean_dcont()
    alive = derive.at(sums, "alive", 40)
    with np.errstate(invalid="ignore", divide="ignore"):
        want = derive.at(sums, "d_sum", 40) / alive
    ok = cnt > 0
    assert np.allclose(m[ok], want[ok]) and np.array_equal(cnt, alive.astype(int))
    mk, _ = tr.mean_k()
    assert np.allclose(mk, derive.at(sums, "k_sum", 40) / (24 * 24))
    value, err = sd.bootstrap(tr, lambda t: t.good_fraction()[0][-1], B=20)
    assert value == tr.good_fraction()[0][-1] and err >= 0


def test_depths_and_row_sets(stored):
    tmp, cfg = stored
    st = sd.open(cfg)
    with pytest.raises(ValueError, match="stored only to layer 40 < 80"):
        st.trajectories(16, "0.05", depth=80)
    known = st.trajectories(16, "0.05", depth=80, rows="known")
    assert (
        known.T == 80 and 12 <= known.rows <= 24
    )  # the deep run's 12 rows, and any row purified by layer 40
    first = st.trajectories(16, "0.05", depth=80, rows=12)
    assert first.rows == 12 and set(first.graph) == set(range(12))
    short = st.trajectories(16, "0.05", depth=20)  # a smaller depth: the same rows, cut
    assert np.array_equal(short.k, st.trajectories(16, "0.05").k[:, :21])
    with pytest.raises(FileNotFoundError, match="nothing stored"):
        st.trajectories(16, "0.3")
    with pytest.raises(ValueError, match="rows asked are stored"):
        st.trajectories(16, "0.05", rows=99)
    sub = st.trajectories(16, "0.2").subset(np.array([1, 1, 3]))
    assert sub.rows == 3 and np.array_equal(sub.k[0], sub.k[1])


def test_open_reads_no_condition_until_conditions_is_asked(stored, monkeypatch):
    tmp, cfg = stored
    read = store.read

    def refuse(*a, **k):
        raise AssertionError("sd.open read a stored condition")

    monkeypatch.setattr(store, "read", refuse)
    st = sd.open(cfg)
    assert st.sizes == [16, 24] and st.depth(24) == 40
    monkeypatch.setattr(store, "read", read)
    assert all(c["done"] and c["stored"] == c["rows"] for c in st.conditions())
    assert st.first_passage(16, "0.05").times.shape == (24,)


def test_first_passage_from_the_store_is_the_trajectories_one(stored):
    tmp, cfg = stored
    st = sd.open(cfg)
    for n in (16, 24):
        for p in ("0.05", "0.2"):
            tr = st.trajectories(n, p)
            order = np.lexsort((tr.circuit, tr.graph))
            want = tr.first_passage(2)
            got = st.first_passage(n, p, q=2)
            assert np.array_equal(got.times, want.times[order])
            assert np.array_equal(got.observed, want.observed[order])
            assert np.array_equal(got.never, want.never[order]) and got.T == want.T
    assert st.first_passage(16, "0.05", rows=5).times.shape == (5,)


def test_open_reads_another_data_folder(stored):
    tmp, cfg = stored
    elsewhere = tmp / "copy_of_data"
    if not elsewhere.exists():
        shutil.copytree(tmp / "data", elsewhere)
    st = sd.open(cfg, data=elsewhere)
    assert st.data == elsewhere.resolve()
    assert np.array_equal(
        st.first_passage(16, "0.2").times, sd.open(cfg).first_passage(16, "0.2").times
    )


def test_first_passage_under_a_stop_rule(tmp_path):
    """The same circuits with and without circuit.stop_at_distance: trajectories() refuses the stopped rows past their
    stop, and first_passage() reads them, equal to the full run's first passages."""
    stop = {"stop_at_distance": {"at_least": 2, "not_before": 0}}
    full = _cfg(tmp_path, "full", location={"data": "full"}, sizes=[16])
    ended = _cfg(tmp_path, "ended", location={"data": "ended"}, sizes=[16], circuit=stop)
    assert study("run", full) == 0 and study("run", ended) == 0
    a, b = sd.open(full), sd.open(ended)
    with pytest.raises(ValueError, match="stop rule"):
        b.trajectories(16, "0.05")
    for p in ("0.05", "0.2"):
        x, y = a.first_passage(16, p), b.first_passage(16, p)
        assert np.array_equal(x.times, y.times) and np.array_equal(x.observed, y.observed)
        assert np.array_equal(x.never, y.never)
    assert a.first_passage(
        16, "0.05"
    ).observed.any()  # the test compares reached rows, not only censored ones


def test_records_at_reads_what_trajectories_read(tmp_path):
    """A study recording d_cont at every layer and again at given depths: records_at's k and at_depths d_cont equal
    trajectories() at those layers, row for row in (graph, circuit) order."""
    layers = [0, 5, 12, 30]
    rec = ["k", "d_cont", {"name": "at_depths", "depths": layers, "observables": ["d_cont"]}]
    cfg = _cfg(
        tmp_path,
        sizes=[16],
        depth={"scaling": "const", "coefficient": 30},
        record=rec,
        circuit={"circuits_per_graph": 2},
    )
    assert study("run", cfg) == 0
    st = sd.open(cfg)
    for p in ("0.05", "0.2"):
        tr = st.trajectories(16, p)
        order = np.lexsort((tr.circuit, tr.graph))
        many = st.records_at(16, p, layers)
        for t in layers:
            one = st.records_at(16, p, t)
            assert np.array_equal(one["k"], many[t]["k"]) and np.array_equal(
                one["k"], tr.k[order, t]
            )
            assert np.array_equal(one["at_depths"]["dcont"].astype(np.int64), tr.d[order, t])
            assert np.array_equal(one["graph"], tr.graph[order]) and np.array_equal(
                one["circuit"], tr.circuit[order]
            )
        assert "at_depths" not in st.records_at(16, p, 7)  # not a recorded layer: k only
    assert st.records_at(16, "0.2", 12, rows=3)["k"].shape == (6,)


def test_k_passage_is_the_first_layer_with_k_at_most_level(stored):
    tmp, cfg = stored
    st = sd.open(cfg)
    for n in (16, 24):
        for p in ("0.05", "0.2"):
            tr = st.trajectories(n, p)
            order = np.lexsort((tr.circuit, tr.graph))
            for level in (0, 1, 3):
                got = st.k_passage(n, p, level)
                k = tr.k[order]
                hit = (k <= level).any(axis=1)
                want = np.where(hit, np.argmax(k <= level, axis=1), tr.T)
                assert np.array_equal(got.times, want.astype(float)) and np.array_equal(
                    got.observed, hit
                )
            pur = tr.purification()
            assert np.array_equal(st.k_passage(n, p, 0).times, pur.times[order])


def test_a_capped_record_answers_only_what_it_can(tmp_path):
    cfg = _cfg(
        tmp_path,
        record=["k", {"name": "d_cont", "cap": 2}],
        sizes=[16],
        rates={"list": ["0.1"]},
        sampling={"mode": "direct", "graphs_per_beta": 8},
    )
    assert study("run", cfg) == 0
    tr = sd.open(cfg).trajectories(16, "0.1")
    assert tr.dcont_cap == 2 and tr.good_fraction(2)[0].shape == (41,)
    for call in (lambda: tr.mean_dcont(), lambda: tr.good(3)):
        with pytest.raises(store.Capped):
            call()


def test_the_other_records_are_read_as_stored(tmp_path):
    record = [
        "k",
        {"name": "d_cont", "cap": 2},
        "N_log",
        {"name": "site_information", "depths": [0, 3, 10, 30]},
        "first_touch",
    ]
    cfg = _cfg(
        tmp_path,
        sizes=[16],
        rates={"list": ["0.05"]},
        depth=40,
        record=record,
        sampling={"mode": "direct", "graphs_per_beta": 8},
        circuit={"stop_at_distance": {"at_least": 2, "not_before": 12}},
    )
    assert study("run", cfg) == 0
    st = sd.open(cfg)
    rows = st.stored()
    assert all(r["N_log"] and r["first_touch"] and r["site_layers"] == [0, 3, 10, 30] for r in rows)
    T = 12  # H1: every row is known there
    tr = st.trajectories(16, "0.05", beta="1", depth=T)
    assert tr.nlog.shape == (8, T + 1) and np.array_equal(tr.distance_two(), tr.good(2))
    assert (
        tr.site_layers == (0, 3, 10)
        and tr.sites_at(0).shape == (8, 16)
        and np.all(tr.sites_at(0) == 2)
    )
    with pytest.raises(ValueError, match="not at 4"):
        tr.sites_at(4)
    assert np.all((tr.sites_at(10) > 0).sum(axis=1) == tr.nlog[:, 10])
    bare = tr.bare()
    assert bare[:, 0].tolist() == [16] * 8
    assert np.all(bare[~np.isnan(bare)] <= tr.nlog[~np.isnan(bare)])
    tb = tr.bare_time()
    assert np.all(tb.times[tb.observed] == tr.first_touch[tb.observed].max(axis=1))
    sub = tr.subset(np.array([1, 1, 3]))
    assert sub.nlog.shape == (3, T + 1) and np.array_equal(sub.first_touch[0], tr.first_touch[1])
    known = st.trajectories(16, "0.05", beta="1", depth=40, rows="known")
    assert known.final_layer.max() <= 40 and len(known.site_layers) == 4
    assert sd.open(cfg).betas == ["1"]


def test_a_mixture_study_and_several_betas_need_their_own_arguments(tmp_path):
    multi = _cfg(tmp_path, "multi", betas={"list": ["0", "1"]}, sizes=[16], rates={"list": ["0.2"]})
    assert study("run", multi) == 0
    st = sd.open(multi)
    with pytest.raises(ValueError, match="several betas"):
        st.rates(16)
    assert st.rates(16, "1") == ["0.2"] and st.trajectories(16, "0.2", beta="0").rows == 24


def test_open_reads_direct_sampling_studies_only(monkeypatch):
    monkeypatch.setattr(sd.config_mod, "load", lambda path: {"sampling": {"mode": "mixture"}})
    with pytest.raises(ValueError, match="direct-sampling"):
        sd.open("any.json")


def test_readme_and_the_helpers_that_need_the_optional_layer(stored):
    tmp, cfg = stored
    st = sd.open(cfg)
    out = st.analysis_folder("zz_figures")
    path = sd.readme(
        out,
        "Test figures",
        ["G(T) = P(k(T) > 0 and d_cont(T) >= 2)."],
        {"01_G": ["G.pdf", "G.png"]},
    )
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# Test figures") and "`01_G/`: G.pdf, G.png" in text
    assert "## Figures" not in sd.readme(out, "Tables", ["a table"], {}).read_text(encoding="utf-8")
    assert set(sd.rate_colors(["0.2", "0.05"])) == {"0.05", "0.2"}
    # figure helpers import the plotting and analysis layer lazily and name it when it is absent
    tr = st.trajectories(16, "0.2")
    for call, what in (
        (lambda: sd.front(tr), "front"),
        (lambda: sd.front_table(st, 16), "front"),
        (lambda: sd.size_colors([16, 24]), "size_colors"),
        (lambda: sd.label(None, "a"), "label"),
        (lambda: sd.legend(None), "legend"),
        (lambda: sd.save(None, out, "01", "x"), "save"),
        (lambda: sd.style().__enter__(), "style"),
    ):
        with pytest.raises(
            ImportError, match=rf"studydata\.{what} needs sparsegf2\.study\.\w+.*optional"
        ):
            call()
