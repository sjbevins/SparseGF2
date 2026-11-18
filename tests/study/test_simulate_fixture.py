"""simulate.chunks against the reference it was ported from, array by array.

simulate_chunks.npz was written by data/make_simulate_fixture.py from the reference implementation's simulate.chunks
on the tiny cases of data/simulate_cases.json (n = 16, two betas, two rates, three graphs of two circuits; one case
records d_cont in full, N_log, I(i:R) and the first touches, the other d_cont capped under a stop rule). Equal arrays
mean build_circuit hands the circuit the arguments the reference handed it.
"""

import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from sparsegf2.study import config, points, simulate

DATA = Path(__file__).parent / "data"
SPEC = json.loads((DATA / "simulate_cases.json").read_text(encoding="utf-8"))
ROWS = [(g, c) for g in range(SPEC["graphs"]) for c in range(SPEC["circuits"])]


@pytest.fixture(scope="module")
def frozen():
    with np.load(DATA / "simulate_chunks.npz") as z:
        return {k: z[k] for k in z.files}


@pytest.mark.parametrize("case", sorted(SPEC["cases"]))
def test_chunks_equal_the_reference(tmp_path, frozen, case):
    cfg = config.check(dict(SPEC["cases"][case], location={"data": str(tmp_path)}))
    compared = 0
    for beta in SPEC["betas"]:
        for p in SPEC["rates"]:
            point = points.Point("rational", Fraction(beta), beta)
            (ch,) = simulate.chunks(cfg, point, SPEC["n"], p, ROWS, cfg["depth"], threads=2)
            assert ch["rows"] == ROWS
            for key, value in ch.items():
                name = f"{case}/{beta}/{p}/{key}"
                if key == "rows":
                    continue
                if key == "stop" or value is None:
                    assert name not in frozen, name
                    continue
                if key == "site_layers":
                    value = np.array(value, dtype=np.int64)
                got = np.asarray(value)
                assert name in frozen, name
                assert got.dtype == frozen[name].dtype, name
                assert np.array_equal(got, frozen[name]), name
                compared += 1
    expected = [k for k in frozen if k.startswith(case + "/")]
    assert compared + sum(1 for k in expected if k.endswith("/rows")) == len(expected)
    assert compared >= 4 * 5  # every condition holds first passages, final layers, d0, ...
