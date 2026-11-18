"""Writes simulate_chunks.npz: what a reference implementation's simulate.chunks produces for the tiny cases of
simulate_cases.json (documentation, not run by the suite).

The reference was the survey framework this package was ported from, run at SparseGF2 c2d5fd4. Run it from that
framework's folder, with the interpreter that has SparseGF2 installed:

    python make_simulate_fixture.py <path of this folder>

The study modules of the reference (config, points, simulate) must be importable (the folder itself is the working
directory; it is put on the import path). The fixture holds, for each case, beta and rate, the arrays of every chunk, rows in the order of the cases'
sorted (g, c) rows. tests/study/test_simulate_fixture.py compares sparsegf2.study.simulate.chunks with it.
"""

import json
import os
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np


def main(here: Path) -> None:
    sys.path.insert(0, os.getcwd())  # the reference's folder
    import config as config_mod
    import points
    import simulate

    spec = json.loads((here / "simulate_cases.json").read_text(encoding="utf-8"))
    n = spec["n"]
    rows = [(g, c) for g in range(spec["graphs"]) for c in range(spec["circuits"])]
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, raw in spec["cases"].items():
            raw = dict(raw, location={"data": str(Path(tmp) / name)})
            cfg = config_mod.check(raw)
            for beta in spec["betas"]:
                point = points.Point("rational", Fraction(beta), beta)
                for p in spec["rates"]:
                    (ch,) = simulate.chunks(cfg, point, n, p, rows, cfg["depth"], threads=2)
                    for key, value in ch.items():
                        if key == "rows":
                            value = np.array(value)
                        elif isinstance(value, dict) or value is None:
                            continue
                        elif isinstance(value, tuple):
                            value = np.array(value, dtype=np.int64)
                        elif not isinstance(value, np.ndarray):
                            value = np.array(value)
                        out[f"{name}/{beta}/{p}/{key}"] = value
    np.savez_compressed(here / "simulate_chunks.npz", **out)
    print(len(out), "arrays")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
