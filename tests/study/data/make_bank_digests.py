"""Generator of bank_digests.json (documentation; it does not run in the suite).

It needs the reference framework (the "NEXT" survey folder, which holds the original wsgraph, fastgraph and points
modules) and a Python with SparseGF2 installed. Run once, and commit the output:

    python make_bank_digests.py PATH/TO/NEXT/FOLDER bank_digests.json

For a spread of strata, sizes and graph indices it records the edge digest, the attempted count and the seed of the
graph that the reference modules draw. tests/study/test_laws.py asserts that sparsegf2.study.laws, points and
fastgraph give the same digests bit for bit.
"""

import json
import sys
from fractions import Fraction
from pathlib import Path

MASTERS = [2026102017, 12345]


def main(next_folder: str, out: str) -> None:
    sys.path.insert(0, next_folder)
    import fastgraph
    import points
    import wsgraph

    cases = []

    def add(stratum, spec, n, g, master, law=wsgraph.VERTEX_MAJOR):
        if law == wsgraph.VERTEX_MAJOR:
            ref = stratum.graph(n, g, master)
            edges, m, seed = fastgraph.draw(stratum, n, g, master)
            assert wsgraph.edge_sha256(edges) == ref.edge_sha256 and m == ref.attempted_m
        elif stratum.kind == "rational":
            seed = stratum.graph_seed(n, g, master)
            ref = wsgraph.sample_beta(n, stratum.value, seed, law)
        else:
            seed = stratum.graph_seed(n, g, master)
            ref = wsgraph.sample_fixed_m(n, stratum.m, seed, law)
        cases.append(
            {
                "stratum": spec,
                "n": n,
                "g": g,
                "master": master,
                "law": law,
                "attempted_m": ref.attempted_m,
                "seed": list(ref.seed),
                "edge_sha256": ref.edge_sha256,
            }
        )

    for beta in ("0", "0.1", "0.5", "1", "0.01", "0.9"):
        pt = points.Point("rational", Fraction(beta), beta)
        for n in (16, 33, 64, 256):
            for g in (0, 1, 5):
                for master in MASTERS:
                    add(pt, {"kind": "rational", "beta": beta}, n, g, master)
                add(pt, {"kind": "rational", "beta": beta}, n, g, MASTERS[0], wsgraph.OFFSET_MAJOR)
    J = 50
    for j in range(J):
        t = Fraction(j, J - 1)
        if t in points.RATIONAL_T:
            continue
        pt = points.Point("theta", t)
        spec = {"kind": "theta", "t": f"{t.numerator}/{t.denominator}"}
        for n in (16, 64):
            for g in (0, 1):
                add(pt, spec, n, g, MASTERS[0])
        add(pt, spec, 256, 0, MASTERS[1])
    for n in (16, 64, 256):
        for m in (0, 1, n // 2, n, 2 * n - 1, 2 * n):
            st = points.FixedM(m)
            for g in (0, 1, 2):
                add(st, {"kind": "fixed_m", "m": m}, n, g, MASTERS[0])
            add(st, {"kind": "fixed_m", "m": m}, n, 0, MASTERS[0], wsgraph.OFFSET_MAJOR)
    Path(out).write_text(
        json.dumps({"generator": "reference wsgraph/fastgraph/points", "cases": cases}, indent=0)
    )
    print(len(cases), "cases")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
