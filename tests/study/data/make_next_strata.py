"""Generator of next_strata.json (documentation; it does not run in the suite).

It needs the reference framework (the "NEXT" survey folder, which holds the original points and mixture modules; not
public) and a Python with SparseGF2 installed. Run once, from any folder, and commit the output:

    python make_next_strata.py PATH/TO/NEXT/FOLDER next_strata.json

It records what the reference gives for the strata that the direct-sampling fixtures of rational betas do not reach:
the trajectories' seeds (run_seed) of theta points and of fixed-m strata, the exact quotas of mixture designs (rational
and theta-grid anchors), the near-minimax allocations, and whole designs of one size (design_size, with the anchors'
attempt counts drawn by the reference's graph law). tests/study/test_next_strata.py asserts that sparsegf2.study gives
the same values.
"""

import json
import sys
from fractions import Fraction
from pathlib import Path

MASTERS = [(2026102029, 2026102039), (7, 11)]  # (circuit, measurement)
GRAPH_MASTER = 2026102017


def main(next_folder: str, out: str) -> None:
    sys.path.insert(0, next_folder)
    import mixture
    import points

    def grid(count, indices=None):
        return points.points_of(
            {"betas": {"theta_grid": {"count": count, **({"indices": indices} if indices else {})}}}
        )

    def spec(st):
        if st.kind == "fixed_m":
            return {"kind": "fixed_m", "m": st.m}
        if st.kind == "theta":
            return {"kind": "theta", "t": f"{st.value.numerator}/{st.value.denominator}"}
        return {"kind": "rational", "beta": st.token}

    seeds = []
    strata = [
        points.Point("theta", Fraction(t))
        for t in ("1/6", "5/6", "1/4", "3/4", "7/29", "1/49", "48/49")
    ]
    strata += [points.Point("rational", Fraction(b), b) for b in ("0", "0.25", "0.3", "1")]
    for st in strata:
        for n in (16, 64, 1024):
            for mc, mm in MASTERS:
                seeds.append(
                    {
                        "stratum": spec(st),
                        "n": n,
                        "masters": [mc, mm],
                        "seed": list(st.run_seed(n, mc, mm)),
                    }
                )
    for n, ms in ((16, (0, 1, 7, 16, 32)), (64, (0, 3, 64, 128)), (1024, (0, 1024, 2048))):
        for m in ms:
            st = points.FixedM(m)
            for mc, mm in MASTERS:
                seeds.append(
                    {
                        "stratum": spec(st),
                        "n": n,
                        "masters": [mc, mm],
                        "seed": list(st.run_seed(n, mc, mm)),
                    }
                )

    anchor_sets = {
        "theta5": grid(5),
        "theta9": grid(9),
        "theta50_some": grid(50, [0, 3, 17, 25, 31, 49]),
        "rational": [points.Point("rational", Fraction(b), b) for b in ("0", "0.1", "0.5", "1")],
    }
    quotas = []
    for name, anchors in anchor_sets.items():
        for n in (8, 16, 64):
            N = [3 + 2 * j + (n % 5) for j in range(len(anchors))]
            quotas.append(
                {"anchors": name, "n": n, "N": N, "quotas": mixture.quotas(n, anchors, N)}
            )

    allocations = []
    for name, n, target, check in (
        ("theta5", 8, 4, 201),
        ("theta5", 16, 50, 401),
        ("theta9", 64, 100, 1001),
    ):
        a = mixture.optimize_allocation(n, [pt.float for pt in anchor_sets[name]], target, check)
        allocations.append(
            {"anchors": name, "n": n, "ess_target": target, "check_points": check, **a}
        )

    designs = []
    for name, n, sampling in (
        (
            "theta5",
            16,
            {
                "allocation": {"ess_target": 20},
                "anchor_graphs": {"share": 0.3},
                "ess_check_points": 401,
            },
        ),
        (
            "theta9",
            32,
            {
                "allocation": {"table": {"32": [5, 9, 13, 17, 21, 17, 13, 9, 5]}},
                "anchor_graphs": {"share": 0.25},
                "ess_check_points": 401,
            },
        ),
    ):

        def anchor_ms(pt, count, n=n):
            return [pt.graph(n, g, GRAPH_MASTER).attempted_m for g in range(count)]

        d = mixture.design_size(
            {"sampling": sampling}, n, anchor_sets[name], anchor_ms, lambda q: q
        )
        designs.append(
            {
                "anchors": name,
                "n": n,
                "sampling": sampling,
                "graph_master": GRAPH_MASTER,
                "design": d,
            }
        )

    Path(out).write_text(
        json.dumps(
            {
                "generator": "reference points/mixture",
                "anchor_sets": {k: [spec(p) for p in v] for k, v in anchor_sets.items()},
                "run_seeds": seeds,
                "quotas": quotas,
                "allocations": allocations,
                "designs": designs,
            },
            indent=0,
        )
    )
    print(
        len(seeds),
        "seeds,",
        len(quotas),
        "quota sets,",
        len(allocations),
        "allocations,",
        len(designs),
        "designs",
    )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
