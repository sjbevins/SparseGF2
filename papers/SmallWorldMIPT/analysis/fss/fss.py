"""The finite-size-scaling fit of med tau_1 at the 50 rewiring angles, shared by Fig. 4 and Figs. S8-S10.

    python fss.py all                                  # every step below, all angles and resamples (about 2.2 h)
    python fss.py read                                 # tau_1 of every graph and condition -> out/tau1/
    python fss.py cells --B 2000 [--angles 0 13 49]    # the cells -> out/cells_b2000/ (and --B 200 -> cells_b200/)
    python fss.py fit --nmax 1024 [--angles ...] [--resamples 0:1000]   # the data fit and refits -> out/fit_n1024/
    python fss.py merge --nmax 1024 [--angles ...]     # the parts -> out/fit_n1024/fits.csv, refits.csv
    python fss.py budget                               # the error budget of Fig. 4's end labels -> out/budget/

Reads theta50, theta50-n512, and n1024 (options --data, --dataset, --out as every script). The steps: cells.py (and
km.py, the Kaplan-Meier median), model.py, and budget.py. Definitions and seeds: README.md.
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one BLAS thread, as the fits were made (a threaded BLAS can change last digits)

import time  # noqa: E402
from pathlib import Path  # noqa: E402

from budget import budget  # noqa: E402
from cells import J, angle_cells, read_tau1, write_cells  # noqa: E402
from common import load_config, parse, parser  # noqa: E402
from model import NMAX_B, merge, run_fit  # noqa: E402

HERE = Path(__file__).resolve().parent
STEPS = ["read", "cells", "fit", "merge", "budget"]


def main() -> int:
    ap = parser("The finite-size-scaling fit of med tau_1 at the 50 angles.", HERE)
    ap.add_argument("step", choices=STEPS + ["all"])
    ap.add_argument("--B", type=int, default=2000, choices=[200, 2000], help="cells: the resamples")
    ap.add_argument("--nmax", type=int, default=1024, choices=[256, 512, 1024], help="fit, merge: the largest size")
    ap.add_argument("--angles", nargs="+", type=int, default=list(range(J)), help="cells, fit, merge: these angles j")
    ap.add_argument("--resamples", metavar="I:J", help="fit: only the refits of resamples I..J-1")
    ap.add_argument("--numpy", action="store_true",
                    help="cells: the pooled resamples in numpy instead of numba (the same numbers, 7-10x slower)")
    args = parse(ap)
    out, t0 = args.out, time.time()
    for step in STEPS if args.step == "all" else [args.step]:
        if step == "read":
            read_tau1(args.data, out)
        elif step == "cells":
            cfg50 = load_config("theta50")
            for B in ([2000, 200] if args.step == "all" else [args.B]):
                for j in args.angles:
                    t = time.time()
                    c = angle_cells(out, cfg50, j, B, compiled=not args.numpy)
                    write_cells(out, B, j, c)
                    print(f"  B = {B}, j = {j}: {len(c['y'])} cells in {time.time() - t:.0f} s", flush=True)
        elif step == "fit":
            for nmax in ([1024, 512, 256] if args.step == "all" else [args.nmax]):
                r0, r1 = map(int, args.resamples.split(":")) if args.resamples else (0, NMAX_B[nmax])
                for j in args.angles:
                    run_fit(out, nmax, j, r0, r1)
        elif step == "merge":
            for nmax in ([1024, 512, 256] if args.step == "all" else [args.nmax]):
                merge(out, nmax, args.angles)
        else:
            budget(out)
    print(f"done in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
