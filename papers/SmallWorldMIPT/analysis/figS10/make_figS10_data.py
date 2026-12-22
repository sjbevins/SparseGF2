"""Fig. S10's plotted numbers: every CSV of figures/figS10, written to analysis/figS10/out/.

    python make_figS10_data.py [--fss DIR] [--out DIR]

At each angle fitted at all three n_max (256, 512, 1024): the fit of Eq. (S32) with n = 64 to n_max and the 16th and
84th percentiles of its refits (200 at n_max = 256 and 512, 2000 at 1024), from ../fss/out. A few seconds.
Definitions: README.md.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "fss"))
from cells import J  # noqa: E402
from common import num, parse, parser, write  # noqa: E402
from model import load_fits, load_refits  # noqa: E402

NMAX = [256, 512, 1024]
PANEL = {"p_c": "a", "nu": "b", "z": "c"}
THETA = np.arange(J) * math.pi / 98
BETA = np.sin(THETA) ** 2


def main() -> int:
    ap = parser("Fig. S10's plotted numbers from the fits.", HERE, data=False)
    ap.add_argument("--fss", default=str(HERE.parent / "fss" / "out"), help="the output of ../fss/fss.py")
    args = parse(ap)
    fits = {nm: load_fits(Path(args.fss), nm) for nm in NMAX}
    refits = {nm: load_refits(Path(args.fss), nm) for nm in NMAX}
    angles = sorted(set.intersection(*(set(fits[nm]) for nm in NMAX)))
    for k, s in PANEL.items():
        rows = []
        for j in angles:
            row = [str(j), num(THETA[j]), num(BETA[j])]
            for nm in NMAX:
                lo, hi = np.nanpercentile(refits[nm][k][j], [16, 84])
                row += [num(fits[nm][j][k]), num(lo), num(hi)]
            rows.append(row)
        write(args.out / s / f"figS10_{s}.csv",
              ["j", "theta", "beta"] + [f"{q}_n{nm}" for nm in NMAX for q in ("fit", "q16", "q84")], rows)
    print(f"written to {args.out}: {len(angles)} angles")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
