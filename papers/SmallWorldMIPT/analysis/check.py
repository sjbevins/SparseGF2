"""Compare the CSVs a make script wrote with the figure's, CSV by CSV.

    python check.py fig3                # analysis/fig3/out/ against figures/fig3/
    python check.py fig3 --out DIR      # DIR against figures/fig3/
    python check.py fig4 --partial      # a run on some angles or sizes: only the CSVs and rows it made

A cell matches when its text is the figure's, or when both are numbers that agree within half a unit of the figure's
last printed digit. Prints one line per CSV; exits 0 only if every CSV matches.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

ANALYSIS = Path(__file__).resolve().parent
FIGURES = ANALYSIS.parent / "figures"

# What the analysis does not make: the CSVs of a figure's layout, and the style columns (colors, markers, drawing
# order) of its data CSVs, which the figure sets.
LAYOUT = {
    "fig2": ["b/fig2b_arrows.csv", "b/fig2b_cans.csv", "b/fig2b_cartoon_labels.csv", "c/fig2c_colors.csv",
             "c/fig2c_inset_bonds.csv", "c/fig2c_inset_vertices.csv", "c/fig2c_insets.csv", "d/fig2d_guides.csv"],
}
STYLE = {
    "fig2": {"a/fig2a_curves.csv": ["beta_rank", "size_rank", "color", "marker"], "b/fig2b_curves.csv": ["color"],
             "b/fig2b_onsets.csv": ["color"], "d/fig2d_points.csv": ["marker", "fill", "color"],
             "d/fig2d_shares.csv": ["color"]},
    "fig4": {f: ["color"] for f in ("a/fig4a_inset.csv", "c/fig4c_inset.csv", "c/fig4c_points.csv",
                                    "d/fig4d_inset.csv", "d/fig4d_points.csv")},
}
# --partial: a row of these CSVs is compared with the figure's row of the same key; any other CSV made must be whole.
KEYS = {
    "fig2": {"c/fig2c_D.csv": ["j", "n"]},
    "fig4": {"a/fig4a_pc.csv": ["j"], "a/fig4a_inset.csv": ["n", "j"], "b/fig4b_exponents.csv": ["j"]},
    "figS1": {f"{p}/figS1{p}.csv": ["n", "j"] for p in "abcdefgh"},
    "figS10": {f"{p}/figS10_{p}.csv": ["j"] for p in "abc"},
}


def read(path: Path) -> list[list[str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.reader(f))


def number(s: str) -> float | None:
    """The finite number s holds, or None."""
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def half_unit(s: str) -> float:
    """Half a unit of the last digit printed in s ("46.159" -> 0.0005; "1e-05" -> 5e-06)."""
    mantissa, _, exponent = s.lower().partition("e")
    decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
    return 0.5 * 10.0 ** (int(exponent or 0) - decimals)


def compare(new: Path, ref: Path, style: list, key: list | None) -> tuple[bool, str]:
    """Whether the CSV made (new) matches the figure's (ref), and a note on how."""
    if not new.exists():
        return False, "not made"
    a, b = read(new), read(ref)
    columns = [c for c in b[0] if c not in style]
    if a[0] != columns:
        return False, f"columns {a[0]}, the figure's {columns}"
    if key:
        by_key = {tuple(r[b[0].index(c)] for c in key): r for r in b[1:]}
        pairs = [(r, by_key.get(tuple(r[a[0].index(c)] for c in key))) for r in a[1:]]
        if any(rb is None for _, rb in pairs):
            return False, "rows not in the figure's"
        note = f"{len(pairs)} of {len(b) - 1} rows"
    elif len(a) != len(b):
        return False, f"{len(a) - 1} rows, the figure's {len(b) - 1}"
    else:
        pairs, note = list(zip(a[1:], b[1:])), f"{len(b) - 1} rows"
    ok, differ = True, {}  # column -> (cells whose text differs, largest difference)
    for ra, rb in pairs:
        for i, name in enumerate(columns):
            x, y = ra[i], rb[b[0].index(name)]
            if x == y:
                continue
            fx, fy = number(x), number(y)
            d = abs(fx - fy) if fx is not None and fy is not None else math.inf
            ok &= d <= half_unit(y)
            cells, worst = differ.get(name, (0, 0.0))
            differ[name] = (cells + 1, max(worst, d))
    note += ", " + ("; ".join(f"{c}: {k} cells differ in text, by at most {w:.3g}" for c, (k, w) in differ.items())
                    or "identical text")
    if style:
        note += f" (style, not compared: {', '.join(style)})"
    return ok, note


def main() -> int:
    figures = sorted(p.name for p in FIGURES.iterdir() if p.is_dir())
    ap = argparse.ArgumentParser(description="Compare the CSVs a make script wrote with the figure's.")
    ap.add_argument("figure", choices=figures)
    ap.add_argument("--out", help="the CSVs made (default: analysis/<figure>/out)")
    ap.add_argument("--partial", action="store_true", help="a run on some angles or sizes: only what it made")
    args = ap.parse_args()
    ref = FIGURES / args.figure
    out = Path(args.out) if args.out else ANALYSIS / args.figure / "out"
    files = [p.relative_to(ref).as_posix() for p in sorted(ref.rglob("*.csv"))]
    files = [f for f in files if f not in LAYOUT.get(args.figure, [])]
    width = max(len(f) for f in files)
    bad = 0
    for f in files:
        if args.partial and not (out / f).exists():
            print(f"{f:<{width}}  -    not made (a partial run)")
            continue
        key = KEYS.get(args.figure, {}).get(f) if args.partial else None
        ok, note = compare(out / f, ref / f, STYLE.get(args.figure, {}).get(f, []), key)
        bad += not ok
        print(f"{f:<{width}}  {'yes' if ok else 'NO':<4} {note}")
    made = "made " if args.partial else ""
    print(f"{args.figure}: " + (f"{bad} CSV(s) differ" if bad else f"every CSV {made}matches"))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
