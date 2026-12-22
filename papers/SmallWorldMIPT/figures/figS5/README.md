# Fig. S5

Fig. S5 of the Supplemental Material (two panels, 6.8 in wide): the decoupling size A* at p ~ p_c/2, ring (blue) and
beta = 1 (red).

| file | what |
|---|---|
| `make_figS5.py` | draws the whole figure with the two panel scripts: `figS5.pdf`, `.svg`, `.png` (PNG 300 dpi) |
| `figS5_common.py` | the canvas, style, colors, keys, panel labels, and saving |
| `a/`, `b/` | each panel: `plot_figS5a.py`, which draws `figS5a.*`, and its CSVs (`b/` holds the key of the two ends) |
| `checks.json` | the record of how this folder was checked against the paper's figure: redrawn from these files, the figure matches it pixel for pixel |

Plot: `python make_figS5.py`, or `python a/plot_figS5a.py`, with Python 3, numpy, and matplotlib (made with numpy
2.5.4 and matplotlib 3.11.2). `python ../../reproduce.py check figS5` redraws the figure and compares it with the
paper's.

## Definitions

- **A***: the longest arc A = {0, ..., a-1} holding no information, I(A:R) = 0; d_cont <= A* + 1.
- **T** = 8 log2 n, to the nearest layer (96 at n = 4096).
- **p ~ p_c/2**: 0.0728 on the ring, 0.1779 at beta = 1.
- **Fits** (weighted least squares in <A*>): beta = 1, <A*> = c n^a + d; ring, <A*> = a + b ln n.
- **DeltaA/sigma**: (<A*> - fit)/se(<A*>).
- **Bins** of (b): whole qubits, edges (m - 1/2)/n for the distinct m = round(n^(i/47)), i = 0..47, and one past the
  last.

## Panels

| panel | plotted | from |
|---|---|---|
| (a) | <A*>/n and se, n = 64-4096; fits/n; inset, DeltaA/sigma | `figS5a.csv`, `figS5a_curves.csv`, `figS5a_fits.csv` |
| (b) | share of circuits per bin of A*/n and binomial se, n = 4096 | `figS5b.csv` |

The forms were chosen by a blind prediction test; its scores are in `checks.json` (`form_choice`). In (b), A* = 0
lies in no bin (21 circuits on the ring, 2 at beta = 1).

## Data

| parameter | value |
|---|---|
| circuits | one on each of 1000 graphs per (n, beta) |
| n = 64-256 | dataset prefix-iar: theta50's circuits, master seeds 2026102029, 2026102017, 2026102039 |
| n = 384-4096 | dataset astar-large: the same ensemble and seeds, new draws |
| simulator | SparseGF2 3.0.0.dev12 |

CSVs, floats as shortest round-trip decimals:

- `a/figS5a.csv`: `beta`, `p`, `n`, `T`, `circuits`, `mean_astar_over_n`, `se`, `resid`.
- `a/figS5a_curves.csv`: `beta`, `n`, `fit_over_n`.
- `a/figS5a_fits.csv`: `beta`, `param` (`c`, `a`, `d` | `a`, `b`; `chi2`, `dof`), `value`.
- `b/figS5b.csv`: `beta`, `p`, `n`, `T`, `bin_lo`, `bin_hi`, `count`, `circuits`, `share`, `se`.

## How these numbers are made

The datasets are prefix-iar (`supporting/prefix-iar.json`) and astar-large (`supporting/astar-large.json`) of
[`../../simulations`](../../simulations/README.md), which record I(A:R) of every prefix A of the ring.
[`../../analysis/figS5`](../../analysis/figS5) remakes every CSV here from them and compares it with this folder:
`python ../../reproduce.py analysis figS5`, or `python make_figS5_data.py` in that folder and then
`python ../check.py figS5` (a few seconds: it reads only the conditions at p ~ p_c/2 and the layer T = 8 log2 n). No
resamples or random numbers are used.
