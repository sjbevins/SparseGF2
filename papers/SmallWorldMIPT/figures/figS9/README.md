# Fig. S9

Fig. S9 of the Supplemental Material (6.79 in wide): the loss landscapes of the final fits of Fig. S8 at the seven
angles of the main text's Fig. 2, ten pairs of parameters in two blocks of five rows.

| file | what |
|---|---|
| `make_figS9.py` | draws it with the seven panel scripts, and the color bar: `figS9.pdf`, `.svg`, `.png` (PNG 300 dpi; maps rasterized at 300 dpi) |
| `figS9_common.py` | canvas, style, colors, color scale, an angle's ten maps, saving |
| `j00/` ... `j49/` | each angle: `plot_figS9_jJJ.py`, which draws `figS9_jJJ.*` (its column of both blocks), and its CSVs |
| `checks.json` | the record of how this folder was checked against the paper's figure: redrawn from these files, the figure matches it pixel for pixel |

Plot: `python make_figS9.py`, or `python j10/plot_figS9_j10.py`, with numpy and matplotlib (made with numpy 2.5.4 and
matplotlib 3.11.2). `python ../../reproduce.py check figS9` redraws the figure and compares it with the paper's.

## Definitions

- **Fit**: Eq. (S32) fitted to y = ln med tau_1 at n = 64-1024 (Fig. S8).
- **Profile Delta chi^2**: at fixed values of the two parameters on the axes, chi^2 minimized over all others, minus
  the best fit's chi^2.
- **s**: a parameter's half-width, half its Delta chi^2 <= 1 interval along its own 1D profile.
- **u, v**: the two parameters' distances from the best fit, in units of their s.
- **Contours**: Delta chi^2 = 2.30 (solid) and 6.18 (dashed), the nominal 68% and 95% regions of two parameters.
- **Pairs**: (p_c, nu), (p_c, omega), (p_c, b), (p_c, z), and (nu, omega) left; (nu, b), (nu, z), (omega, b),
  (omega, z), and (b, z) right.
- **theta_j** = j pi/98; **beta** = sin^2 theta.

## Panels

- Each map: Delta chi^2 (viridis, log scale 0.1-30, lower values drawn as 0.1), the contours (white), and the best fit
  (red cross) at the origin; frame -3.2 to 3.2.
- Columns j = 0, 10, 13, 18, 23, 30, and 49 (beta = 0, 0.099, 0.164, 0.298, 0.452, 0.673, and 1). Titles: Fig. 2's
  colors (#2079e0, #656ee6, #9063df, #b259cc, #ce51ae, #e34c87, and #ef4f5a) at Oklch lightness 0.42, same hue.
- Color bar: tau_1, the observable.

## Half-widths

Best fits and s: Table S5 of the Supplemental Material; full precision in `figS9_jJJ_scales.csv`.

## Data

| parameter | value |
|---|---|
| cells | Fig. S8's (210 at beta = 0 to 454 at beta = 1) |
| maps | 41 x 41 points over each parameter's Delta chi^2 <= 12 interval, plus 10% per side |
| 1D profiles | 61 points (j = 0, 49), else 41 |
| search | bounded least squares (SciPy "trf"), 0.67 <= nu <= 5, 0.1 <= omega <= 6, abs(b) <= 60 |

CSVs, floats as shortest round-trip decimals:

- `figS9_jJJ.csv`: `kx`, `ky`, `u`, `v`, `dchi2` (per pair 41 x 41 rows, u fastest).
- `figS9_jJJ_scales.csv`: `param`, `best`, `s`, `lo`, `hi` (the Delta chi^2 <= 1 interval), `grid_min`, `grid_max`,
  `reach_lo`, `reach_hi` (the grid's ends from the best fit, in s).

## How these numbers are made

The landscapes are computed from the cells and data fits of [`../../analysis/fss`](../../analysis/fss), the fit shared
with Figs. 4, S8, and S10, on the datasets theta50, theta50-n512, and n1024 (`purification-transition/*.json` in
[`../../simulations`](../../simulations/README.md)). [`../../analysis/figS9`](../../analysis/figS9) recomputes every
CSV here and compares it with this folder: `python ../../reproduce.py analysis figS9` (which runs the whole fit first,
about 2.2 h on one core), or, in that folder, the `fss.py` steps for the seven angles and then
`python make_figS9_data.py` (about 31 min, or one angle per process side by side) and `python ../check.py figS9`.
