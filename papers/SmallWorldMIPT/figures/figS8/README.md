# Fig. S8

Fig. S8 of the Supplemental Material (seven columns, 6.78 in wide): the final finite-size-scaling fit, Eq. (S32), at the
seven angles of the main text's Fig. 2, n = 64-1024.

| file | what |
|---|---|
| `make_figS8.py` | draws it with the seven panel scripts: `figS8.pdf`, `.svg`, `.png` (PNG 300 dpi) |
| `figS8_common.py` | canvas, style, colors, size key, a column's two axes, saving |
| `j00/` ... `j49/` | each angle: `plot_figS8_jJJ.py`, which draws `figS8_jJJ.*`, and its CSVs |
| `checks.json` | the record of how this folder was checked against the paper's figure: redrawn from these files, the figure matches it pixel for pixel |

Plot: `python make_figS8.py`, or `python j10/plot_figS8_j10.py`, with numpy and matplotlib (made with numpy 2.5.4 and
matplotlib 3.11.2). `python ../../reproduce.py check figS8` redraws the figure and compares it with the paper's.

## Definitions

- **tau_1**: a circuit's first layer with at most one logical qubit left; **med tau_1**: its median over a cell's
  circuits.
- **Cell**: one size n, rate p, and angle; **y** = ln med tau_1, with **sigma** its standard deviation over 2000 graph
  resamples.
- **theta_j** = j pi/98; **beta** = sin^2 theta.
- **delta** = p - p_c; **x** = (delta + b delta^2) n^(1/nu).
- **Model**: y = z ln n + F(x) + n^(-omega) G(x), minimizing chi^2 = sum ((y - y_fit)/sigma)^2.
- **F**, **G**: Chebyshev series, degrees K = 8 and K_G = 2, in 2 (x - x_min)/(x_max - x_min) - 1 (x's extremes over
  the cells).
- **z**: dynamical exponent; **nu**: the window narrows as n^(-1/nu); **omega**: the correction's exponent; **b**: the
  scaling field's quadratic coefficient.
- **Collapse**: med tau_1/(n^z e^(n^-omega G)), which the model sets to e^F.

## Panels

- Top: med tau_1 against p per size, points with bars e^y (1 - e^-sigma) and e^y (e^sigma - 1); the fit per size
  (lines); p_c (dashed) and its 16-84% range over the resample refits (gray).
- Bottom: the collapse against x, same bars. Inset: the collapse against p per size (lines); at beta > 0 over
  p_c - 0.045 to p_c + 0.055, up to 1.8 exp F(0).

Columns j = 0, 10, 13, 18, 23, 30, and 49 (beta = 0, 0.099, 0.164, 0.298, 0.452, 0.673, and 1), in #2079e0, #656ee6,
#9063df, #b259cc, #ce51ae, #e34c87, and #ef4f5a; sizes as tints, 0.3 of the color at n = 64 to full at 1024. The beta = 0
column carries the y labels and the top row's tick values.

## Fitted parameters

| j | p_c | p_c 16-84% | nu | z | omega | b | chi^2/dof |
|---|---|---|---|---|---|---|---|
| 0 | 0.14474 | 0.14466-0.14481 | 1.273 | 0.995 | 1.504 | -2.35 | 193.1/193 |
| 10 | 0.27286 | 0.27163-0.27503 | 2.339 | 0.286 | 0.463 | -0.81 | 299.9/294 |
| 13 | 0.29989 | 0.29876-0.30137 | 2.297 | 0.236 | 0.368 | -1.14 | 361.3/356 |
| 18 | 0.33301 | 0.33178-0.33475 | 2.317 | 0.270 | 0.452 | -1.00 | 303.4/382 |
| 23 | 0.35335 | 0.35213-0.35478 | 2.318 | 0.278 | 0.483 | -1.01 | 425.1/418 |
| 30 | 0.37068 | 0.36923-0.37237 | 2.329 | 0.207 | 0.360 | -1.19 | 349.5/432 |
| 49 | 0.37587 | 0.37444-0.37765 | 2.316 | 0.220 | 0.368 | -1.28 | 382.6/437 |

Cells = dof + 17 parameters. Full precision and coefficients: `figS8_jJJ_fit.csv`.

## Data

| parameter | value |
|---|---|
| sizes | 64-256 by 32, 512, 1024 |
| circuits | one per graph, 1000 graphs per condition, to T = 16n |
| n <= 256 | graphs pooled over angles, reweighted to beta_j |
| datasets | theta50, theta50-n512, n1024 |
| seeds | graphs 2026102017, gates 2026102029, measurements 2026102039; resamples [20261116, 2000, n] |
| simulator | SparseGF2 3.0.0.dev12 |

CSVs, floats as shortest round-trip decimals:

- `figS8_jJJ.csv`: `n`, `p`, `y`, `sigma`, `is_topup` (1 for the ring's rates 0.1425 and 0.1435 at n = 512 and 1024),
  `y_fit`, `x`, `med_tau1`, `err_lo`, `err_hi`, `collapse`, `collapse_lo`, `collapse_hi`.
- `figS8_jJJ_curves.csv`: `n`, `p`, `med_tau1_fit` (80 rates per size).
- `figS8_jJJ_fit.csv`: the parameters, `p_c_q16`, `p_c_q84`, `dof`, `cells`, `x_min`, `x_max`, `f0`-`f8`, `g0`-`g2`,
  `exp_F0`.

## How these numbers are made

The datasets are theta50 (`purification-transition/theta50.json`), theta50-n512
(`purification-transition/theta50-n512.json`), and n1024 (`purification-transition/n1024.json`) of
[`../../simulations`](../../simulations/README.md). The fit and its 2000 refits are made by
[`../../analysis/fss`](../../analysis/fss), shared with Figs. 4, S9, and S10; [`../../analysis/figS8`](../../analysis/figS8)
turns them into every CSV here and compares it with this folder: `python ../../reproduce.py analysis figS8` (which runs
the whole fit first, about 2.2 h on one core), or, in that folder, the `fss.py` steps for the seven angles (about
20 min), `python make_figS8_data.py`, and `python ../check.py figS8`.
