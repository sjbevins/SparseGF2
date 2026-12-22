# Fig. 4

Fig. 4 of the Letter (one column, 243 x 250.5 pt): measurement-induced purification from the ring to fully rewired
graphs. At each of 50 rewiring angles $\theta_j = j\pi/98$ ($\beta = \sin^2\theta$), the median purification time
$\tau_1$ is fitted by finite-size scaling over $n = 64$-1024.

| file | what |
|---|---|
| `make_fig4.py` | draws the whole figure with the four panel scripts: `fig4.pdf`, `.svg`, `.png` (PNG 600 dpi) |
| `fig4_common.py` | the canvas, style, colors, the drawing helpers (points with bars, bands, the theta axis, the size keys, the collapse of (c) and (d)), and saving |
| `a/`, `b/`, `c/`, `d/` | each panel: `plot_fig4<x>.py`, which draws `fig4<x>.pdf`, `.svg`, `.png` (its cell of the whole figure), and its CSVs |
| `fig4_numbers.json` | every per-angle fit value, including those not drawn ($\omega$, $b$, $\chi^2$, $y$ at $p_c$) |
| `checks.json` | the record of how this folder was checked against the paper's figure: redrawn from these files, the figure and each panel match it pixel for pixel |

Plot: `python make_fig4.py`, or a panel alone, `python a/plot_fig4a.py`, with Python 3, numpy, and matplotlib (made
with Python 3.14.2, numpy 2.5.4, and matplotlib 3.11.2). The scripts read only the CSVs of this folder.
`python ../../reproduce.py check fig4` redraws the figure and compares it with the paper's.

## Definitions

- **$n$**: the number of qubits. **Graph**: a Watts-Strogatz graph, a ring with each qubit bonded to its two nearest
  neighbors on each side ($2n$ bonds), each bond rewired with probability $\beta$; $\beta = 0$ is the ring, and
  $\beta = 1$ gives fully rewired graphs.
- **Layer**: $n/2$ random two-qubit Clifford gates on random bonds, then each qubit measured with probability $p$.
  **$R$**: the reference; each qubit starts in a Bell pair with its own qubit of $R$. **$k = S(R)$**: the logical
  qubits left.
- **$\tau_1$**: a circuit's first layer with $k \le 1$. **$\mathrm{med}\,\tau_1$**: its interpolated Kaplan-Meier
  median over the circuits of a cell (one circuit per graph, 1000 graphs; a circuit with $k > 1$ at $T = 16n$ is
  censored). **$y = \ln\mathrm{med}\,\tau_1$**.
- **The fit** (Eq. (1) of the Letter), at each angle: $y = z\ln n + F(x) + n^{-\omega}G(x)$ with
  $x = (\delta + b\,\delta^2)\,n^{1/\nu}$ and $\delta = p - p_c$, $F$ and $G$ Chebyshev polynomials of degrees 8 and 2.
- **Errors**: bands and bars are the 16-84% range over 2000 graph resamples (the graphs of each size drawn again with
  replacement). The end labels give one error, the statistical and systematic errors in quadrature.
- **$\lambda_2$**: the algebraic connectivity, the second-smallest eigenvalue of the graph Laplacian, averaged over
  1000 graphs per $(n, \theta)$.

## Panels

| panel | plotted | from |
|---|---|---|
| (a) | $p_c$ against $\theta$ (black line, 16-84% band); the ring and $\beta = 1$ as larger points in blue and red, with dashed lines at their $p_c$ and their values; inset: $\lambda_2(\theta)/\lambda_2(0)$ for $n = 64$-256 (viridis, light to dark) | `fig4a_pc.csv`, `fig4a_ends.csv`, `fig4a_inset.csv` |
| (b) | $\nu$ (plum, left axis) and $z$ (green, right axis) against $\theta$, each a line with its band; the ends marked and labeled | `fig4b_exponents.csv`, `fig4b_ends.csv` |
| (c) | the collapse on the ring: $\mathrm{med}\,\tau_1/(n^z e^{n^{-\omega}G})$ against $x$, one color per size (light: small $n$); inset: the same against $p$, crossing at $p_c$ (gray dashed) | `fig4c_points.csv`, `fig4c_inset.csv`, `fig4c_fit.csv` |
| (d) | the same at $\beta = 1$ | `fig4d_points.csv`, `fig4d_inset.csv`, `fig4d_fit.csv` |

## The CSVs

- `fig4a_pc.csv`: `j`, `theta`, `beta`, `p_c`, `p_c_q16`, `p_c_q84` (50 angles).
- `fig4a_ends.csv`, `fig4b_ends.csv`: one row per end and quantity: `value`, the bar (`bar_lo`, `bar_hi`), the marker
  colors, the dashed line ((a) only), the label (`label`, its position `label_x`, `label_y`, and color), and the label's
  parts: `fit_value`, `stat`, `syst`, and `total` (the combined error).
- `fig4a_inset.csv`: `n`, `j`, `theta`, `beta`, `gain` ($\lambda_2(\theta)/\lambda_2(0)$), `color`, `graphs`.
- `fig4b_exponents.csv`: `j`, `theta`, `beta`, `nu`, `nu_q16`, `nu_q84`, `z`, `z_q16`, `z_q84`.
- `fig4c_points.csv`, `fig4d_points.csv`: one row per cell: `n`, `p`, `x`, `y` (the collapsed quantity), `bar_lo`,
  `bar_hi`, `color`, `ln_med_tau1` with its 16-84% range (`ln_med_q16`, `ln_med_q84`), `sigma`, and `top_up` (1 for
  the ring's added rates).
- `fig4c_inset.csv`, `fig4d_inset.csv`: `n`, `p`, `y`, `color` (each size's line, in $p$).
- `fig4c_fit.csv`, `fig4d_fit.csv`: the fit at that end: `p_c`, `nu`, `z`, `omega`, `b`, `G0`, `chi2`, `dof`,
  `chi2_per_dof`, `cells`, and `inset_p_c_line`.

The color columns record what is drawn; the scripts compute the colors themselves (`fig4_common.shades`,
`viridis_sizes`).

## How these numbers are made

The simulations of the purification transition (the Supplemental Material's table of runs) are the datasets theta50
($n = 64$-256, `purification-transition/theta50.json`), theta50-n512 ($n = 512$,
`purification-transition/theta50-n512.json`), and n1024 ($n = 1024$, `purification-transition/n1024.json`) of
[`../../simulations`](../../simulations/README.md): 50 angles, depth $T = 16n$, 1000 graphs per $(n, \theta, p)$, one
circuit each, master seeds 2026102017 (graphs), 2026102029 (circuits), and 2026102039 (measurements). The
finite-size-scaling fit and its 2000 graph-resample refits are made once for Figs. 4 and S8-S10 by
[`../../analysis/fss`](../../analysis/fss) (about 2.2 h on one core); [`../../analysis/fig4`](../../analysis/fig4)
turns that fit, and the graphs of theta50 for the inset of (a), into every data CSV here and compares it with this
folder: `python ../../reproduce.py analysis fig4` (which runs the fit first), or, in that folder,
`python ../fss/fss.py all`, `python make_fig4_data.py`, and `python ../check.py fig4`. At $n = 64$-256 the cells pool the graphs
over angles, reweighted to each angle's $\beta$. The end labels' errors use one input that is not computed
there, the bootstrap calibration factors of $p_c$ and $\nu$ at the two ends ([`calibration.csv`](../../analysis/fss/calibration.csv)).
