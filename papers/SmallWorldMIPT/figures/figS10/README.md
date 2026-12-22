# Fig. S10

Fig. S10 of the Supplemental Material (6.78 in wide): the fit of Eq. (S32) at each of the 50 angles, with the largest
size n_max = 256, 512, and 1024.

| file | what |
|---|---|
| `make_figS10.py` | draws it with the three panel scripts: `figS10.pdf`, `.svg`, `.png` (PNG 300 dpi) |
| `figS10_common.py` | canvas, style, colors, y ranges, a panel's drawing, saving |
| `a/`, `b/`, `c/` | p_c, nu, and z: `plot_figS10_X.py`, which draws `figS10_X.*`, and its CSV |
| `checks.json` | the record of how this folder was checked against the paper's figure: redrawn from these files, the figure matches it pixel for pixel |

Plot: `python make_figS10.py`, or `python b/plot_figS10_b.py`, with numpy and matplotlib (made with numpy 2.5.4 and
matplotlib 3.11.2). `python ../../reproduce.py check figS10` redraws the figure and compares it with the paper's.

## Definitions

- **Fit**: Eq. (S32), y = z ln n + F(x) + n^(-omega) G(x), x = (delta + b delta^2) n^(1/nu), delta = p - p_c, fitted
  to y = ln med tau_1 at each angle alone; F and G Chebyshev series of degrees K = 8 and K_G = 2.
- **p_c**: the critical rate; **nu**: the window narrows as n^(-1/nu); **z**: the dynamical exponent; **omega**: the
  correction's exponent.
- **n_max**: the largest size fitted, n = 64 to n_max.
- **Refits**: the fit repeated on graph resamples, one draw shared by all angles; 200 at n_max = 256 and 512, 2000 at
  1024. **Band**: their 16% and 84% at each angle.
- **theta_j** = j pi/98, j = 0-49; **beta** = sin^2 theta.

## Panels

- (a) p_c, (b) nu, (c) z against theta, beta on top. Lines: the fits; bands: alpha 0.3.
- Colors: the main text's Fig. 4, p_c #000000, nu #762A83, z #1B7837; n_max as tints, 1 - t (1 - c) with t = 0.3,
  0.65, and 1.
- Y ranges: p_c 0.13-0.40, nu 1-4, z -0.4-1.2. No fit lies outside; one band end does (z, n_max = 256, j = 35, 16%:
  -0.425).

## Shifts

The medians of shift/spread from n_max = 512 to 1024 that Sec. S9 quotes come from the pre-registered test, not from
this figure's CSVs: its n_max = 1024 fit used the 200-resample cells; spreads are half the 16-84% range of 50 paired
resample shifts.

## Data

Panel CSVs, shortest round-trip decimals: `j`, `theta`, `beta`, and `fit_nN`, `q16_nN`, `q84_nN` per n_max.

## How these numbers are made

The fits and refits at all three n_max are made by [`../../analysis/fss`](../../analysis/fss), the fit shared with
Figs. 4, S8, and S9, on the datasets theta50, theta50-n512, and n1024 (`purification-transition/*.json` in
[`../../simulations`](../../simulations/README.md)): n_max = 256 and 512 on the cells with 200 graph resamples, and
n_max = 1024 on the cells with 2000, the ring's added rates 0.1425 and 0.1435 included.
[`../../analysis/figS10`](../../analysis/figS10) turns them into every CSV here and compares it with this folder:
`python ../../reproduce.py analysis figS10`, or `python ../fss/fss.py all` (about 2.2 h on one core) and then
`python make_figS10_data.py` in that folder and then `python ../check.py figS10`.
