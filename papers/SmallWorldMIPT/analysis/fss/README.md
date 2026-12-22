# The finite-size-scaling fit, shared by Fig. 4 and Figs. S8-S10

`fss.py` fits Eq. (S32) to the median purification time τ₁ at each of the 50 rewiring angles θ_j = jπ/98, with its
graph-resample refits and the error budget of the two ends. It reads three datasets and writes into `out/`, which the
figure scripts ([`fig4`](../fig4), [`figS8`](../figS8), [`figS9`](../figS9), [`figS10`](../figS10)) read.

```
python fss.py all                  # every step below, all 50 angles: about 2.2 h on one core
python fss.py read                 # τ₁ of every graph and condition          -> out/tau1/        (3.3 min)
python fss.py cells --B 2000       # the cells of the final fit               -> out/cells_b2000/ (about 50 min)
python fss.py cells --B 200        # the cells of the n_max = 256, 512 fits and of the budget -> out/cells_b200/ (5 min)
python fss.py fit --nmax 1024      # the data fit and its 2000 refits per angle -> out/fit_n1024/ (about 60 min)
python fss.py fit --nmax 512       #   200 refits per angle                   -> out/fit_n512/    (7 min)
python fss.py fit --nmax 256       #   200 refits per angle                   -> out/fit_n256/    (6 min)
python fss.py merge --nmax 1024    # the parts -> fit_n1024/fits.csv, refits.csv (likewise 512, 256)
python fss.py budget               # the error budget of the ends (Fig. 4's labels) -> out/budget/ (17 s)
```

Options: `--data DIR` (the datasets in `DIR/<dataset>`), `--dataset NAME=DIR` (one dataset from another folder), and
`--out DIR`. The long steps split into parts that run side by side in separate processes: `--angles 0 10 49` (cells,
fit, merge) and `--resamples I:J` (fit: the refits of resamples I..J-1 only, written to `refits_<JJ>_<I>-<J>.csv`).
Each resample is deterministic on its own (its graph draw is fixed by the seeds below, its refit starts from the data
fit), so the parts give the numbers of one run; `merge` joins them and refuses a missing or doubled resample. In four
processes (`--angles` split four ways) the B = 2000 cells and the n_max = 1024 fits take about 25 min of wall time.

| file | what it does |
|---|---|
| `fss.py` | the command: the steps in order |
| `cells.py` | reads τ₁ (step `read`); the resamples, the pooling, and the cells (step `cells`) |
| `km.py` | the Kaplan-Meier median |
| `model.py` | Eq. (S32), its fit from the starts, the data fit and refits (step `fit`), and `merge` |
| `budget.py` | the error budget of the ends (step `budget`) |
| `starts.csv`, `calibration.csv` | inputs: the start centers of the fits and the calibration factors of the budget (below) |

| dataset | config | used for |
|---|---|---|
| theta50 | `purification-transition/theta50.json` | n = 64-256: the pooled cells (all 50 grid points) |
| theta50-n512 | `purification-transition/theta50-n512.json` | n = 512: each angle's own graphs |
| n1024 | `purification-transition/n1024.json` | n = 1024: each angle's own graphs |

It needs numpy, SciPy (the optimizer, `scipy.optimize.least_squares`), and SparseGF2: its study reader, its binomial
law (`sparsegf2.study.bankrules`), and numba (a dependency of SparseGF2), which compiles one loop, the Kaplan-Meier
median of each resample of a pooled cell (`km.pooled_medians_loop`). `python fss.py cells --numpy` does the same in
numpy (`km.pooled_medians(..., compiled=False)`): the same numbers, bit for bit, 7-10 times slower (the B = 2000
cells of j = 13 in 545 s against 75 s), so about 6 h for all the cells instead of 55 min. The BLAS runs
on one thread (the script sets it), as the fits were made: a threaded BLAS can change last digits.

Runtimes on our workstation, one core, beside other jobs: reading 196 s; the B = 200 cells 289 s for all 50 angles;
the B = 2000 cells 44-71 s per angle; the n_max = 1024 data fit under 1 s and its 2000 refits 39-96 s per angle; the
n_max = 512 and 256 fits with 200 refits each 438 s and 366 s for all 50 angles.

## Definitions

- **τ₁**: a circuit's first layer with k ≤ 1 (the stored first passage of level 1), censored when the circuit still
  holds k ≥ 2 at its depth T = 16n. One circuit per graph, graphs g = 0..999 of each (n, θ_j, p).
- **m**: a graph's number of attempted rewirings (the dataset's graph cache, `graphs/n<NNNN>_<tag>.npz`,
  `attempted_m`); m ~ Bin(2n, β), and given m the graph's law does not depend on β.
- **med τ₁**: the interpolated Kaplan-Meier median: the survival S is taken linear over the unit before the first
  time t with S(t) ≤ 1/2 (or over the gap to the previous time, if shorter), from S just before t to S(t); the median
  is where it crosses 1/2. Weighted (below), each circuit counts with its weight in the at-risk sums and the events.
- **Cell** (n, p) of angle j, **y** = ln med τ₁:
  - n = 64-256, **pooled**: the graphs of every grid point a of theta50 whose weight share is at least 10⁻³ when all
    50 are pooled, at the rates of grid point j inside its dense window (the first range of its rates in theta50's
    config), each pooled at the grid points that ran that rate. Graph g of grid point a weighs
    Bin(m_g; 2n, β_j)/C_{m_g}, C_m the pooled graphs with m attempts (post-stratification: each stratum m counts with
    its exact probability at β_j). A cell is kept when med ≥ 4, σ > 10⁻⁶, and the binomial mass of the strata without
    a graph is at most 0.01.
  - n = 512 and 1024: θ_j's own 1000 graphs, equal weights, every rate of the dataset; kept when med ≥ 4 and
    σ > 10⁻⁶. The ring's rates p = 0.1425 and 0.1435 (added after the protocol, `is_topup`) are in the B = 2000 cells
    and not in the B = 200 cells.
- **Resamples**: B draws of the 1000 graph indices per size n, `numpy.random.default_rng([*seed, n]).integers(0, 1000,
  size=(B, 1000))`, the same draw at every angle (and, for the pooled cells, the same index g at every pooled grid
  point, with C_m and the weights recomputed in each resample). B = 2000 with seed (20261116, 2000); B = 200 with seed
  (20261114, 16). A resample's cell is NaN where its median is censored or below 4. **σ**: the standard deviation
  (ddof 1) of the finite resampled y of the cell.
- **The fit** (Eq. (S32)): y = z ln n + F(x) + n^(−ω) G(x), x = (δ + bδ²) n^(1/ν), δ = p − p_c; F and G Chebyshev
  series of degrees 8 and 2 in 2(x − x_min)/(x_max − x_min) − 1, x's extremes over the cells. The linear part (z and
  the 12 coefficients) is solved by weighted least squares (`numpy.linalg.lstsq`, weights 1/σ), the nonlinear one
  (p_c, u = 1/ν, ln ω, b) by bounded least squares, SciPy's `least_squares(method="trf", xtol=ftol=gtol=1e-12,
  max_nfev=4000)`, with bounds p_c ± 0.05 around the start center (within 0.05-0.7), 0.2 ≤ u ≤ 1.5,
  0.1 ≤ ω ≤ 6, |b| ≤ 60; χ² = Σ((y − ŷ)/σ)²; dof = cells − 17. The data fit runs from 37 starts around the angle's
  start center (`starts.csv`): the center, and p_c + (−0.004, 0, 0.004) × ν·(0.9, 1, 1.1) × ω·(0.5, 1.6) ×
  b ∈ {0, b_center}; the lowest χ² is kept. Each resample's refit uses the resample's y (its NaN cells dropped) with the
  data's σ, from three starts: the data fit and the data fit with ln ω ± 0.4.
- **n_max**: the largest size fitted. 1024: the B = 2000 cells, 2000 refits (Fig. 4, Figs. S8-S10). 512 and 256: the
  B = 200 cells, 200 refits (Fig. S10). The B = 200 cells run to n = 1024 (the error budget's fits use them).

## The error budget of the ends (step `budget`)

The one error the Letter quotes for p_c, ν, and z at the ring (j = 0) and β = 1 (j = 49), Fig. 4's end labels:
**total** = √(stat² + syst²), the value written with the error rounded to its last digit (4, 1, 2 decimals for p_c,
ν, z at the ring; 3, 1, 2 at β = 1), at least 1.

- **stat**: the standard deviation (ddof 1) of the 2000 refits (n_max = 1024), times the calibration factor of
  `calibration.csv` for p_c and ν (z: the plain standard deviation).
- **syst**: the fit redone with one analysis choice changed at a time, on the B = 200 cells, n = 64-1024. First the
  **protocol fit**: started from the n ≤ 512 fit's parameters (`starts.csv`, with u and ln ω as the optimizer has them),
  the same with p_c + 0.0005 and with ln ω + 0.5, and 81 starts around its (p_c, ν) (p_c ± 0.004 × ν·(0.9, 1, 1.1) ×
  ω ∈ {0.4, 0.9, 1.8} × b ∈ {0, −3, 3}), p_c box ± 0.05. Then each **variant**, from the protocol fit's parameters and
  the 37 starts around it, p_c box ± 0.05 around it: `base` (unchanged), `L` (G of degree 1), `K10`, `K12`, `K14`
  (F of degree 10, 12, 14), `nmin96` (without n = 64), `winhi` (without the 20% of cells with the largest x),
  `winabs` (|x| ≤ 0.75 max|x|), x at the protocol fit; and `own` (n = 64-256 from each angle's own 1000 graphs, equal
  weights, in the same windows, instead of the pooled cells). Per source, the largest |shift| from `base`: the
  correction shape (L), the degree (K10, K12, K14), n_min (nmin96), the rate window (winhi, winabs); and two shifts
  from the protocol fit, rounded to 5 decimals: own graphs (`own`) and n_max (the n_max = 512 data fit against the
  protocol fit). syst = √(Σ source²). A variant fit that ends at a bound of the search (p_c on its box, ω = 0.1 or 6,
  ν = 0.67 or 5, |b| = 60) is degenerate, not an alternative: it is left out (`syst`, `total`, `label`, what the
  Letter quotes; the ring's `winabs` ends at ω = 0.1); `syst_all`, `total_all`, `label_all` keep it.

## The two inputs

`calibration.csv` holds the four calibration factors of the budget (p_c and ν at j = 0 and 49). A factor is
RMS(fit − truth)/sd over 20 injected fakes: each angle's n ≤ 512 fit taken as the truth, plus the real graph noise
(resample b minus the data, the B = 200 cells), refitted at n ≤ 256 by a joint multi-angle fit, over the sd of a
separate graph-resample bootstrap of that joint fit. It is an injection-recovery study with its own fit machinery, not
a step of this fit, so it is kept as an input (porting it would mean porting that joint fit and its two bootstraps,
about 1 h of compute).

`starts.csv` holds the 50 start centers (p_c, ν, ω, b, and u and ln ω as the optimizer has them) of the paper's fits:
the n ≤ 512 fit of an earlier step of the study. They are an input of the optimizer, not of the model: the minimum the
fit finds does not depend on them beyond its tolerance (that earlier fit, on the same B = 200 cells with other starts,
agrees with our n_max = 512 fit to 5 × 10⁻¹¹ in p_c), but the last digits do, so the exact centers are kept to
reproduce the paper's numbers digit for digit.

## What it writes (out/)

| file | contents |
|---|---|
| `tau1/n<NNNN>_j<JJ>.npz` | the read step: the rates (ascending), τ₁ (1000 graphs × rates; inf where censored), m, the depth, the β key |
| `cells_b<B>/theta_<JJ>.csv` | every kept cell of angle j in the fits' order (n = 64-256, then 512, then 1024; p ascending): `n`, `p`, `y`, `s` (σ), `is_topup`, and the 16th and 84th percentiles of the resampled y (`y_q16`, `y_q84`; `numpy.nanpercentile`) |
| `cells_b<B>/theta_<JJ>_boot.npy` | the resampled y, B × cells (float64; NaN: censored or below 4) |
| `fit_n<N>/fits.csv` | the data fit per angle: `p_c`, `nu`, `z`, `omega`, `b`, `chi2`, `dof`, `cells`, the optimizer's parameters (`pc_t`, `u_t`, `lw_t`, `b_t`), the p_c box, F's coefficients `f0`-`f8`, G's `g0`-`g2` |
| `fit_n<N>/refits.csv` | `j`, `rep`, and `p_c`, `nu`, `z`, `omega`, `chi2` of each refit |
| `budget/budget.csv`, `variants.csv` | per end value: the value, sd, factor, stat, syst, total, the label, and each source's shift; and the protocol and variant fits |

Floats are Python's shortest round-trip decimals, unrounded, so the CSVs carry the float64 values exactly.
