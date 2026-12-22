# Fig. 4 from the simulation data

`make_fig4_data.py` turns the finite-size-scaling fit of [`../fss`](../fss) and the graphs of theta50 into every data
CSV of [`figures/fig4`](../../figures/fig4), in about 4 minutes on one core (nearly all of it the inset of (a): 350,000
eigenvalue problems, 5 s at n = 64 to 72 s at n = 256).

```
python ../fss/fss.py all          # the shared fit -> ../fss/out (about 2.2 h on one core)
python make_fig4_data.py          # reads ../fss/out and simulations/data/theta50/graphs, writes out/
python ../check.py fig4           # compares out/ with figures/fig4/, CSV by CSV
```

Options: `--fss DIR` (the fit's output), `--data DIR` or `--dataset theta50=DIR` (the graph cache of theta50, for the
inset), `--out DIR`, and `--panels a c` (only those panels). (a) and (b) have a row for every angle the fit has; after
a fit of some angles only, `python ../check.py fig4 --partial` compares each row made with the figure's row of the
same angle.

| dataset | config | used for |
|---|---|---|
| theta50, theta50-n512, n1024 | `purification-transition/*.json` | (a)-(d), through `../fss` |
| theta50 (its graph cache) | `purification-transition/theta50.json` | the inset of (a): graphs g = 0..999 of n = 64-256 at the 50 angles |

## Definitions

As [`figures/fig4/README.md`](../../figures/fig4/README.md) and [`../fss/README.md`](../fss/README.md): med τ₁, the
cells, the fit of Eq. (S32) with n_max = 1024, and the 2000 graph-resample refits. Also:

- **16-84%**: the 16th and 84th percentiles of the finite refits of an angle (`numpy.percentile`, linear
  interpolation).
- **θ_j** = jπ/98 written as `numpy.arange(50) * numpy.pi / 98`, β = `numpy.sin(θ) ** 2`; the inset's θ and β are the
  graph statistics' own, θ = π·float(j/49)/2 (equal to θ_j to rounding).
- **λ₂**: the second-smallest eigenvalue of the Laplacian (degrees on the diagonal, −1 per bond) of each graph,
  `numpy.linalg.eigvalsh` on the dense matrix, with one BLAS thread (a threaded eigvalsh changes the last digits of the
  mean at n = 256 by about 1e-13); **gain** = the mean over graphs 0..999 (in graph order) over the ring's
  λ₂ = 4 − 2cos(2π/n) − 2cos(4π/n).
- **Bars**: as matplotlib draws an error bar, v − max(v − lo, 0) and v + max(hi − v, 0).

## The CSVs

| CSV | contents |
|---|---|
| `a/fig4a_pc.csv` | per angle: p_c of the fit and its 16-84% over the 2000 refits. Unrounded. |
| `a/fig4a_ends.csv` | the ends (j = 0, 49): `value` (the fit's p_c), the bar's ends (`bar_lo`, `bar_hi`: from the 16-84%), `dashed_line` (at the value), `fit_value`; the label: the value with its one error (`label`, `label_value`, `label_error`) and its parts `stat`, `syst`, `total`, from `../fss`'s error budget (`out/budget/budget.csv`); and how they are drawn: the end colors (#2079e0 at the ring, #ef4f5a at β = 1) for the marker face, the dashed line, and the label, the marker edge (#000000), and the label's position (x = π/2 − 0.09, y = value + 0.004 at the ring and + 0.009 at β = 1). |
| `a/fig4a_inset.csv` | λ₂(θ_j)/λ₂(0) for n = 64-256 (`gain`) and the graphs averaged (`graphs`, 1000). |
| `b/fig4b_exponents.csv` | per angle: ν and z of the fit and their 16-84%. |
| `b/fig4b_ends.csv` | the ends of ν and z, as (a)'s (no dashed line); marker edges in the series colors (ν #762a83, z #1b7837); labels at (0.08, ν − 0.045) and (π/2 + 0.01, ν + 0.2) for ν, (0.09, z) and (π/2 − 0.04, z + 0.10) for z, at the ring and β = 1. |
| `c/fig4c_points.csv`, `d/fig4d_points.csv` | every cell of the fit at j = 0 (c) and 49 (d): `x` = (δ + bδ²)n^u with the optimizer's u = 1/ν, `y` = e^Y, Y = y − z ln n − n^(−ω)G(x) (G from the fit's linear part, solved again at the fit's parameters; x mapped by the cells' extremes), its bar from the cell's 16-84% (e^(Y − (y − y16)) and e^(Y + (y84 − y)), drawn as above), `ln_med_tau1` = y, `ln_med_q16`, `ln_med_q84` (the 16th and 84th percentiles of the cell's 2000 resampled y, `numpy.nanpercentile`), `sigma`, `top_up`. |
| `c/fig4c_inset.csv`, `d/fig4d_inset.csv` | each size's line: p ascending, `y` = e^Y. |
| `c/fig4c_fit.csv`, `d/fig4d_fit.csv` | the fit: p_c, ν, z, ω, b, `G0` = G(0), χ², dof, χ²/dof, cells, and the inset's p_c line. |

Not written: the `color` column of the inset and of (c), (d) (viridis and the size shades of each end color, which the
plot scripts compute); `check.py` lists it without comparing it. The end labels' errors rest on one input that is not
computed here, the calibration factors of p_c and ν (`../fss/calibration.csv`; its README says where they come from).
