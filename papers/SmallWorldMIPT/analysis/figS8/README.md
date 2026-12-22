# Fig. S8 from the simulation data

`make_figS8_data.py` turns the finite-size-scaling fit of [`../fss`](../fss) into every CSV of
[`figures/figS8`](../../figures/figS8), in a few seconds. It needs the fit at the seven angles j = 0, 10, 13, 18, 23,
30, 49 only (about 20 min on one core), or `python ../fss/fss.py all`.

```
python ../fss/fss.py read                                             # (3.3 min)
python ../fss/fss.py cells --B 2000 --angles 0 10 13 18 23 30 49      # (about 6 min)
python ../fss/fss.py fit --nmax 1024 --angles 0 10 13 18 23 30 49     # the fits and 2000 refits each (about 9 min)
python ../fss/fss.py merge --nmax 1024 --angles 0 10 13 18 23 30 49
python make_figS8_data.py         # reads ../fss/out, writes out/jJJ/
python ../check.py figS8          # compares out/ with figures/figS8/, CSV by CSV
```

Options: `--fss DIR` (the fit's output), `--out DIR`, and `--angles 0 49` (only those angles; then
`python ../check.py figS8 --partial`). The datasets are those of `../fss`: theta50, theta50-n512, and n1024.

## Definitions

As [`figures/figS8/README.md`](../../figures/figS8/README.md) and [`../fss/README.md`](../fss/README.md): the cells
(y = ln med τ₁, σ from 2000 graph resamples, n = 64-1024, the ring's top-ups in), and the final fit of Eq. (S32) at
j = 0, 10, 13, 18, 23, 30, 49 (n_max = 1024), its coefficients, and its 2000 refits.

## The CSVs

| CSV | contents |
|---|---|
| `jJJ/figS8_jJJ.csv` | every cell of the fit: `n`, `p`, `y`, `sigma`, `is_topup`; `y_fit` = z ln n + F(x) + n^(−ω) G(x) at the cell, with x = (δ + bδ²) n^(1/ν) (1/ν from the fitted ν) and F, G the fit's Chebyshev series in 2(x − x_min)/(x_max − x_min) − 1, x_min and x_max the cells' extremes; `x`; `med_tau1` = e^y with `err_lo` = e^y(1 − e^(−σ)) and `err_hi` = e^y(e^σ − 1); `collapse` = e^Y, Y = y − z ln n − n^(−ω) G(x), with the same relative bars. |
| `jJJ/figS8_jJJ_curves.csv` | at each size, e^ŷ at 80 rates evenly spaced (`numpy.linspace`) from the size's smallest to its largest cell rate. |
| `jJJ/figS8_jJJ_fit.csv` | the fit's p_c, ν, z, ω, b, χ², dof, cells, K = 8, K_G = 2, x_min, x_max, F's coefficients `f0`-`f8`, G's `g0`-`g2`; `p_c_q16`, `p_c_q84`, the 16th and 84th percentiles of p_c over the 2000 refits (`numpy.nanpercentile`); `exp_F0` = e^F(0); θ = jπ/98 and β = sin²θ (Python's `math`). |

Floats are Python's shortest round-trip decimals, unrounded.
