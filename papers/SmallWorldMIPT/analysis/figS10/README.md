# Fig. S10 from the simulation data

`make_figS10_data.py` turns the finite-size-scaling fits of [`../fss`](../fss) into every CSV of
[`figures/figS10`](../../figures/figS10), in a few seconds.

```
python ../fss/fss.py all          # the cells (B = 2000 and 200) and the fits with n_max = 1024, 512, 256 (about 2.2 h)
python make_figS10_data.py        # reads ../fss/out, writes out/<panel>/
python ../check.py figS10         # compares out/ with figures/figS10/, CSV by CSV
```

Options: `--fss DIR` (the fit's output) and `--out DIR`. The rows are the angles fitted at all three n_max; after a fit
of some angles only, `python ../check.py figS10 --partial` compares each row made with the figure's row of the same
angle. The datasets are those of `../fss`. Runtime of the fits on our workstation, one core: the n_max = 256 and 512
fits with their B = 200 cells about 18 min for all 50 angles; the n_max = 1024 fits and their cells about 1.8 h.

## Definitions

As [`figures/figS10/README.md`](../../figures/figS10/README.md) and [`../fss/README.md`](../fss/README.md): the fit of
Eq. (S32) at each angle alone with n = 64 to n_max, and its refits to graph resamples, one draw per size shared by all
angles:

| n_max | cells | refits |
|---|---|---|
| 256 | the B = 200 cells (seed (20261114, 16, n)), n = 64-256 | 200 |
| 512 | the B = 200 cells, n = 64-512 (the ring's top-ups not in) | 200 |
| 1024 | the B = 2000 cells (seed (20261116, 2000, n)), n = 64-1024, the ring's top-ups in | 2000 |

The same start centers and starts at every n_max (`../fss/starts.csv`).

## The CSVs

| CSV | contents |
|---|---|
| `a/figS10_a.csv`, `b/figS10_b.csv`, `c/figS10_c.csv` | p_c, ν, and z: per angle `j`, θ = jπ/98 and β = sin²θ (numpy), and per n_max the fit (`fit_nN`) and the 16th and 84th percentiles of the refits (`q16_nN`, `q84_nN`; `numpy.nanpercentile`, linear interpolation). Unrounded. |
