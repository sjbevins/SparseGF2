# Fig. S9 from the simulation data

`make_figS9_data.py` computes the loss landscapes of the final fit from the cells and data fits of [`../fss`](../fss)
and writes every CSV of [`figures/figS9`](../../figures/figS9). It needs the fit at the seven angles j = 0, 10, 13,
18, 23, 30, 49 only (the steps in [`../figS8`](../figS8)), or `python ../fss/fss.py all`.

```
python make_figS9_data.py         # reads ../fss/out, writes out/jJJ/   (31 min: 3.5-5 min per angle)
python ../check.py figS9          # compares out/ with figures/figS9/, CSV by CSV
```

Options: `--fss DIR` (the fit's output), `--out DIR`, and `--angles 0 10` (only those angles, each on its own: run
several in separate processes side by side, about 10 min over three; then `python ../check.py figS9 --partial`). It
needs numpy, SciPy (the search, `scipy.optimize.least_squares`), and what `../fss` needs. Runtime on our workstation,
one core per angle: 213, 215, 278, 272, 280, 286, and 306 s at j = 0, 10, 13, 18, 23, 30, and 49.

## Definitions

As [`figures/figS9/README.md`](../../figures/figS9/README.md): the fit of Eq. (S32) to the B = 2000 cells, n = 64-1024
(the ring's top-ups in), at j = 0, 10, 13, 18, 23, 30, 49; its best fit is `../fss`'s data fit (p_c, ν, ω, b; z
solved). Here:

- **χ²(p_c, ν, ω, b)**: the linear part (z, F's and G's coefficients) solved by weighted least squares
  (`numpy.linalg.lstsq` on the design divided by σ); with z held, z ln n is moved to the left side. Outside the fit's
  bounds (0.67 ≤ ν ≤ 5, 0.1 ≤ ω ≤ 6, |b| ≤ 60) it is 10¹².
- **Profile**: at fixed values of some parameters, χ² minimized over the other nonlinear ones by bounded least
  squares (SciPy's `least_squares(method="trf", x_scale="jac", xtol=ftol=gtol=1e-12, max_nfev=3000)`, bounds
  0 ≤ p_c ≤ 1 and those above), from a given start and from the best fit; the lower is kept. **Δχ²**: minus the best
  fit's χ².
- **Frames**: each parameter's axis spans its Δχ² ≤ 12 interval plus 10% on each side. At j = 10-30 the interval's
  ends are found from the best fit outward (first steps 0.001 in p_c, 0.01 in ν, 0.03 in ln ω, 0.05 in b, 0.003 in z,
  each next step 1.6 times longer, until Δχ² > 12), then by 12 bisections; the frame is clipped to the bounds (z: −2
  to 3). At the ends (j = 0, 49) they are bracketed by a coarse profile on 41 points over its own frame (steps from
  1e-4 in p_c at j = 0, 1e-3 at j = 49, 0.01 in ν, 0.03 in ln ω, 0.1 in b, 0.005 in z, growing by 1.6 until Δχ² > 40,
  plus 7.5% on each side, geometric in ω), then by 14 bisections (the ends' landscapes were made first, by that route).
- **Maps**: the ten pairs of (p_c, ν, ω, b, z) on 41 × 41 points, profiled in snake order, each point started from the
  previous point's solution and from the best fit; then up to 12 relaxation sweeps (a point is refitted from each
  neighbor with a lower χ² and keeps the lower value).
- **1D profiles**: 61 points at j = 0, 49, 41 at the other angles, each started from the previous point and the best
  fit. **s**: half the width of the profile's Δχ² ≤ 1 interval, its ends linear between points on each side of the
  lowest point (`numpy.interp`). **u, v**: the distances from the best fit in units of s.

## The CSVs

| CSV | contents |
|---|---|
| `jJJ/figS9_jJJ.csv` | `kx`, `ky`, `u`, `v`, `dchi2`: per pair (in the order above) its 41 × 41 points, u fastest. |
| `jJJ/figS9_jJJ_scales.csv` | per parameter: the best fit, s, the Δχ² ≤ 1 interval (`lo`, `hi`), the 1D profile's ends (`grid_min`, `grid_max`), and their reach from the best fit in units of s. |

Floats are Python's shortest round-trip decimals, unrounded.
