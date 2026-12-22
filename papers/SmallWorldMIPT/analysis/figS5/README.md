# Fig. S5 from the simulation data

`make_figS5_data.py` makes every CSV of [`figures/figS5`](../../figures/figS5) from two datasets, in a few seconds on
one core (it reads 30 conditions at one layer each).

```
python make_figS5_data.py     # reads simulations/data/<dataset>, writes out/
python ../check.py figS5      # compares out/ with figures/figS5/, CSV by CSV
```

Options: `--data DIR` (the datasets in `DIR/<dataset>`), `--dataset NAME=DIR` (one dataset from another folder),
`--out DIR`, and `--panels a` (only that panel). The datasets are made by `sparsegf2 study run <config>` in
[`simulations/`](../../simulations). Only the conditions at p ≃ p_c/2 and the layer T = 8 log₂ n are read, so a copy of
`prefix-iar.json` with only those two rates is enough for n = 64-256. Simulating astar-large takes much longer: it
records I(A:R) of every prefix at four depths, which took 32 min on 8 threads at n = 4096, β = 1 alone.

| dataset | config | used for |
|---|---|---|
| prefix-iar | `supporting/prefix-iar.json` | (a): n = 64-256 |
| astar-large | `supporting/astar-large.json` | (a) and (b): n = 384-4096 ((b): n = 4096) |

## Definitions

- **n**: the number of qubits; **β**: the rewiring probability (β = 0 the ring, β = 1 fully rewired); **p**: the
  measurement rate; **T**: the depth in layers, here T = 8 log₂ n to the nearest layer (48 at n = 64, 96 at n = 4096).
  Each qubit starts in a Bell pair with its own qubit of the reference R; **k** = S(R).
- **I(A:R)**: the mutual information with R of A = {0, ..., a−1}, the first a qubits in ring order (the record
  `prefix_information`, a = 0..n).
- **A***: the longest such arc holding no information, the largest a with I(A:R) = 0 (I = 0 at a = 0, so A* ≥ 0);
  d_cont ≤ A* + 1.
- **p ≃ p_c/2**: p = 0.0728 on the ring and 0.1779 at β = 1.
- **Circuits**: one circuit on each of graphs g = 0..999 per (n, β). Every circuit holds a code at T here (k > 0), and
  every average is over the circuits with k > 0.
- **Fits** (weighted least squares in ⟨A*⟩, weights 1/se(⟨A*⟩)²): β = 1, ⟨A*⟩ = c n^a + d; the ring,
  ⟨A*⟩ = a + b ln n. **ΔA/σ**: (⟨A*⟩ − fit)/se(⟨A*⟩).

## The CSVs

No resamples or random numbers are used.

| CSV | contents |
|---|---|
| `a/figS5a.csv` | per end and size n = 64-4096 (n ≤ 256 from prefix-iar, larger from astar-large): `circuits` with k > 0 at T, `mean_astar_over_n` = ⟨A*⟩/n over them, `se` = sd(A*) (ddof 1)/(n √circuits), and `resid` = ΔA/σ of the end's fit. Unrounded. |
| `a/figS5a_fits.csv` | the fits over all 15 sizes. β = 1: for each a on the grid 0.5, 0.5005, ..., 1.2 (`numpy.linspace(0.5, 1.2, 1401)`), c and d by weighted least squares (the normal equations), and the a of least χ²; `dof` = 15 − 3. The ring: a and b by weighted least squares in ln n; `dof` = 15 − 2. `chi2` = Σ ((⟨A*⟩ − fit)/se)². Unrounded (`dof` written as a float). |
| `a/figS5a_curves.csv` | each fit divided by n at 80 sizes `numpy.geomspace(64, 4096, 80)`. |
| `b/figS5b.csv` | n = 4096: the share of the 1000 circuits in each bin of A*/n and its binomial standard error √(share (1 − share)/1000). Bins of whole qubits: edges (m − 1/2)/n for the distinct m = round(n^(i/47)), i = 0..47 (`numpy.unique(numpy.round(numpy.geomspace(1, n, 48)))`), and one past the last (`numpy.histogram`). A* = 0 lies below the first edge and is in no bin: 21 circuits on the ring, 2 at β = 1. |
