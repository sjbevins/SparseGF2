# Fig. S6 from the simulation data

`make_figS6_data.py` makes every CSV of [`figures/figS6`](../../figures/figS6) from three datasets, in about 3 minutes
on one core (most of it the 1000 multinomial resamples of each 100,000-graph condition).

```
python make_figS6_data.py     # reads simulations/data/<dataset>, writes out/
python ../check.py figS6      # compares out/ with figures/figS6/, CSV by CSV
```

Options: `--data DIR` (the datasets in `DIR/<dataset>`), `--dataset NAME=DIR` (one dataset from another folder), and
`--out DIR`. The three panels are made together: they all come from one table, T_enc against n with its resamples, the
table of Fig. 3(d), here with both fits at both ends. Reading the data, Φ_n, T_enc, the resamples, and the fits are
imported from [`analysis/fig3`](../fig3)'s `make_fig3_data.py`. The datasets are made by `sparsegf2 study run <config>`
in [`simulations/`](../../simulations):

| dataset | config | used for |
|---|---|---|
| fp-10k | `coding-front/fp-10k.json` | n = 64-8192 |
| fronts-100k | `coding-front/fronts-100k.json` | β = 1, n = 512, 1024, 2048, 4096 (100,000 graphs) |
| fp-large-n | `coding-front/fp-large-n.json` | n = 16384, 32768 |

## Definitions

- **n**: number of qubits; **β**: the rewiring probability (β = 0 the ring, β = 1 fully rewired); **p**: the measurement
  rate. Each qubit starts in a Bell pair with its own qubit of the reference R; **k** = S(R).
- **τ_enc**: a circuit's first layer with k > 0 and d_cont ≥ 2; never if it purifies first or reaches the depth
  without it. These datasets stop every circuit at its τ_enc (`stop_at_distance`) and record min(d_cont, 2), so τ_enc
  is the first layer at which the stored d_cont is 2 (before k = 0): `Study.first_passage(n, p, q=2)`.
- **T_enc**: the median of τ_enc over the circuits, Φ_n(T) = P(τ_enc ≤ T) over all of them (one never encoded counts as
  not yet) and T_enc the depth where Φ_n first reaches 1/2, linear between layers, over the condition's whole depth.
- **p ≃ p_c/2** = p_c^pin/2, with p_c^pin = 0.1457 (ring) and 0.3559 (β = 1): p = 0.0728 and 0.1779.
- **σ**: half the 16-84% range of T_enc over 1000 graph resamples.
- **Fits** over n ≥ 512: ln T_enc = ln A + η ln n (`power`) and T_enc = a + μ ln n (`log`). **ΔT/σ**:
  (T_enc − fit)/σ.
- **Local slopes**: between neighboring sizes n₁ < n₂, at √(n₁ n₂), ΔT_enc/Δ ln n and ΔT_enc/Δn, with the error
  √(σ₁² + σ₂²) over the same difference (the sizes' graphs are independent).

## The CSVs

τ_enc at p ≃ p_c/2 for each (β, n) comes from the dataset holding the most graphs of that condition: graph g of a
condition is the same circuit in fp-10k, fronts-100k, and fp-large-n (the same graph law, seeds, and stop rule), so the
smaller datasets are subsets of the larger. Graphs 0..G−1 are used, G being the dataset's graph count for that size
(`sampling.graphs_per_beta`): 100,000 at n ≤ 256 and 10,000 at n = 384-4096 (fp-10k), 100,000 at β = 1,
n = 512-4096 (fronts-100k), 1,000 at n = 8192 (fp-10k), 100 at n = 16384 and 32768 (fp-large-n).

Every dataset has one circuit per graph, so a resample of the circuits is a resample of the graphs. The 1000 resamples
of (n, β) are one multinomial draw each, `default_rng([n, i, 5]).multinomial(G, [1/G]*G, size=1000)` with i = 0 for
β = 0 and 1 for β = 1 (drawn 50 at a time, the same stream).

| CSV | contents |
|---|---|
| `a/figS6a.csv` | T_enc for the 17 sizes n = 64-32768 and its 16th and 84th percentiles over the resamples (`numpy.percentile`, linear), each rounded to 3 decimals (the range left empty if more than 2.5% of the resamples never reach 1/2); `sigma` = (q84 − q16)/2 of the rounded values; `resid_power`, `resid_log` = ΔT/σ of each fit, from the rounded T_enc, at the fitted sizes (empty below n = 512). The same numbers as `figures/fig3/d/fig3d_tc.csv`. |
| `a/figS6a_fits.csv` | both fits at both ends over n ≥ 512, from the unrounded T_enc: weighted least squares with weights 1/σ_y², σ_y the standard deviation (ddof 1) of the resampled ln T_enc (`power`) or T_enc (`log`) at each size, over the resamples defined at every fitted size; `slope` (η or μ), `intercept` (ln A or a), `ci_lo`, `ci_hi` the 2.5th and 97.5th percentiles of the slope fitted the same way (same weights) to each resample; `chi2`, `dof` = sizes − 2, `chi2_dof`; `n_min`, `n_max` the fitted sizes. Unrounded. |
| `a/figS6a_curves.csv` | both fits, A n^η and a + μ ln n, at 120 sizes `numpy.geomspace(64, 32768, 120)`. |
| `b/figS6b.csv` | between neighboring sizes: `n_mid` = √(n₁ n₂), `dT_dlnn` = (T₂ − T₁)/ln(n₂/n₁), `err` = √(σ₁² + σ₂²)/ln(n₂/n₁), from the rounded T_enc and σ. |
| `b/figS6b_curves.csv` | the favored fit's derivative d T_enc/d ln n at the 120 sizes: η A n^η on the ring (`power`), μ at β = 1 (`log`). |
| `c/figS6c.csv` | the same with Δn = n₂ − n₁ in place of Δ ln n: `dT_dn`, `err`. |
| `c/figS6c_curves.csv` | d T_enc/d n: η A n^(η−1) on the ring, μ/n at β = 1. |
