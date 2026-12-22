# Fig. 3 from the simulation data

`make_fig3_data.py` makes every CSV of [`figures/fig3`](../../figures/fig3) from four datasets, in about 5 minutes on
one core (most of it reading the data).

```
python make_fig3_data.py      # reads simulations/data/<dataset>, writes out/
python ../check.py fig3       # compares out/ with figures/fig3/, CSV by CSV
```

Options: `--data DIR` (the datasets in `DIR/<dataset>`), `--dataset NAME=DIR` (one dataset from another folder),
`--out DIR`, and `--panels a c` (only those panels; the link is made with (a)). The datasets are made by
`sparsegf2 study run <config>` in [`simulations/`](../../simulations):

| dataset | config | used for |
|---|---|---|
| fp-10k | `coding-front/fp-10k.json` | (a), (b), and (d): n = 64-8192 |
| fronts-100k | `coding-front/fronts-100k.json` | (a), (b), and (d): β = 1, n = 512-4096 (100,000 graphs) |
| fp-large-n | `coding-front/fp-large-n.json` | (d): n = 16384, 32768 |
| leaky-n2048 | `supporting/leaky-n2048.json` | (c) |

## Definitions

- **n**: number of qubits; **β**: the rewiring probability (β = 0 the ring, β = 1 fully rewired); **p**: the measurement
  rate; **T**: depth in layers. Each qubit starts in a Bell pair with its own qubit of the reference R; **k** = S(R).
- **ℓ**: the number of exposed qubits, each holding information about R on its own (I(q:R) > 0, the record `N_log`);
  ℓ = 0 exactly when k > 0 and d_cont ≥ 2 (no single qubit reveals anything about the code).
- **τ_enc**: a circuit's first layer with k > 0 and ℓ = 0; never if it purifies first or reaches the depth without it.
  The coding-front datasets stop every circuit at its τ_enc (`stop_at_distance`) and record min(d_cont, 2), so τ_enc
  is the first layer at which the stored d_cont is 2 (before k = 0): `Study.first_passage(n, p, q=2)`.
- **Φ_n(T)** = P(τ_enc ≤ T), over all circuits (one never encoded counts as not yet). **T_enc** = med τ_enc: the depth
  where Φ_n first reaches 1/2, linear between layers. **w** = T_3/4 − T_1/4, the depths where Φ_n reaches 3/4 and 1/4
  (same rule). **u** = (T − T_enc)/w.
- **⟨ℓ | k > 0⟩**: the mean of ℓ over the circuits holding a code at T. **T_1/n**: the first layer T ≥ 1 where
  ⟨ℓ | k > 0⟩ falls below 1 (⟨ℓ | k > 0⟩/n below 1/n), linear between layers.
- **p ≃ p_c/2**: p = 0.0728 at β = 0 and 0.1779 at β = 1.
- **Resamples**: every dataset has one circuit per graph, so a resample of the circuits is a resample of the graphs,
  with replacement. Error bars and bands are the 16th and 84th percentiles over the resamples (`numpy.quantile` /
  `numpy.percentile`, linear interpolation).

## The CSVs

τ_enc at p ≃ p_c/2 for each (β, n) comes from the dataset holding the most graphs of that condition: graph g of a
condition is the same circuit in fp-10k, fronts-100k, and fp-large-n (the same graph law, seeds, and stop rule), so the
smaller datasets are subsets of the larger. Graphs 0..G−1 are used, G being the dataset's graph count for that size
(`sampling.graphs_per_beta`): 100,000 at n ≤ 256 and 10,000 at n = 384-4096 (fp-10k), 100,000 at β = 1,
n = 512-4096 (fronts-100k), 1,000 at n = 8192 (fp-10k), 100 at n = 16384 and 32768 (fp-large-n).

| CSV | contents |
|---|---|
| `a/fig3a_fronts.csv` | Φ_n(T) at T = 4..1000 for n = 256-4096 at both ends (τ_enc > 1000 counts as not yet), and its 16-84% band (`Phi_lo`, `Phi_hi`) over 200 resamples. One generator, `numpy.random.default_rng(20261117)`, drawn curve after curve in the CSV's order (β = 0 then 1, n ascending): 200 draws of `rng.integers(0, G, G)` per curve. Φ and the band are written in single precision (float32), as the figure's curves were kept. |
| `fig3_link.csv` | the link from (a) to (c): T_enc of n = 2048, β = 1 (from (a)'s curve, full precision), and `p_star` = 0.18, the rate of (c)'s fronts (every 0.01) nearest p = 0.1779. |
| `b/fig3b_fronts.csv` | the curves of (a) on u = −4..6 every 0.01: Φ_n(T_enc + u w), Φ_n linear between layers (`numpy.interp`), with each curve's T_enc and w; Φ_n over the condition's whole depth. |
| `c/fig3c_map.csv` | leaky-n2048, β = 1: ⟨ℓ | k > 0⟩/n at every rate p ≥ 0.05 (every 0.005, 181 rates) and layer T = 1..1000, over the 1,000 circuits; empty where no circuit holds a code. Single precision (float32), as the map was kept. |
| `c/fig3c_fronts.csv` | leaky-n2048, β = 1, every 0.01 from p = 0.05: T_enc (from N_log: the first layer with k > 0 and ℓ = 0) and T_1/n, where reached by T = 1000, each rounded to 3 decimals, with the lengths of its error bar below and above (`err_lo`, `err_hi`: T minus the 16th percentile, the 84th minus T, of the rounded values, at least 0; 0 where fewer than 95% of the resamples reach the level). The 200 resamples per rate were drawn in two passes, each with its own generator `default_rng(20261110)` and 200 draws of `rng.integers(0, 1000, 1000)` per (β, p) in turn: β = 0 then β = 1 at p = 0.01-0.35, then β = 0 then β = 1 at p = 0.36-0.95. The β = 0 draws only keep the streams in step; β = 0 is not read. |
| `d/fig3d_tc.csv` | T_enc at p ≃ p_c/2 for the 17 sizes n = 64-32768, over each condition's whole depth, and its 16-84% range over 1000 resamples; each rounded to 3 decimals (the range left empty if more than 2.5% of the resamples never reach 1/2). The resamples of (n, β) are one multinomial draw each, `default_rng([n, i, 5]).multinomial(G, [1/G]*G, size=1000)` with i = 0 for β = 0 and 1 for β = 1 (drawn 50 at a time, the same stream). |
| `d/fig3d_fits.csv` | the fits over n ≥ 512: β = 0, ln T_enc = ln A + x ln n (`power`); β = 1, T_enc = a + b ln n (`log`). Weighted least squares with weights 1/σ², σ the standard deviation (ddof 1) of the resampled ln T_enc (power) or T_enc (log) at each size, over the resamples defined at every fitted size; `slope_lo`, `slope_hi` the 2.5th and 97.5th percentiles of the slope fitted the same way (same σ) to each resample; `intercept` ln A or a; `chi2_dof` χ² / (sizes − 2); unrounded. `n_from`, `n_to`: the line is drawn over all sizes. |
