# Fig. 3(c): exposed qubits across depth and rate

- **Color**: ⟨ℓ | k > 0⟩/n on a log scale from 1/n to 1; light blue: below 1/n; gray, hatched: no circuit holds a
  code (all purified).
- **Cyan circles**: T_enc at p = 0.05-0.41; **black diamonds**: T_1/n at p = 0.05-0.49 and 0.56-0.59; every 0.01, at
  the rates where the front is computed. Error bars: the 16-84% range in T over 200 graph resamples, given where 95% of
  the resamples reach the level (36 of the 37 T_enc points, 42 of the 49 T_1/n points).
- **Magenta dashed**: across, p ≃ p_c/2 (the key: p_c/2), p = 0.1779, the rate of (a) at β = 1 (its tick: 0.178);
  down, the link from (a) at its T_enc to the star at p = 0.18, the fronts' rate nearest 0.1779 (there T_enc = 46.159,
  from 1,000 graphs). The key, lower left, names the three lines.
- n = 2048, β = 1. The map: every layer T = 1 ... 1000 (drawn from T = 4, as (a)), p = 0.05 ... 0.95 every 0.005
  (181 rates).
- 1,000 graphs per rate, one circuit each.

`fig3c_map.csv`: `p`, `T`, `ell` (⟨ℓ | k > 0⟩/n; empty where no circuit holds a code). `fig3c_fronts.csv`: `curve`
(`T_enc`, `T_1n`), `p`, `T`, `err_lo`, `err_hi` (the error bar's lengths below and above T, layers; 0: no range).

The dataset is leaky-n2048 (`supporting/leaky-n2048.json`) of [`../../../simulations`](../../../simulations/README.md);
[`../../../analysis/fig3`](../../../analysis/fig3) remakes both CSVs from it (its README gives the resamples' seeds).
