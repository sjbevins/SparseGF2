# Fig. S7 from the simulation data

`make_figS7_data.py` makes every CSV of [`figures/figS7`](../../figures/figS7) from one dataset and the Watts-Strogatz
graphs themselves, in about 10 minutes on one core: 6.5 min to read the 8550 conditions, 3.5 min for the graphs (1000
graphs at each angle from j = 0 up to the angle where both ratios have crossed).

```
python make_figS7_data.py     # reads simulations/data/leaky-part2, writes out/
python ../check.py figS7      # compares out/ with figures/figS7/, CSV by CSV
```

Options: `--data DIR` (the dataset in `DIR/leaky-part2`), `--dataset leaky-part2=DIR` (the dataset from another
folder), `--out DIR`, and `--panels b` (only that panel). The dataset is made by
`sparsegf2 study run supporting/leaky-part2.json` in [`simulations/`](../../simulations); the graphs are redrawn by
SparseGF2's graph sampler (`sparsegf2.study.fastgraph`). T_enc, the depth where F reaches 1/2, uses `level` of
[`analysis/fig3`](../fig3)'s `make_fig3_data.py`.

| dataset | config | used for |
|---|---|---|
| leaky-part2 | `supporting/leaky-part2.json` | (a) and (b): T_enc at n = 64-256, 384, 512, the 50 angles, p = 0.01-0.10 every 0.005 (8550 conditions) |
| (graphs only) | the graph seed of the config, 2026102017 | the gray span of (a): n = 64-256 and 512 |

## Definitions

- **n**: the number of qubits. **W(n, β)**: the ring C(n, 2) (each qubit bonded to its two nearest neighbors on each
  side; 2n bonds), each bond rewired with probability **β** = sin²θ_j, **θ_j** = jπ/98, j = 0-49 (the `j` of the
  CSVs). **p**: the measurement rate. Each qubit starts in a Bell pair with its own qubit of the reference R;
  **k** = S(R).
- **τ_enc**: a circuit's first layer T with k > 0 and N_log = 0 (the record `N_log`: no qubit holds information about R
  on its own, exactly d_cont ≥ 2).
- **T_enc**: the median of τ_enc over the 1000 circuits (one on each of graphs g = 0..999): the depth where
  F(T) = P(τ_enc ≤ T) first reaches 1/2, linear between layers. F is the Aalen-Johansen cumulative incidence with
  purification first competing and a circuit known only to its last layer censored there; no circuit of these 8550
  conditions purifies first or is censored, so F is the share of the circuits with τ_enc ≤ T. Stored to 4 decimals.
- **2nβ**: the expected number of rewired bonds. **ΔT_enc(β)** = T_enc(0) − T_enc(β), at the same (n, p).
- **λ₂**: the graph Laplacian's second-smallest eigenvalue; **L**: the mean shortest-path length, in bonds.
- **Gray span**: from the smallest 2nβ at which λ₂ doubles to the largest at which L halves, over n = 64-256 and 512.

## The CSVs

No resamples or random numbers are used, apart from the source qubits of L.

| CSV | contents |
|---|---|
| `a/figS7a.csv` | at each size and angle j = 1-49: the median and quartiles (`numpy.percentile`, 25, 50, 75, linear) over the 19 rates of T_enc(θ_j)/T_enc(0), the ratio of the 4-decimal T_enc taken to 6 significant digits; `x_2nbeta` = 2nβ_j to 6 significant digits. (These 6-digit values are those of the table the figure read.) |
| `a/figS7a_graphs.csv` | per size n = 64-256 and 512, the 2nβ at which λ₂(β)/λ₂(0) first rises to 2 (`lambda2_doubles`) and L(β)/L(0) first falls to 1/2 (`L_halves`) on the grid j = 1, 2, ...: ln(ratio) linear in θ between the two grid angles around the crossing; 4 significant digits. λ₂ and L are means over graphs g = 0..999 of (n, θ_j), each redrawn from the graph seed. L of a graph: from 64 source qubits drawn without replacement by `default_rng([n, j, g, 20261118]).choice(n, 64, replace=False)` (all qubits at n = 64), the mean distance to the other n − 1 (breadth-first search). λ₂: `numpy.linalg.eigvalsh` of the dense Laplacian. |
| `b/figS7b.csv` | per pair (n, p), 9 × 19 = 171: r_j = T_enc(θ_j)/T_enc(0) from T_enc to 6 significant digits, and the share of the drop (1 − r_j)/(1 − r_49) = ΔT_enc(β)/ΔT_enc(1); at each angle j = 0-49, the median, quartiles, minimum, and maximum over the pairs (`numpy.percentile` 0, 25, 50, 75, 100), 4 significant digits; `theta` = jπ/98, `beta` = sin²θ_j to 6 significant digits. `min` and `max` are not drawn. |
