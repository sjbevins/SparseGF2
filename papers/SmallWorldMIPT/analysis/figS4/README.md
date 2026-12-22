# Fig. S4 from the simulation data

`make_figS4_data.py` makes every CSV of [`figures/figS4`](../../figures/figS4) from the dataset theta50, in 2.5-6
minutes on one core (most of it reading the data).

```
python make_figS4_data.py     # reads simulations/data/theta50, writes out/
python ../check.py figS4      # compares out/ with figures/figS4/, CSV by CSV
```

Options: `--data DIR` (the datasets in `DIR/<dataset>`), `--dataset theta50=DIR` (the dataset from another folder),
`--out DIR`, and `--panels a c` (only those panels). The dataset is made by `sparsegf2 study run <config>` in
[`simulations/`](../../simulations):

| dataset | config | used for |
|---|---|---|
| theta50 | `purification-transition/theta50.json` | every panel: n = 96-256 at the seven angles of Fig. 2, every rate it ran, every layer T = 1..16n |

## Definitions

- **θ**: β = sin²θ; θ_j = jπ/98. The seven angles: j = 0, 10, 13, 18, 23, 30, 49 (β = 0, 0.0993, 0.1638, 0.2976,
  0.4520, 0.6727, 1).
- **d_cont**: the length of the shortest exposed arc of consecutive qubits along the ring; ⟨d_cont | k > 0⟩, its mean
  over the circuits holding a code.
- **At r = 0.25**: at each layer T, where ⟨k | k > 0⟩/n falls through 0.25 as the rate p grows, ⟨d_cont | k > 0⟩ and
  its standard error, interpolated linearly between neighboring rates.
- **γ** = d ln⟨d_cont | k > 0⟩/d ln T, per size: the difference between layers round(T/1.25) and round(1.25 T).
- **α_T**: the slope of ln⟨d_cont | k > 0⟩ against ln n at one depth T for all sizes; weighted least squares over
  n = 96-256, weights (⟨d_cont | k > 0⟩/se)².

## The CSVs

Per condition (n, θ_j, p), over its 1000 circuits (graphs g = 0..999, one circuit each), at every layer T: the circuits
holding a code (k > 0), and the sums of k, d_cont, and d_cont² (d_cont = 0 where k = 0), from SparseGF2's
`derive.compute` on the stored change points. Then ⟨k | k > 0⟩/n, ⟨d_cont | k > 0⟩ = Σd/codes, and its standard error
√(max(Σd²/codes − mean², 0)/(codes − 1)). At r = 0.25, at each layer: over theta50's rates sorted, the first
neighboring pair with ⟨k | k > 0⟩/n ≥ 0.25 at the lower rate and < 0.25 at the higher (both defined), the mean and its
error interpolated linearly in ⟨k | k > 0⟩/n; none if no pair. The mean d(T) is then rounded to 4 decimals (numpy's
rounding), as it was kept, and (a) and (b) are made from the rounded means. No resampling anywhere.

Rows in drawing order: angle (j = 0, 10, 13, 18, 23, 30, 49), then n = 96 before 256, then T; `j`, `theta` (= jπ/98),
`beta` (= sin²θ). Floats are Python's shortest round-trip decimals.

| CSV | contents |
|---|---|
| `a/figS4a.csv` | `n`, `T`, `dcont_over_n` = d(T)/n at n = 96 and 256, at every layer T = 16..1536 with a crossing. |
| `b/figS4b.csv` | `n`, `T`, `gamma` = ln(d(T₊)/d(T₋))/ln(T₊/T₋), T₋ = round(T/1.25), T₊ = round(1.25 T), at T = 16..1536 where layer T₊ exists (≤ 16n), both means are defined and nonzero, and d(T₊) > 1.02 (at n = 96 the curve stops at T = 1229, its last layer being 1536). |
| `c/figS4c.csv` | `T`, `alpha_T`, `se`: at each layer T where every n = 96-256 has a crossing with nonzero mean and error, the weighted fit of ln d on ln n (unrounded d, weights (d/se)²): its slope and the slope's standard error √(Cov₁₁), each rounded to 4 decimals; given at the layers where every size's rounded d(T) > 1.02. |
